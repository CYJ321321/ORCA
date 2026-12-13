"""ORCA (Section 3) and the re-implemented baselines (Section 4.2.3).

Every model's forward returns a dict with
  "ce":    CE-head logits of the student / inference path   [B, K]
  "coral": CORAL threshold logits of that path, or None      [B, K-1]
and, for ORCA with a teacher branch during training,
  "ce_T", "coral_T": the same for the teacher representation, for the rows in "sel".
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from common import K

D_E = 64       # per-field embedding size (Table 5)
D_H = 768      # FFN hidden size
D_OUT = 768    # d'
D_R = 256      # CoT projection size


class SpeakerEncoder(nn.Module):
    """MGSM speaker part (Section 3.3): four field embeddings (index 0 = missing -> fixed zero
    vector, index 1 = unknown), identity dropout on the name field, linear projection of the
    min-max normalised credit history, LayerNorm over [p || q]."""

    def __init__(self, vocab_sizes, use_credit=True, p_id=0.15, d_e=D_E):
        super().__init__()
        self.fields = ["speaker", "job", "party", "state"]
        self.emb = nn.ModuleList([nn.Embedding(vocab_sizes[f], d_e, padding_idx=0) for f in self.fields])
        self.use_credit, self.p_id = use_credit, p_id
        self.credit = nn.Linear(5, d_e) if use_credit else None
        self.out_dim = d_e * (len(self.fields) + int(use_credit))
        self.ln = nn.LayerNorm(self.out_dim)

    def forward(self, spk, hist):
        name = spk[:, 0]
        if self.training and self.p_id > 0:
            drop = (name > 1) & (torch.rand_like(name, dtype=torch.float) < self.p_id)
            name = torch.where(drop, torch.ones_like(name), name)
        idx = [name] + [spk[:, j] for j in range(1, len(self.fields))]
        parts = [e(i) for e, i in zip(self.emb, idx)]
        if self.use_credit:
            parts.append(self.credit(hist))
        return self.ln(torch.cat(parts, dim=-1))


class CoralHead(nn.Module):
    """Shared weight vector W_ord with rank-specific biases b_1..b_{K-1} (Cao et al., 2020)."""

    def __init__(self, d, prior):
        super().__init__()
        self.w = nn.Linear(d, 1, bias=False)
        self.b = nn.Parameter(torch.as_tensor(prior, dtype=torch.float).clone())

    def forward(self, z):
        return self.w(z) + self.b


class ORCA(nn.Module):
    def __init__(self, cfg, backbone, vocab_sizes, coral_prior):
        super().__init__()
        self.cfg = cfg
        self.backbone = AutoModel.from_pretrained(backbone)
        H = self.backbone.config.hidden_size
        self.speaker = None
        if cfg.speaker != "none":
            self.speaker = SpeakerEncoder(vocab_sizes, use_credit=(cfg.speaker == "full"), p_id=cfg.p_id)
        d_in = H + (self.speaker.out_dim if self.speaker is not None else 0)
        self.fusion = nn.Sequential(nn.Linear(d_in, D_H), nn.ReLU(), nn.Linear(D_H, D_OUT), nn.ReLU())
        self.ce_head = nn.Linear(D_OUT, K)
        self.coral_head = CoralHead(D_OUT, coral_prior) if cfg.coral else None
        if cfg.fusion != "none":
            self.w_r = nn.Linear(H, D_R, bias=False)
            nn.init.normal_(self.w_r.weight, std=0.01)
            self.gate = nn.Linear(D_OUT + D_R, 1)
            self.w_beta = nn.Linear(D_R, D_OUT, bias=False)

    def encode(self, ids, mask):
        return self.backbone(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0]   # <s> = CLS

    def heads(self, z):
        return self.ce_head(z), (self.coral_head(z) if self.coral_head is not None else None)

    def forward(self, b, teacher=False):
        e = self.encode(b["claim_ids"], b["claim_mask"])
        x = e if self.speaker is None else torch.cat([e, self.speaker(b["spk"], b["hist"])], dim=-1)
        z0 = self.fusion(x)
        ce, coral = self.heads(z0)
        out = {"ce": ce, "coral": coral}
        if teacher and self.cfg.fusion != "none" and "cot_ids" in b:
            sel = b["has_cot"].nonzero(as_tuple=True)[0]
            r = self.w_r(self.encode(b["cot_ids"], b["cot_mask"]))          # [n_sel, 256]
            zs = z0[sel]
            g = torch.sigmoid(self.gate(torch.cat([zs, r], dim=-1)))       # scalar gate
            zT = zs + g * self.w_beta(r)
            out["ce_T"], out["coral_T"] = self.heads(zT)
            out["sel"] = sel
        return out


class LiuBERT(nn.Module):
    """Liu et al. (2019): BERT-base fine-tuning, speaker metadata concatenated to [CLS]."""

    def __init__(self, cfg, backbone, vocab_sizes, coral_prior=None):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(backbone)
        H = self.backbone.config.hidden_size
        self.speaker = SpeakerEncoder(vocab_sizes, use_credit=True, p_id=0.0)
        self.drop = nn.Dropout(0.1)
        self.out = nn.Linear(H + self.speaker.out_dim, K)

    def forward(self, b, teacher=False):
        e = self.backbone(input_ids=b["claim_ids"], attention_mask=b["claim_mask"]).last_hidden_state[:, 0]
        return {"ce": self.out(self.drop(torch.cat([e, self.speaker(b["spk"], b["hist"])], -1))), "coral": None}


# ---------------------------------------------------------------- non-transformer baselines
EMB = 300


class Meta(nn.Module):
    """Speaker metadata shared by the non-transformer baselines: the same vocabularies and
    OOF credit histories as ORCA (four field embeddings + credit vector)."""

    def __init__(self, vocab_sizes, d=64):
        super().__init__()
        self.emb = nn.ModuleList([nn.Embedding(vocab_sizes[f], d, padding_idx=0) for f in ["speaker", "job", "party", "state"]])
        self.out_dim = 4 * d + 5

    def fields(self, spk):
        return torch.stack([e(spk[:, j]) for j, e in enumerate(self.emb)], 1)    # [B, 4, d]

    def forward(self, spk, hist):
        return torch.cat([self.fields(spk).flatten(1), hist], -1)


def masked_max(h, mask):
    return h.masked_fill(~mask.bool().unsqueeze(-1), -1e4).max(1).values


class WangCNN(nn.Module):
    """Wang (2017) hybrid CNN: CNN over the claim; metadata through a BiLSTM over the field
    embeddings plus the credit vector."""

    def __init__(self, cfg, n_words, vocab_sizes, **_):
        super().__init__()
        self.emb = nn.Embedding(n_words, EMB, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(EMB, 128, k, padding=k // 2) for k in (2, 3, 4)])
        self.meta = Meta(vocab_sizes)
        self.meta_rnn = nn.LSTM(64, 32, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.5)
        self.out = nn.Linear(3 * 128 + 64 + 5, K)

    def forward(self, b, teacher=False):
        x = self.emb(b["claim_ids"]).transpose(1, 2)
        t = torch.cat([F.relu(c(x)).max(-1).values for c in self.convs], -1)
        _, (h, _) = self.meta_rnn(self.meta.fields(b["spk"]))
        m = torch.cat([h[0], h[1], b["hist"]], -1)
        return {"ce": self.out(self.drop(torch.cat([t, m], -1))), "coral": None}


class LongLSTM(nn.Module):
    """Long et al. (2017): attention-based LSTM whose attention is conditioned on the speaker profile."""

    def __init__(self, cfg, n_words, vocab_sizes, **_):
        super().__init__()
        self.emb = nn.Embedding(n_words, EMB, padding_idx=0)
        self.rnn = nn.LSTM(EMB, 150, batch_first=True, bidirectional=True)
        self.meta = Meta(vocab_sizes)
        self.prof = nn.Linear(self.meta.out_dim, 128)
        self.W, self.U, self.v = nn.Linear(300, 128, bias=False), nn.Linear(128, 128), nn.Linear(128, 1, bias=False)
        self.drop = nn.Dropout(0.5)
        self.out = nn.Linear(300 + 128, K)

    def forward(self, b, teacher=False):
        h, _ = self.rnn(self.drop(self.emb(b["claim_ids"])))
        s = torch.tanh(self.prof(self.meta(b["spk"], b["hist"])))
        a = self.v(torch.tanh(self.W(h) + self.U(s).unsqueeze(1))).squeeze(-1)
        a = torch.softmax(a.masked_fill(b["claim_mask"] == 0, -1e4), -1)
        c = (a.unsqueeze(-1) * h).sum(1)
        return {"ce": self.out(self.drop(torch.cat([c, s], -1))), "coral": None}


class KirilinStrube(nn.Module):
    """Kirilin & Strube (2018): BiLSTM claim encoder concatenated with the credit vector and
    categorical metadata embeddings."""

    def __init__(self, cfg, n_words, vocab_sizes, **_):
        super().__init__()
        self.emb = nn.Embedding(n_words, EMB, padding_idx=0)
        self.rnn = nn.LSTM(EMB, 150, batch_first=True, bidirectional=True)
        self.meta = Meta(vocab_sizes)
        self.drop = nn.Dropout(0.5)
        self.out = nn.Linear(300 + self.meta.out_dim, K)

    def forward(self, b, teacher=False):
        h, _ = self.rnn(self.drop(self.emb(b["claim_ids"])))
        t = masked_max(h, b["claim_mask"])
        return {"ce": self.out(self.drop(torch.cat([t, self.meta(b["spk"], b["hist"])], -1))), "coral": None}


class Alhindi(nn.Module):
    """Alhindi et al. (2018): claim, metadata and the PolitiFact justification (LIAR-PLUS),
    each text through a BiLSTM."""

    def __init__(self, cfg, n_words, vocab_sizes, n_just_words, **_):
        super().__init__()
        self.emb = nn.Embedding(n_words, EMB, padding_idx=0)
        self.jemb = nn.Embedding(n_just_words, EMB, padding_idx=0)
        self.rnn = nn.LSTM(EMB, 150, batch_first=True, bidirectional=True)
        self.jrnn = nn.LSTM(EMB, 150, batch_first=True, bidirectional=True)
        self.meta = Meta(vocab_sizes)
        self.drop = nn.Dropout(0.5)
        self.out = nn.Linear(600 + self.meta.out_dim, K)

    def forward(self, b, teacher=False):
        h, _ = self.rnn(self.drop(self.emb(b["claim_ids"])))
        j, _ = self.jrnn(self.drop(self.jemb(b["just_ids"])))
        x = torch.cat([masked_max(h, b["claim_mask"]), masked_max(j, b["just_mask"]), self.meta(b["spk"], b["hist"])], -1)
        return {"ce": self.out(self.drop(x)), "coral": None}


WORD_MODELS = {"wang_cnn": WangCNN, "long_lstm": LongLSTM, "kirilin_strube": KirilinStrube, "alhindi": Alhindi}


# ---------------------------------------------------------------- losses (Section 3.6)
def coral_loss(logits, y):
    """Eq. 11: mean BCE over the K-1 threshold tasks y >= k."""
    levels = (y.unsqueeze(1) > torch.arange(K - 1, device=y.device)).float()
    return F.binary_cross_entropy_with_logits(logits, levels, reduction="none").mean(1)


def task_loss(ce, coral, y, cfg):
    loss = F.cross_entropy(ce, y, reduction="none")
    if coral is not None:
        loss = loss + cfg.lam * coral_loss(coral, y)
    return loss


def kd_loss(ce_s, coral_s, ce_t, coral_t, tau):
    """Eq. 16, stop-gradient on the teacher side."""
    p_t = torch.softmax(ce_t.detach() / tau, -1)
    kl = (p_t * (torch.log(p_t.clamp_min(1e-12)) - torch.log_softmax(ce_s / tau, -1))).sum(-1) * tau ** 2
    if coral_s is None:
        return kl
    bce = F.binary_cross_entropy_with_logits(coral_s, torch.sigmoid(coral_t.detach()), reduction="none").mean(1)
    return kl + bce


def batch_loss(out, b, cfg):
    """L_total = mean_i w_i L(i) (Section 3.6)."""
    y, w = b["y"], b["w"]
    L = task_loss(out["ce"], out["coral"], y, cfg)               # student path z^(0)
    if "sel" in out and len(out["sel"]) > 0:
        sel = out["sel"]
        lt = task_loss(out["ce_T"], out["coral_T"], y[sel], cfg)  # teacher path z^T
        if cfg.fusion == "distill":
            ls = L[sel] + lt + cfg.mu * kd_loss(out["ce"][sel], None if out["coral"] is None else out["coral"][sel],
                                                out["ce_T"], out["coral_T"], cfg.tau)
        else:  # zero-at-inference fusion: heads trained on z^T only for annotated statements
            ls = lt
        L = L.index_put((sel,), ls)
    return (w * L).mean()


def predict(out):
    """CORAL head if present (count of thresholds with probability > 0.5), else CE arg-max."""
    if out["coral"] is not None:
        return (torch.sigmoid(out["coral"].float()) > 0.5).sum(1)
    return out["ce"].argmax(-1)

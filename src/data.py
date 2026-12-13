"""Everything one training run needs: partition, credit histories, vocabularies,
LIAR-CoT annotations, sample weights (Eq. 18 and controls) and tokenised tensors."""
import re
from collections import Counter

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from common import BIN_OF, BINS, DATA, K, read_justifications, read_liar, read_liar_cot

FIELDS = ["speaker", "job", "party", "state"]     # name, job title, party, home state
MIN_FREQ = {"speaker": 2, "job": 2, "party": 1, "state": 2}
MISSING, UNK = 0, 1


# ---------------------------------------------------------------- partition and histories
def load_split(cfg, run):
    liar = read_liar()
    if cfg.protocol == "standard":
        split = liar["orig_split"]
        hist_file = DATA / "oof_credit" / f"standard_seed{run}.csv"
    else:
        p = pd.read_csv(DATA / "splits_speaker_disjoint" / f"partition_{run}.csv", dtype=str).set_index("id")
        split = p.loc[liar.index, "split"]
        hist_file = DATA / "oof_credit" / f"disjoint_partition{run}.csv"
    liar = liar.assign(split=split.values)
    if cfg.credit == "oof":
        if hist_file.exists():   # released files (seeds 0-4, partitions 1-5)
            h = pd.read_csv(hist_file, dtype={"id": str}).set_index("id")
        else:                    # e.g. tuning seeds: same procedure, computed on the fly
            from prepare_data import oof_history
            h = oof_history(liar, split, run)
        assert (h.loc[liar.index, "split"].values == liar["split"].values).all(), "history file / partition mismatch"
        hist = h.loc[liar.index, BINS].astype(float)
    else:  # diagnostic: label-inclusive counts as distributed
        hist = liar[BINS].astype(float)
    tr = liar["split"] == "train"
    lo, hi = hist[tr].min(), hist[tr].max()
    liar[[f"h_{b}" for b in BINS]] = ((hist - lo) / (hi - lo + 1e-8)).values   # min-max, training statistics
    return liar


# ---------------------------------------------------------------- speaker vocabularies
def norm_field(field, v):
    v = str(v).strip()
    return v if field == "speaker" else v.lower()


def build_vocabs(liar):
    """Training partition only; index 0 = missing (zero vector), 1 = unknown."""
    tr = liar[liar["split"] == "train"]
    vocabs = {}
    for f in FIELDS:
        cnt = Counter(norm_field(f, v) for v in tr[f] if str(v).strip())
        keep = sorted(v for v, c in cnt.items() if c >= MIN_FREQ[f])
        vocabs[f] = {v: i + 2 for i, v in enumerate(keep)}
    return vocabs


def speaker_indices(liar, vocabs, use_name=True):
    out = np.zeros((len(liar), len(FIELDS)), dtype=np.int64)
    for j, f in enumerate(FIELDS):
        vals = [norm_field(f, v) for v in liar[f]]
        out[:, j] = [MISSING if not v else vocabs[f].get(v, UNK) for v in vals]
    if not use_name:
        out[:, 0] = MISSING
    return out


# ---------------------------------------------------------------- LIAR-CoT and sample weights
def attach_annotations(liar):
    cot = read_liar_cot()
    ok = cot["status"].eq("ok").reindex(liar.index).fillna(False).values
    is_tr = (liar["split"] == "train").values
    liar = liar.assign(
        has_cot=ok & is_tr,     # only training-partition annotations enter training
        conf=cot["confidence"].reindex(liar.index).astype(float).values,
        cot_text=(cot["evidence_summary"].fillna("") + " " + cot["reasoning_chain"].fillna("")).reindex(liar.index).fillna("").str.strip().values,
    )
    return liar


def sample_weights(liar, cfg):
    """w_i for training rows; statements without a usable annotation get w_i = 1."""
    w = pd.Series(1.0, index=liar.index)
    if cfg.weight == "uniform":
        return w
    tr = liar[(liar["split"] == "train") & liar["has_cot"]]
    c = tr["conf"]
    u = (2 * c - 1).abs()
    if cfg.weight == "prob":            # 1 + alpha c_i
        w.loc[tr.index] = 1 + cfg.alpha * c
    elif cfg.weight == "decisive":      # 1 + alpha u_i, not normalised
        w.loc[tr.index] = 1 + cfg.alpha * u
    elif cfg.weight == "eq18":          # Eq. 18: class-normalised decisiveness
        raw = 1 + cfg.alpha * u
        w.loc[tr.index] = raw / raw.groupby(tr["y"]).transform("mean")
    elif cfg.weight == "class":
        # Pure class re-weighting control: every statement of class y gets the class mean of
        # (1 + alpha c_j), rescaled to overall mean 1. It reproduces the class-level effect of
        # 1 + alpha c_i without any within-class variation.
        cls = (1 + cfg.alpha * c).groupby(tr["y"]).mean()
        cls = cls / (1 + cfg.alpha * c).mean()
        w.loc[tr.index] = tr["y"].map(cls).values
    else:
        raise ValueError(cfg.weight)
    return w


# ---------------------------------------------------------------- word tokeniser for non-transformer baselines
TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[^\sa-z0-9]")


def words(text):
    return TOKEN.findall(str(text).lower())


class WordVocab:
    def __init__(self, texts, min_freq=1):
        cnt = Counter(w for t in texts for w in words(t))
        self.itos = ["<pad>", "<unk>"] + sorted(w for w, c in cnt.items() if c >= min_freq)
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def encode(self, text, max_len):
        ids = [self.stoi.get(w, 1) for w in words(text)][:max_len]
        return ids or [1]


# ---------------------------------------------------------------- experiment
class Experiment:
    def __init__(self, cfg, run, tokenizer=None):
        liar = load_split(cfg, run)
        liar = attach_annotations(liar)
        liar["w"] = sample_weights(liar, cfg).values
        self.cfg, self.liar = cfg, liar
        self.vocabs = build_vocabs(liar)
        self.spk = speaker_indices(liar, self.vocabs, cfg.use_name)
        self.hist = liar[[f"h_{b}" for b in BINS]].values.astype(np.float32)
        tr = liar["split"] == "train"
        # CORAL bias initialisation: logit of training P(y >= k), k = 1..K-1
        p = np.array([(liar.loc[tr, "y"] >= k).mean() for k in range(1, K)])
        self.coral_prior = np.log(p / (1 - p)).astype(np.float32)
        self.vocab_sizes = {f: len(v) + 2 for f, v in self.vocabs.items()}

        if tokenizer is not None:   # transformer models
            self.claim_ids = tokenizer(list(liar["statement"]), truncation=True, max_length=cfg.claim_len)["input_ids"]
            self.cot_ids = [None] * len(liar)
            if cfg.fusion != "none":
                idx = np.where(liar["has_cot"].values)[0]
                enc = tokenizer([liar["cot_text"].iat[i] for i in idx], truncation=True, max_length=cfg.cot_len)["input_ids"]
                for i, e in zip(idx, enc):
                    self.cot_ids[i] = e
            self.pad_id = tokenizer.pad_token_id
        else:                       # word-level models
            self.word_vocab = WordVocab(liar.loc[tr, "statement"])
            self.claim_ids = [self.word_vocab.encode(t, 64) for t in liar["statement"]]
            self.pad_id = 0
            self.just_ids = None
            if cfg.model == "alhindi":
                just = read_justifications()
                jt = liar["id"].map(lambda i: just.get(i, ""))
                self.just_vocab = WordVocab(jt[tr])
                self.just_ids = [self.just_vocab.encode(t, 256) for t in jt]
                self.n_missing_just = int((jt == "").sum())

    def rows(self, split):
        return np.where(self.liar["split"].values == split)[0]

    def dataset(self, split):
        return RunDataset(self, self.rows(split))


class RunDataset(Dataset):
    def __init__(self, exp, rows):
        self.exp, self.rows = exp, rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, k):
        i, e = self.rows[k], self.exp
        item = {"row": i, "claim": e.claim_ids[i], "spk": e.spk[i], "hist": e.hist[i],
                "y": int(e.liar["y"].iat[i]), "w": float(e.liar["w"].iat[i]),
                "has_cot": bool(e.liar["has_cot"].iat[i])}
        if getattr(e, "cot_ids", None) is not None:
            item["cot"] = e.cot_ids[i]
        if getattr(e, "just_ids", None) is not None:
            item["just"] = e.just_ids[i]
        return item


def pad(seqs, pad_id):
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), n), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        mask[i, :len(s)] = 1
    return ids, mask


def make_collate(pad_id):
    def collate(items):
        b = {"row": torch.tensor([x["row"] for x in items]),
             "spk": torch.tensor(np.stack([x["spk"] for x in items])),
             "hist": torch.tensor(np.stack([x["hist"] for x in items])),
             "y": torch.tensor([x["y"] for x in items]),
             "w": torch.tensor([x["w"] for x in items], dtype=torch.float),
             "has_cot": torch.tensor([x["has_cot"] and x.get("cot") is not None for x in items])}
        b["claim_ids"], b["claim_mask"] = pad([x["claim"] for x in items], pad_id)
        cots = [x.get("cot") for x in items if x.get("cot") is not None and x["has_cot"]]
        if cots:
            b["cot_ids"], b["cot_mask"] = pad(cots, pad_id)
        if "just" in items[0]:
            b["just_ids"], b["just_mask"] = pad([x["just"] for x in items], pad_id)
        return b
    return collate

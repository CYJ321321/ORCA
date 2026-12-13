"""Train and evaluate one configuration for one seed (standard partition) or one
speaker-disjoint partition, and write its test predictions.

    python src/train.py --config orca --seed 0
    python src/train.py --config orca_disjoint --partition 3
    python src/train.py --config orca --seed 0 --split valid       # validation only (tuning)

Writes results/predictions/<config>/seed<s>.csv (or partition<k>.csv) with id,gold,pred,
p0..p5 (CE-head probabilities), and results/logs/<config>/<run>.json with the
training curve, the selected epoch, validation and test metrics, time per epoch and
peak GPU memory.
"""
import argparse
import copy
import json
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from common import RESULTS, metrics, set_seed
from configs import CONFIGS, TRANSFORMER_MODELS
from data import Experiment, make_collate
from models import ORCA, WORD_MODELS, LiuBERT, batch_loss, predict


def build(cfg, run, args):
    if cfg.model in TRANSFORMER_MODELS:
        name = args.backbone if cfg.model == "orca" else args.bert_backbone
        tok = AutoTokenizer.from_pretrained(name)
        exp = Experiment(cfg, run, tokenizer=tok)
        cls = ORCA if cfg.model == "orca" else LiuBERT
        model = cls(cfg, name, exp.vocab_sizes, exp.coral_prior)
    else:
        exp = Experiment(cfg, run)
        extra = {"n_just_words": len(exp.just_vocab.itos)} if cfg.model == "alhindi" else {}
        model = WORD_MODELS[cfg.model](cfg, len(exp.word_vocab.itos), exp.vocab_sizes, **extra)
    return exp, model


def optimiser(model, cfg, steps, transformer):
    if not transformer:   # non-transformer baselines: Adam, lr 1e-3 (Section 4.2.3)
        return torch.optim.Adam(model.parameters(), lr=1e-3), None
    groups = {(True, True): [], (True, False): [], (False, True): [], (False, False): []}
    for n, p in model.named_parameters():
        no_decay = n.endswith(".bias") or "LayerNorm" in n or ".ln." in n or "coral_head.b" in n
        groups[(n.startswith("backbone."), not no_decay)].append(p)
    pg = [{"params": ps, "lr": cfg.lr_backbone if bb else cfg.lr_other, "weight_decay": 0.01 if dec else 0.0}
          for (bb, dec), ps in groups.items() if ps]
    opt = torch.optim.AdamW(pg)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    return opt, sched


@torch.no_grad()
def evaluate(model, loader, device, amp):
    model.eval()
    rows, preds, probs = [], [], []
    for b in loader:
        b = {k: v.to(device) for k, v in b.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            out = model(b)
        preds.append(predict(out).cpu())
        probs.append(torch.softmax(out["ce"].float(), -1).cpu())
        rows.append(b["row"].cpu())
    return torch.cat(rows).numpy(), torch.cat(preds).numpy(), torch.cat(probs).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=sorted(CONFIGS))
    ap.add_argument("--seed", type=int)
    ap.add_argument("--partition", type=int)
    ap.add_argument("--backbone", default="roberta-base")
    ap.add_argument("--bert-backbone", default="bert-base-uncased")
    ap.add_argument("--split", default="test", choices=["test", "valid"])
    ap.add_argument("--override", nargs="*", default=[], help="hyperparameters, e.g. lam=0.2 p_id=0.1")
    ap.add_argument("--out", default=str(RESULTS))
    ap.add_argument("--tag", default="", help="suffix for the output folder (e.g. for tuning runs)")
    ap.add_argument("--max-epochs", type=int, help="debugging only")
    ap.add_argument("--max-steps", type=int, help="debugging only: steps per epoch")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    from dataclasses import replace
    cfg = CONFIGS[args.config]
    for kv in args.override:
        k, v = kv.split("=")
        cur = getattr(cfg, k)
        cfg = replace(cfg, **{k: type(cur)(v) if not isinstance(cur, bool) else v.lower() in ("1", "true")})
    transformer = cfg.model in TRANSFORMER_MODELS
    if not transformer:
        cfg = replace(cfg, batch_size=64, max_epochs=30)
    if args.max_epochs:
        cfg = replace(cfg, max_epochs=args.max_epochs)
    if cfg.protocol == "standard":
        assert args.seed is not None, "--seed is required on the standard partition"
        run, seed, run_name = args.seed, args.seed, f"seed{args.seed}"
    else:
        assert args.partition is not None, "--partition is required on speaker-disjoint partitions"
        run, seed, run_name = args.partition, args.partition, f"partition{args.partition}"

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    exp, model = build(cfg, run, args)
    model.to(device)
    collate = make_collate(exp.pad_id)
    g = torch.Generator().manual_seed(seed)
    train_dl = DataLoader(exp.dataset("train"), batch_size=cfg.batch_size, shuffle=True, generator=g,
                          collate_fn=collate, num_workers=args.workers)
    val_dl = DataLoader(exp.dataset("valid"), batch_size=64, collate_fn=collate, num_workers=args.workers)
    eval_dl = DataLoader(exp.dataset(args.split), batch_size=64, collate_fn=collate, num_workers=args.workers)
    steps_per_epoch = min(len(train_dl), args.max_steps or len(train_dl))
    opt, sched = optimiser(model, cfg, steps_per_epoch * cfg.max_epochs, transformer)
    teacher = cfg.fusion != "none"
    y_all = exp.liar["y"].values

    best, best_f1, best_epoch, bad, curve, epoch_times = None, -1.0, -1, 0, [], []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for step, b in enumerate(train_dl):
            if args.max_steps and step >= args.max_steps:
                break
            b = {k: v.to(device) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                out = model(b, teacher=teacher)
            out = {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in out.items()}
            loss = batch_loss(out, b, cfg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if sched is not None:
                sched.step()
            total, n = total + loss.item(), n + 1
        epoch_times.append(time.time() - t0)
        rows, pred, _ = evaluate(model, val_dl, device, amp)
        vm = metrics(y_all[rows], pred)
        curve.append({"epoch": epoch, "train_loss": total / max(n, 1), **{f"val_{k}": v for k, v in vm.items()}})
        print(f"[{args.config} {run_name}] epoch {epoch:2d} loss {total / max(n, 1):.4f} "
              f"val Macro-F1 {vm['macro_f1']:.4f} MAE {vm['mae']:.4f}", flush=True)
        if vm["macro_f1"] > best_f1:   # early stopping on the student path's validation Macro-F1
            best_f1, best_epoch, bad = vm["macro_f1"], epoch, 0
            best = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best)

    rows, pred, prob = evaluate(model, eval_dl, device, amp)
    em = metrics(y_all[rows], pred)
    tag = args.config + (f"_{args.tag}" if args.tag else "")
    folder = "predictions" if args.split == "test" else "val_predictions"
    pdir = f"{args.out}/{folder}/{tag}"
    import os
    os.makedirs(pdir, exist_ok=True)
    os.makedirs(f"{args.out}/logs/{tag}", exist_ok=True)
    df = pd.DataFrame({"id": exp.liar["id"].values[rows], "gold": y_all[rows], "pred": pred})
    for k in range(prob.shape[1]):
        df[f"p{k}"] = prob[:, k].round(5)
    df.to_csv(f"{pdir}/{run_name}.csv", index=False)
    log = {"config": args.config, "run": run_name, "hyperparameters": cfg.__dict__, "best_epoch": best_epoch,
           "best_val_macro_f1": best_f1, f"{args.split}_metrics": em, "curve": curve,
           "sec_per_epoch": float(np.mean(epoch_times)), "epochs_run": len(curve),
           "peak_gpu_mem_gb": (torch.cuda.max_memory_allocated() / 2 ** 30) if device.type == "cuda" else None,
           "n_params": sum(p.numel() for p in model.parameters()),
           "n_train_with_rationale": int(exp.liar.loc[exp.liar["split"] == "train", "has_cot"].sum()),
           "backbone": args.backbone if cfg.model == "orca" else (args.bert_backbone if cfg.model == "liu_bert" else None),
           "torch": torch.__version__}
    with open(f"{args.out}/logs/{tag}/{run_name}.json", "w") as fh:
        json.dump(log, fh, indent=1, default=str)
    print(f"[{args.config} {run_name}] best epoch {best_epoch}; {args.split}: "
          + "  ".join(f"{k} {v:.4f}" for k, v in em.items()))


if __name__ == "__main__":
    main()

"""Table 14: parameters used at inference, training time per epoch, peak training memory,
inference latency per statement (batch size 1) and throughput (batch size 64).

    python src/measure_cost.py [--backbone roberta-base]

Training time and memory are read from results/logs/<config>/seed*.json (written by
train.py); latency and throughput are measured here on the standard test partition,
after 20 warm-up batches, on the inference path only (claim + MGSM + CORAL head; no
rationale). Weights do not affect timing, so freshly initialised models are used.
"""
import argparse
import glob
import json
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from common import RESULTS
from configs import CONFIGS
from data import Experiment, make_collate
from models import ORCA, predict

ROWS = [("RoBERTa-base", "roberta_base"), ("ORCA w/o LATM", "mgsm_full"), ("ORCA", "orca")]


@torch.no_grad()
def timing(model, ds, collate, bs, device, n_warm=20):
    model.eval()
    dl = DataLoader(ds, batch_size=bs, collate_fn=collate)
    batches = [{k: v.to(device) for k, v in b.items()} for b in dl]
    amp = device.type == "cuda"
    for b in batches[:n_warm]:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            predict(model(b))
    if amp:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    n = 0
    for b in batches:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            predict(model(b))
        n += len(b["y"])
    if amp:
        torch.cuda.synchronize()
    return time.perf_counter() - t0, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="roberta-base")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(a.backbone)
    out = []
    for label, name in ROWS:
        cfg = CONFIGS[name]
        exp = Experiment(cfg, 0, tokenizer=tok)
        model = ORCA(cfg, a.backbone, exp.vocab_sizes, exp.coral_prior).to(device)
        infer_params = sum(p.numel() for n, p in model.named_parameters()
                           if not n.startswith(("w_r.", "gate.", "w_beta.")))
        ds, collate = exp.dataset("test"), make_collate(exp.pad_id)
        t1, n1 = timing(model, ds, collate, 1, device)
        t64, n64 = timing(model, ds, collate, 64, device)
        logs = [json.load(open(f)) for f in glob.glob(str(RESULTS / "logs" / name / "seed*.json"))]
        out.append({"model": label, "config": name, "inference_params_M": infer_params / 1e6,
                    "train_min_per_epoch": np.mean([l["sec_per_epoch"] for l in logs]) / 60 if logs else None,
                    "peak_train_mem_GB": np.mean([l["peak_gpu_mem_gb"] or np.nan for l in logs]) if logs else None,
                    "latency_ms_bs1": 1000 * t1 / n1, "throughput_bs64_per_s": n64 / t64, "device": str(device)})
        print(out[-1])
    (RESULTS / "tables").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_csv(RESULTS / "tables" / "table14_cost.csv", index=False)


if __name__ == "__main__":
    main()

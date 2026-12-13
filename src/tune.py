"""Sequential hyperparameter selection on the validation partition (Section 3.6, Table 5).

    python src/tune.py --group lam      # then p_id, alpha, kd  (in this order)

Each grid value is trained with three tuning seeds and scored by mean validation
Macro-F1 of the student path; the test partition is never used. Groups:
  lam   : MGSM + CORAL, no LLM supervision          (lam = 0 is evaluated but not eligible: it removes CORAL)
  p_id  : same model, with the selected lam
  alpha : + LATM weighting (Eq. 18)
  kd    : + distillation, grid over (mu, tau)
Pass the values selected in earlier groups with --fixed, e.g. --fixed lam=0.5 p_id=0.15.
"""
import argparse
import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from common import RESULTS

TUNING_SEEDS = [100, 101, 102]
GROUPS = {
    "lam": ("mgsm_full", {"lam": [0.0, 0.01, 0.05, 0.1, 0.2, 0.5]}),
    "p_id": ("mgsm_full", {"p_id": [0.0, 0.1, 0.15, 0.3]}),
    "alpha": ("latm_weight_only", {"alpha": [0.0, 0.5, 1.0, 2.0]}),
    "kd": ("orca", {"mu": [0.5, 1.0, 2.0], "tau": [1.0, 2.0, 4.0]}),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, choices=list(GROUPS))
    ap.add_argument("--fixed", nargs="*", default=[])
    ap.add_argument("--backbone", default="roberta-base")
    a = ap.parse_args()
    config, grid = GROUPS[a.group]
    keys = list(grid)
    scores = {}
    for values in itertools.product(*grid.values()):
        setting = [f"{k}={v}" for k, v in zip(keys, values)]
        tag = "tune_" + "_".join(s.replace("=", "") for s in a.fixed + setting)
        f1 = []
        for s in TUNING_SEEDS:
            log = RESULTS / "logs" / f"{config}_{tag}" / f"seed{s}.json"
            if not log.exists():
                subprocess.run([sys.executable, str(Path(__file__).parent / "train.py"), "--config", config,
                                "--seed", str(s), "--split", "valid", "--backbone", a.backbone, "--tag", tag,
                                "--override", *a.fixed, *setting], check=True)
            f1.append(json.load(open(log))["best_val_macro_f1"])
        scores[" ".join(setting)] = float(np.mean(f1))
        print(f"{' '.join(setting):<20} mean val Macro-F1 {scores[' '.join(setting)]:.4f}  {np.round(f1, 4)}")
    eligible = {k: v for k, v in scores.items() if k != "lam=0.0"}   # lam = 0 removes CORAL (Section 3.6)
    best = max(eligible, key=eligible.get)
    print(f"selected: {best}")


if __name__ == "__main__":
    main()

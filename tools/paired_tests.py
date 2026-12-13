"""Recompute the paired significance tests of the paper from per-seed predictions.

Protocol (paper Section 4.2.2):
  * paired two-sided t-test over the five seed-wise (or partition-wise) differences;
  * paired bootstrap with 1,000 resamples of test statements; each resample is applied
    to the predictions of every seed and the seed-averaged difference is recorded;
    on the speaker-disjoint partitions each partition is resampled separately.
A difference is called significant only if both tests give p < 0.05.

Usage:
    python tools/paired_tests.py orca roberta_base
    python tools/paired_tests.py orca_disjoint roberta_base_disjoint
    python tools/paired_tests.py orca roberta_base --metric mae

The bootstrap p-value is two-sided: 2 * min(P(delta* <= 0), P(delta* >= 0)), capped at 1.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score

PRED = Path(__file__).resolve().parents[1] / "results" / "predictions"
LABELS = list(range(6))


def metric(name, gold, pred):
    if name == "macro_f1":
        return f1_score(gold, pred, labels=LABELS, average="macro", zero_division=0)
    if name == "mae":
        return float(np.mean(np.abs(pred - gold)))
    if name == "far_errors":  # share of predictions two or more ranks off
        return float(np.mean(np.abs(pred - gold) >= 2))
    raise ValueError(name)


def load_runs(config):
    d = PRED / config
    files = sorted(d.glob("seed*.csv")) or sorted(d.glob("partition*.csv"))
    if not files:
        raise SystemExit(f"No prediction files in {d}")
    runs = {}
    for f in files:
        df = pd.read_csv(f, dtype={"id": str}).set_index("id").sort_index()
        runs[f.stem] = df
    return runs


def compare(a_name, b_name, metric_name="macro_f1", n_boot=1000, seed=0, pred_dir=None):
    """Paired t-test and paired bootstrap between two configurations (paper Section 4.2.2)."""
    global PRED
    if pred_dir is not None:
        PRED = Path(pred_dir)
    A, B = load_runs(a_name), load_runs(b_name)
    keys = sorted(set(A) & set(B))
    if len(keys) != len(A) or len(keys) != len(B):
        raise SystemExit(f"Run names differ: {sorted(A)} vs {sorted(B)}")
    disjoint = keys[0].startswith("partition")
    pairs = []
    for k in keys:
        a, b = A[k], B[k]
        if not a.index.equals(b.index):
            raise SystemExit(f"{k}: the two systems were evaluated on different statements")
        if not (a["gold"].values == b["gold"].values).all():
            raise SystemExit(f"{k}: gold labels differ between the two systems")
        pairs.append((a["gold"].values, a["pred"].values, b["pred"].values))
    ma = np.array([metric(metric_name, g, pa) for g, pa, _ in pairs])
    mb = np.array([metric(metric_name, g, pb) for g, _, pb in pairs])
    t_p = float(stats.ttest_rel(ma, mb).pvalue)
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot)
    if disjoint:
        for i in range(n_boot):
            ds = []
            for g, pa, pb in pairs:  # each partition resampled separately
                idx = rng.integers(0, len(g), len(g))
                ds.append(metric(metric_name, g[idx], pa[idx]) - metric(metric_name, g[idx], pb[idx]))
            deltas[i] = np.mean(ds)
    else:
        n = len(pairs[0][0])
        for i in range(n_boot):
            idx = rng.integers(0, n, n)  # one resample applied to every seed
            deltas[i] = np.mean([metric(metric_name, g[idx], pa[idx]) - metric(metric_name, g[idx], pb[idx])
                                 for g, pa, pb in pairs])
    b_p = float(min(1.0, 2 * min(np.mean(deltas <= 0), np.mean(deltas >= 0))))
    return {"a": a_name, "b": b_name, "metric": metric_name, "mean_a": ma.mean(), "sd_a": ma.std(ddof=1),
            "mean_b": mb.mean(), "sd_b": mb.std(ddof=1), "delta": (ma - mb).mean(), "t_p": t_p,
            "boot_p": b_p, "significant": bool(t_p < 0.05 and b_p < 0.05)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--metric", default="macro_f1", choices=["macro_f1", "mae", "far_errors"])
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    r = compare(args.a, args.b, args.metric, args.n_boot, args.seed)
    print(f"{args.metric}: {args.a} {r['mean_a']:.4f} ± {r['sd_a']:.4f} | {args.b} {r['mean_b']:.4f} ± {r['sd_b']:.4f}")
    print(f"delta = {r['delta']:+.4f}  paired t-test p = {r['t_p']:.3f}  bootstrap p = {r['boot_p']:.3f}  "
          f"({'significant' if r['significant'] else 'not significant'} under the paper's rule)")


if __name__ == "__main__":
    main()

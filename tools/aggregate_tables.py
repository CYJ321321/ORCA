"""Build the result tables of the paper from results/predictions/ (and paired tests).

    python tools/aggregate_tables.py

Writes results/tables/table7_main.csv, table9_ablation.csv, table10_latm.csv,
table11_strata.csv, table12_disjoint.csv and significance.csv. Configurations without
prediction files are skipped with a note. Tables 6 and 13 are written by src/gbdt.py.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from common import metrics, read_liar  # noqa: E402
from paired_tests import compare  # noqa: E402

import os
PRED = Path(os.environ.get("ORCA_PRED", ROOT / "results" / "predictions"))
OUT = Path(os.environ.get("ORCA_TABLES", ROOT / "results" / "tables"))
METRICS = ["macro_f1", "weighted_f1", "mae", "accuracy", "off2"]


def runs(config):
    d = PRED / config
    files = sorted(d.glob("seed*.csv")) or sorted(d.glob("partition*.csv"))
    return [pd.read_csv(f, dtype={"id": str}) for f in files]


def summary(config):
    rs = runs(config)
    if not rs:
        print(f"  (skipped {config}: no predictions)")
        return None
    m = pd.DataFrame([metrics(r["gold"], r["pred"]) for r in rs])
    row = {"config": config, "n_runs": len(rs)}
    for k in METRICS:
        row[f"{k}_mean"], row[f"{k}_sd"] = m[k].mean(), m[k].std(ddof=1)
    return row


def table(configs, name, ref=None, tests=("macro_f1", "mae")):
    rows, sig = [], []
    for c in configs:
        r = summary(c)
        if r is None:
            continue
        if ref and c != ref and runs(ref):
            for t in tests:
                s = compare(c, ref, t, pred_dir=PRED)
                r[f"delta_{t}_vs_{ref}"], r[f"t_p_{t}"], r[f"boot_p_{t}"], r[f"sig_{t}"] = \
                    s["delta"], s["t_p"], s["boot_p"], s["significant"]
                sig.append({"table": name, **s})
        rows.append(r)
    if rows:
        pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)
        print(f"{name}: {len(rows)} configurations")
    return sig


def strata(configs):
    liar = read_liar()
    tr_spk = set(liar.loc[liar["orig_split"] == "train", "speaker"])
    n_stmt = liar["speaker"].map(liar["speaker"].value_counts())
    bins = [("1 statement", 1, 1), ("2-5", 2, 5), ("6-20", 6, 20), ("21-100", 21, 100), (">100", 101, 10 ** 9)]
    rows = []
    for c in configs:
        rs = runs(c)
        if not rs:
            continue
        for r in rs:
            r = r.set_index("id")
            spk = liar.loc[r.index, "speaker"]
            groups = {"All": np.ones(len(r), bool), "Seen speaker": spk.isin(tr_spk).values,
                      "Unseen speaker": ~spk.isin(tr_spk).values}
            for lab, lo, hi in bins:
                n = n_stmt.loc[r.index].values
                groups[lab] = (n >= lo) & (n <= hi)
            for g, m in groups.items():
                rows.append({"config": c, "stratum": g, "n": int(m.sum()),
                             "macro_f1": metrics(r["gold"].values[m], r["pred"].values[m])["macro_f1"]})
    if rows:
        d = pd.DataFrame(rows).groupby(["stratum", "n", "config"])["macro_f1"].agg(["mean", "std"]).unstack("config")
        d.to_csv(OUT / "table11_strata.csv")
        print("table11_strata: written")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sig = []
    sig += table(["gbdt_oof", "roberta_base", "wang_cnn", "liu_bert", "long_lstm", "kirilin_strube", "orca",
                  "alhindi"], "table7_main", ref="orca")
    table(["gbdt_raw", "orca_raw"], "table7c_diagnostic")         # never tested against ORCA
    sig += table(["roberta_base", "roberta_coral", "mgsm_categorical", "mgsm_full", "latm_weight_only", "orca",
                  "orca_wo_coral", "orca_wo_mgsm", "orca_wo_name", "orca_wo_iddrop"], "table9_ablation", ref="orca")
    sig += table(["mgsm_full", "none_class_reweight", "none_prob_weight", "none_decisive_unnorm", "latm_weight_only",
                  "zero_uniform", "zero_eq18", "distill_uniform", "orca"], "table10_latm", ref="mgsm_full")
    sig += table(["gbdt_oof_disjoint", "roberta_base_disjoint", "orca_wo_name_disjoint", "orca_disjoint"],
                 "table12_disjoint", ref="orca_disjoint")
    # comparisons quoted in the text (Sections 4.4 and 5.1)
    for a, b in [("roberta_coral", "roberta_base"), ("mgsm_full", "roberta_base"), ("orca", "roberta_base")]:
        if runs(a) and runs(b):
            for t in ("macro_f1", "mae", "far_errors"):
                sig.append({"table": "text", **compare(a, b, t, pred_dir=PRED)})
    strata(["roberta_base", "orca_wo_name", "orca"])
    if sig:
        pd.DataFrame(sig).to_csv(OUT / "significance.csv", index=False)
        print(f"significance.csv: {len(sig)} paired comparisons")


if __name__ == "__main__":
    main()

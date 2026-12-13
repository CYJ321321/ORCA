"""Metadata-only GBDT: the leakage probes of Tables 6 and 13 and the GBDT rows of
Tables 7 and 12 (scikit-learn HistGradientBoostingClassifier, default settings).

    python src/gbdt.py                  # all of Table 6, the GBDT rows of Tables 7/12, Table 13
    python src/gbdt.py --only liar       # skip LIAR2

LIAR features: credit history (counts, normalised counts, total) + party.
LIAR2 features: six-bin credit history (counts, normalised counts, total).
Histories: raw (as distributed), LOO (raw minus the current statement), OOF (Eqs. 4-5,
read from data/oof_credit/ and data/liar2_dedup/).
Seeds: standard partition and LIAR2 -- GBDT seed = OOF fold seed = 0..4;
speaker-disjoint -- one run per partition (seed = partition).
Predictions of the configurations listed in results/manifest.csv are written to
results/predictions/{gbdt_oof,gbdt_raw,gbdt_oof_disjoint}/; all metrics to
results/tables/table6_leakage.csv and table13_liar2.csv.
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from common import BINS, DATA, RESULTS, metrics, read_liar
from prepare_data import LIAR2_BIN_OF, LIAR2_BINS, liar2_overlap, loo_history, read_liar2


def features(h, party=None, party_vocab=None):
    h = np.asarray(h, dtype=float)
    tot = h.sum(1, keepdims=True)
    cols = [h, h / np.where(tot == 0, 1, tot), tot]
    if party is not None:
        cols.append(np.array([party_vocab.get(p, -1) for p in party], dtype=float)[:, None])
    return np.hstack(cols)


def fit_predict(Xtr, ytr, Xte, seed, categorical_last=False):
    cat = [Xtr.shape[1] - 1] if categorical_last else None
    m = HistGradientBoostingClassifier(random_state=seed, categorical_features=cat)
    return m.fit(Xtr, ytr).predict(Xte)


def liar_run(liar, split, hist, seed):
    tr, te = (split == "train").values, (split == "test").values
    vocab = {p: i for i, p in enumerate(sorted(liar.loc[tr, "party"].unique()))}
    Xtr = features(hist[tr], liar.loc[tr, "party"], vocab)
    Xte = features(hist[te], liar.loc[te, "party"], vocab)
    pred = fit_predict(Xtr, liar.loc[tr, "y"].values, Xte, seed, categorical_last=True)
    return liar.index[te], liar.loc[te, "y"].values, pred


def summarise(rows, keys):
    df = pd.DataFrame(rows)
    g = df.groupby(keys)
    out = g[["macro_f1", "weighted_f1", "mae", "accuracy"]].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    return out.reset_index()


def write_pred(config, run, ids, gold, pred):
    d = RESULTS / "predictions" / config
    os.makedirs(d, exist_ok=True)
    pd.DataFrame({"id": ids, "gold": gold, "pred": pred}).to_csv(d / f"{run}.csv", index=False)


def run_liar():
    liar = read_liar()
    raw, loo = liar[BINS].values, loo_history(liar).values
    rows = []
    std = liar["orig_split"]
    for s in range(5):
        oof = pd.read_csv(DATA / "oof_credit" / f"standard_seed{s}.csv", dtype={"id": str}).set_index("id")
        for name, h in [("raw", raw), ("LOO", loo), ("OOF", oof.loc[liar.index, BINS].values)]:
            ids, gold, pred = liar_run(liar, std, h, s)
            rows.append({"partition": "standard", "history": name, "run": s, **metrics(gold, pred)})
            if name in ("raw", "OOF"):
                write_pred(f"gbdt_{name.lower()}", f"seed{s}", ids, gold, pred)
    for k in range(1, 6):
        p = pd.read_csv(DATA / "splits_speaker_disjoint" / f"partition_{k}.csv", dtype=str).set_index("id")
        split = p.loc[liar.index, "split"]
        oof = pd.read_csv(DATA / "oof_credit" / f"disjoint_partition{k}.csv", dtype={"id": str}).set_index("id")
        for name, h in [("raw", raw), ("LOO", loo), ("OOF", oof.loc[liar.index, BINS].values)]:
            ids, gold, pred = liar_run(liar, split, h, k)
            rows.append({"partition": "speaker-disjoint", "history": name, "run": k, **metrics(gold, pred)})
            if name == "OOF":
                write_pred("gbdt_oof_disjoint", f"partition{k}", ids, gold, pred)
    t = summarise(rows, ["partition", "history"])
    os.makedirs(RESULTS / "tables", exist_ok=True)
    t.to_csv(RESULTS / "tables" / "table6_leakage.csv", index=False)
    print("Table 6 (metadata-only GBDT, test partition)")
    print(t.round(4).to_string(index=False))


def run_liar2():
    liar, l2 = read_liar(), read_liar2()
    pairs, rest, rates = liar2_overlap(liar, l2)
    raw = l2[LIAR2_BINS].values
    own = np.array([l2[LIAR2_BIN_OF[y]].iat[i] for i, y in enumerate(l2["y"].values)])
    print(f"LIAR2: share of statements whose own-label bin count is >= 1: {(own >= 1).mean():.2%}")
    loo = loo_history(l2, bins=LIAR2_BINS, bin_of=LIAR2_BIN_OF).values
    tr, te = (l2["split"] == "train").values, (l2["split"] == "test").values
    dedup = l2.index[te].isin(rest["liar2_id"])
    rows = []
    for s in range(5):
        oof = pd.read_csv(DATA / "liar2_dedup" / f"liar2_oof_seed{s}.csv", dtype={"liar2_id": str}).set_index("liar2_id")
        for name, h in [("raw", raw), ("LOO", loo), ("OOF", oof.loc[l2.index, LIAR2_BINS].values)]:
            pred = fit_predict(features(h[tr]), l2.loc[tr, "y"].values, features(h[te]), s)
            gold = l2.loc[te, "y"].values
            rows.append({"test": f"full (n={te.sum()})", "history": name, "run": s, **metrics(gold, pred)})
            rows.append({"test": f"de-duplicated (n={dedup.sum()})", "history": name, "run": s,
                         **metrics(gold[dedup], pred[dedup])})
    t = summarise(rows, ["test", "history"])
    t.to_csv(RESULTS / "tables" / "table13_liar2.csv", index=False)
    print(f"\nTable 13 (LIAR2; {len(pairs)} test statements found in LIAR training, {len(rest)} remain; "
          f"overlap train {rates['train']:.1%} / valid {rates['valid']:.1%} / test {rates['test']:.1%})")
    print(t[["test", "history", "macro_f1_mean", "macro_f1_std", "mae_mean", "mae_std"]].round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["liar", "liar2"])
    ap.add_argument("--out", default=str(RESULTS))
    a = ap.parse_args()
    from pathlib import Path
    RESULTS = Path(a.out)
    if a.only != "liar2":
        run_liar()
    if a.only != "liar":
        run_liar2()

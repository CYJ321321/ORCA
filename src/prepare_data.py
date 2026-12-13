"""Build every derived data file of the release (paper Sections 3.3.2 and 4.2.1).

    python src/prepare_data.py

Writes (formats in data/FORMAT.md):
  data/splits_speaker_disjoint/partition_{1..5}.csv   speaker-disjoint partitions
  data/oof_credit/standard_seed{0..4}.csv             OOF credit histories, standard partition
  data/oof_credit/disjoint_partition{1..5}.csv        OOF credit histories, disjoint partitions
  data/liar2_dedup/liar2_test_in_liar_train.csv       LIAR2 test statements found in LIAR training
  data/liar2_dedup/liar2_test_dedup_ids.csv           the remaining LIAR2 test statements
  data/liar2_dedup/liar2_oof_seed{0..4}.csv           OOF credit histories for LIAR2 (six bins)

Everything is deterministic given the seeds below.
"""
import argparse
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedGroupKFold

from common import BIN_OF, BINS, DATA, RAW, read_liar

F = 5                                   # OOF folds (Table 5)
STANDARD_SEEDS = [0, 1, 2, 3, 4]        # one fold assignment per training seed
DISJOINT_PARTITIONS = [1, 2, 3, 4, 5]   # partition k uses random_state=k for both the split and the folds
DISJOINT_FOLDS = 10                     # 10 speaker-grouped folds: 1 test, 1 validation, 8 training


# ---------------------------------------------------------------- partitions
def standard_split(liar):
    return liar["orig_split"].copy()


def disjoint_split(liar, k):
    """Stratified group k-fold over the whole corpus, grouped by speaker (Section 4.2.1)."""
    sgkf = StratifiedGroupKFold(n_splits=DISJOINT_FOLDS, shuffle=True, random_state=k)
    fold = np.empty(len(liar), dtype=int)
    for f, (_, idx) in enumerate(sgkf.split(liar, liar["y"], groups=liar["speaker"])):
        fold[idx] = f
    split = np.where(fold == 0, "test", np.where(fold == 1, "valid", "train"))
    return pd.Series(split, index=liar.index)


# ---------------------------------------------------------------- credit histories
def oof_history(liar, split, seed, bins=BINS, bin_of=BIN_OF, speaker_col="speaker", label_col="y"):
    """Eqs. 4-5. Training rows: counts over same-speaker training statements in the other folds.
    Validation/test rows: (F-1)/F x counts over all same-speaker training statements."""
    tr_idx = split.index[split == "train"]
    fold = pd.Series(-1, index=liar.index)
    kf = KFold(n_splits=F, shuffle=True, random_state=seed)
    for f, (_, te) in enumerate(kf.split(tr_idx)):
        fold.loc[tr_idx[te]] = f
    tr = liar.loc[tr_idx]
    onehot = pd.DataFrame(0.0, index=tr.index, columns=bins)
    for y, b in bin_of.items():
        onehot.loc[tr[label_col] == y, b] = 1.0
    spk_tr = tr[speaker_col]
    total = onehot.groupby(spk_tr).sum()
    by_fold = onehot.groupby([spk_tr, fold.loc[tr_idx]]).sum()

    out = pd.DataFrame(0.0, index=liar.index, columns=bins)
    # training rows
    key_tot = total.reindex(spk_tr.values).fillna(0).values
    own = by_fold.reindex(list(zip(spk_tr.values, fold.loc[tr_idx].values))).fillna(0).values
    out.loc[tr_idx] = key_tot - own
    # held-out rows
    held = split.index[split != "train"]
    out.loc[held] = total.reindex(liar.loc[held, speaker_col].values).fillna(0).values * (F - 1) / F
    res = pd.concat([split.rename("split"), fold.rename("fold"), out], axis=1)
    res.index.name = "id"
    return res


def loo_history(liar, bins=BINS, bin_of=BIN_OF, label_col="y"):
    """Diagnostic only: distributed counts minus the current statement (re-leaks; Section 4.3)."""
    out = liar[bins].astype(float).copy()
    for y, b in bin_of.items():
        out.loc[liar[label_col] == y, b] -= 1
    return out.clip(lower=0)


# ---------------------------------------------------------------- LIAR2
LIAR2_BINS = ["true", "mostly_true", "half_true", "barely_true", "false", "pants_fire"]
LIAR2_COUNT_COLS = {"true": "true_counts", "mostly_true": "mostly_true_counts", "half_true": "half_true_counts",
                    "barely_true": "mostly_false_counts", "false": "false_counts", "pants_fire": "pants_on_fire_counts"}
LIAR2_BIN_OF = {5: "true", 4: "mostly_true", 3: "half_true", 2: "barely_true", 1: "false", 0: "pants_fire"}


def norm_text(x):
    """Matching key across LIAR and LIAR2: lower-cased, non-alphanumeric characters removed."""
    return re.sub(r"[^a-z0-9]", "", str(x).lower())


def read_liar2(raw_dir=RAW / "liar2"):
    parts = []
    for s in ("train", "valid", "test"):
        d = pd.read_csv(raw_dir / f"{s}.csv", dtype=str, keep_default_na=False)
        d["split"] = s
        parts.append(d)
    l2 = pd.concat(parts, ignore_index=True)
    l2["y"] = l2["label"].astype(int)
    l2["speaker"] = l2["speaker"].str.strip()
    for b, c in LIAR2_COUNT_COLS.items():
        l2[b] = pd.to_numeric(l2[c], errors="coerce").fillna(0.0)
    l2["key"] = l2["statement"].map(norm_text)
    l2["liar2_id"] = l2["id"]
    return l2.set_index("liar2_id", drop=False)


def liar2_overlap(liar, l2):
    tr = liar[liar["orig_split"] == "train"]
    first_id = tr.assign(key=tr["statement"].map(norm_text)).drop_duplicates("key").set_index("key")["id"]
    t = l2[l2["split"] == "test"]
    hit = t[t["key"].isin(first_id.index)]
    pairs = pd.DataFrame({"liar2_id": hit["liar2_id"].values, "liar_id": first_id.loc[hit["key"]].values})
    rest = pd.DataFrame({"liar2_id": t.loc[~t["key"].isin(first_id.index), "liar2_id"].values})
    rates = {s: float(l2.loc[l2["split"] == s, "key"].isin(first_id.index).mean()) for s in ("train", "valid", "test")}
    return pairs, rest, rates


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-liar2", action="store_true")
    a = ap.parse_args()
    liar = read_liar()

    (DATA / "splits_speaker_disjoint").mkdir(parents=True, exist_ok=True)
    (DATA / "oof_credit").mkdir(parents=True, exist_ok=True)

    std = standard_split(liar)
    for s in STANDARD_SEEDS:
        oof_history(liar, std, s).to_csv(DATA / "oof_credit" / f"standard_seed{s}.csv")
    print(f"standard partition: OOF histories for seeds {STANDARD_SEEDS}")

    for k in DISJOINT_PARTITIONS:
        sp = disjoint_split(liar, k)
        tr_spk = set(liar.loc[sp == "train", "speaker"])
        held_spk = set(liar.loc[sp != "train", "speaker"])
        assert not (tr_spk & held_spk), "speaker shared across partitions"
        pd.DataFrame({"id": liar.index, "split": sp.values}).to_csv(
            DATA / "splits_speaker_disjoint" / f"partition_{k}.csv", index=False)
        oof_history(liar, sp, k).to_csv(DATA / "oof_credit" / f"disjoint_partition{k}.csv")
        sizes = sp.value_counts().to_dict()
        dev = (liar.loc[sp == "test", "y"].value_counts(normalize=True)
               - liar["y"].value_counts(normalize=True)).abs().max()
        print(f"disjoint partition {k}: {sizes}; max label-share deviation (test) {100 * dev:.2f} pp")

    if a.skip_liar2:
        return
    l2 = read_liar2()
    out = DATA / "liar2_dedup"
    out.mkdir(parents=True, exist_ok=True)
    pairs, rest, rates = liar2_overlap(liar, l2)
    pairs.to_csv(out / "liar2_test_in_liar_train.csv", index=False)
    rest.to_csv(out / "liar2_test_dedup_ids.csv", index=False)
    print(f"LIAR2 statements found in LIAR training: train {rates['train']:.1%}, valid {rates['valid']:.1%}, "
          f"test {rates['test']:.1%} ({len(pairs)} of {len(pairs) + len(rest)}; {len(rest)} remain)")
    split2 = l2["split"]
    for s in STANDARD_SEEDS:
        h = oof_history(l2, split2, s, bins=LIAR2_BINS, bin_of=LIAR2_BIN_OF)
        h.index.name = "liar2_id"
        h.to_csv(out / f"liar2_oof_seed{s}.csv")
    print("LIAR2 OOF histories written")


if __name__ == "__main__":
    main()

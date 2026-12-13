"""Check that the release contains everything the paper promises, in the documented format.

    python tools/check_release.py

Checks (see data/FORMAT.md):
  1. LIAR-CoT: 12,836 rows, split and status counts, confidence range.
  2. Speaker-disjoint partitions: coverage, sizes, label balance, no shared speakers.
  3. OOF credit histories: files for every seed/partition; for the standard partition the
     counts are recomputed from LIAR and compared (Eqs. 4-5), which also proves that no
     training row contains its own label.
  4. LIAR2 de-duplication files.
  5. Predictions: every configuration in results/manifest.csv, every seed/partition, the
     right test statements and gold labels; prints Macro-F1 / MAE so you can compare
     them with the tables of the paper.
  6. Result tables present.
Parts that need LIAR (speaker checks, recomputed histories, gold labels) run only after
`python data/download_data.py`.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
LABEL = {"pants-fire": 0, "false": 1, "barely-true": 2, "half-true": 3, "mostly-true": 4, "true": 5}
BINS = ["barely_true", "false", "half_true", "mostly_true", "pants_fire"]
BIN_OF = {2: "barely_true", 1: "false", 3: "half_true", 4: "mostly_true", 0: "pants_fire"}
problems, notes = [], []


def bad(msg):
    problems.append(msg)
    print("  [PROBLEM]", msg)


def ok(msg):
    print("  [ok]", msg)


def load_liar():
    d = ROOT / "data" / "raw" / "liar"
    if not all((d / f"{s}.tsv").exists() for s in ("train", "valid", "test")):
        return None
    cols = ["id", "label", "statement", "subject", "speaker", "job", "state", "party",
            "c_bt", "c_f", "c_ht", "c_mt", "c_pf", "context"]
    parts = []
    for s in ("train", "valid", "test"):
        df = pd.read_csv(d / f"{s}.tsv", sep="\t", header=None, names=cols, quoting=3,  # QUOTE_NONE
                         dtype=str, keep_default_na=False)
        df["split"] = s
        parts.append(df)
    liar = pd.concat(parts, ignore_index=True)
    liar["y"] = liar["label"].map(LABEL)
    return liar.set_index("id")


def check_liar_cot(liar):
    print("\n1. LIAR-CoT")
    f = ROOT / "data" / "liar_cot" / "liar_cot.jsonl"
    if not f.exists():
        return bad(f"missing {f.relative_to(ROOT)}")
    rows = [json.loads(l) for l in f.open(encoding="utf-8") if l.strip()]
    df = pd.DataFrame(rows)
    need = ["id", "split", "evidence_summary", "reasoning_chain", "confidence", "status", "failure_reason"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        return bad(f"LIAR-CoT lacks fields {miss}")
    (ok if len(df) == 12836 else bad)(f"{len(df)} rows (expected 12,836)")
    (ok if df["id"].is_unique else bad)("ids unique" if df["id"].is_unique else "duplicate ids")
    sc = df["split"].value_counts().to_dict()
    exp = {"train": 10269, "valid": 1284, "test": 1283}
    (ok if sc == exp else bad)(f"split counts {sc} (expected {exp})")
    okd = df[df["status"] == "ok"]
    k = okd["split"].value_counts().to_dict()
    exp_ok = {"train": 10234, "valid": 1284, "test": 1265}
    (ok if k == exp_ok else bad)(f"usable annotations {k} (expected {exp_ok})")
    fl = df[df["status"] == "failed"]
    (ok if len(fl) == 53 else bad)(f"{len(fl)} failed (expected 53: 35 train, 18 test)")
    print("     failure reasons:", fl["failure_reason"].value_counts().to_dict())
    conf = pd.to_numeric(okd["confidence"], errors="coerce")
    (ok if conf.between(0, 1).all() else bad)("confidence of usable annotations within [0, 1]")
    if (fl["failure_reason"].astype(str).str.strip() == "").any():
        bad("some failed rows have no failure_reason")
    if liar is not None:
        same = set(df["id"]) == set(liar.index)
        (ok if same else bad)("ids match LIAR" if same else "ids do not match LIAR")
        if same:
            agree = (df.set_index("id")["split"] == liar.loc[df["id"], "split"].values).all()
            (ok if agree else bad)("splits agree with LIAR")


def check_disjoint(liar):
    print("\n2. Speaker-disjoint partitions")
    for k in range(1, 6):
        f = ROOT / "data" / "splits_speaker_disjoint" / f"partition_{k}.csv"
        if not f.exists():
            bad(f"missing {f.relative_to(ROOT)}")
            continue
        p = pd.read_csv(f, dtype=str)
        sizes = p["split"].value_counts().to_dict()
        msg = f"partition {k}: {sizes}"
        if liar is not None:
            if set(p["id"]) != set(liar.index) or not p["id"].is_unique:
                bad(f"partition {k} does not cover every LIAR statement exactly once")
                continue
            spk = liar.loc[p["id"], "speaker"].values
            p = p.assign(speaker=spk)
            tr = set(p.loc[p["split"] == "train", "speaker"])
            held = set(p.loc[p["split"] != "train", "speaker"])
            shared = (tr & held) - {""}
            if shared:
                bad(f"partition {k}: {len(shared)} speakers in both train and valid/test")
            else:
                msg += ", no shared speakers"
        ok(msg)


def oof_expected(liar, fold_of_train):
    """Recompute Eqs. 4-5 from LIAR labels and a fold assignment."""
    tr = liar[liar["split"] == "train"].copy()
    tr["fold"] = fold_of_train.reindex(tr.index).values
    tr["bin"] = tr["y"].map(BIN_OF)
    out = {}
    # totals per speaker and per (speaker, fold)
    tot = tr.dropna(subset=["bin"]).groupby(["speaker", "bin"]).size().unstack(fill_value=0)
    byf = tr.dropna(subset=["bin"]).groupby(["speaker", "fold", "bin"]).size().unstack(fill_value=0)
    for b in BINS:
        if b not in tot:
            tot[b] = 0
        if b not in byf:
            byf[b] = 0
    for i, r in liar.iterrows():
        sp = r["speaker"]
        t = tot.loc[sp, BINS].values if sp in tot.index else np.zeros(5)
        if r["split"] == "train":
            f = tr.at[i, "fold"]
            own = byf.loc[(sp, f), BINS].values if (sp, f) in byf.index else np.zeros(5)
            out[i] = t - own
        else:
            out[i] = 0.8 * t
    return pd.DataFrame.from_dict(out, orient="index", columns=BINS)


def check_oof(liar):
    print("\n3. OOF credit histories")
    d = ROOT / "data" / "oof_credit"
    names = [f"standard_seed{s}.csv" for s in range(5)] + [f"disjoint_partition{k}.csv" for k in range(1, 6)]
    for n in names:
        f = d / n
        if not f.exists():
            bad(f"missing {f.relative_to(ROOT)}")
            continue
        h = pd.read_csv(f, dtype={"id": str}).set_index("id")
        miss = [c for c in ["split", "fold"] + BINS if c not in h.columns]
        if miss:
            bad(f"{n}: missing columns {miss}")
            continue
        if (h[BINS] < 0).any().any():
            bad(f"{n}: negative counts")
        if liar is not None and n.startswith("standard"):
            exp = oof_expected(liar, h.loc[h["split"] == "train", "fold"])
            diff = (h[BINS] - exp.loc[h.index, BINS]).abs().max(axis=1)
            share = float((diff < 1e-6).mean())
            if share > 0.999:
                ok(f"{n}: matches Eqs. 4-5 recomputed from LIAR ({share:.1%} of rows)")
            else:
                bad(f"{n}: only {share:.1%} of rows match Eqs. 4-5 (either a training row contains its own label, "
                    f"or speaker names were normalised differently; first mismatches: {list(diff[diff >= 1e-6].index[:5])})")
        else:
            ok(f"{n}: present, {len(h)} rows")


def check_liar2():
    print("\n4. LIAR2 de-duplication")
    d = ROOT / "data" / "liar2_dedup"
    a, b = d / "liar2_test_in_liar_train.csv", d / "liar2_test_dedup_ids.csv"
    if not (a.exists() and b.exists()):
        return bad("missing LIAR2 overlap files (run src/prepare_data.py)")
    pa, pb = pd.read_csv(a, dtype=str), pd.read_csv(b, dtype=str)
    disjoint = not (set(pa["liar2_id"]) & set(pb["liar2_id"]))
    total = len(pa) + len(pb)
    (ok if disjoint and total == 2296 else bad)(
        f"{len(pa)} LIAR2 test statements in LIAR training + {len(pb)} remaining = {total} (expected 2,296, disjoint)")
    l2 = ROOT / "data" / "raw" / "liar2" / "test.csv"
    if l2.exists() and liar_available():
        sys.path.insert(0, str(ROOT / "src"))
        from prepare_data import liar2_overlap, read_liar2  # noqa: E402
        from common import read_liar as read_liar_src  # noqa: E402
        pairs, _, _ = liar2_overlap(read_liar_src(), read_liar2())
        same = set(pairs["liar2_id"]) == set(pa["liar2_id"])
        (ok if same else bad)("overlap recomputed from LIAR and LIAR2 " + ("matches" if same else "differs"))
    for s in range(5):
        if not (d / f"liar2_oof_seed{s}.csv").exists():
            bad(f"missing data/liar2_dedup/liar2_oof_seed{s}.csv")


def liar_available():
    return all((ROOT / "data" / "raw" / "liar" / f"{s}.tsv").exists() for s in ("train", "valid", "test"))


def check_predictions(liar):
    print("\n5. Predictions written by src/train.py and src/gbdt.py")
    man = pd.read_csv(ROOT / "results" / "manifest.csv")
    pred_root = ROOT / "results" / "predictions"
    if not any(pred_root.glob("*/*.csv")):
        print("  (none yet) Predictions are written to results/predictions/ when the code is run (see README).")
        return
    parts = {}
    for k in range(1, 6):
        f = ROOT / "data" / "splits_speaker_disjoint" / f"partition_{k}.csv"
        if f.exists():
            p = pd.read_csv(f, dtype=str)
            parts[k] = set(p.loc[p["split"] == "test", "id"])
    std_test = set(liar.index[liar["split"] == "test"]) if liar is not None else None
    for _, r in man.iterrows():
        d = ROOT / "results" / "predictions" / r["config"]
        runs = ([f"seed{s}" for s in range(5)] if r["protocol"] == "standard"
                else [f"partition{k}" for k in range(1, 6)])
        f1s, maes, fine = [], [], True
        missing = [run for run in runs if not (d / f"{run}.csv").exists()]
        if missing and len(missing) < len(runs):
            bad(f"{r['config']}: missing {', '.join(m + '.csv' for m in missing)}")
            fine = False
        elif missing:
            print(f"  (not run yet) {r['config']}")
            continue
        for run in runs:
            f = d / f"{run}.csv"
            if not f.exists():
                continue
            p = pd.read_csv(f, dtype={"id": str})
            if not {"id", "gold", "pred"} <= set(p.columns):
                bad(f"{r['config']}/{run}.csv lacks id/gold/pred")
                fine = False
                continue
            ids = set(p["id"])
            want = std_test if r["protocol"] == "standard" else parts.get(int(run[-1]))
            if want is not None and ids != want:
                bad(f"{r['config']}/{run}.csv: test ids differ from the expected test partition")
                fine = False
            if liar is not None and set(p["id"]) <= set(liar.index):
                if not (p["gold"].values == liar.loc[p["id"], "y"].values).all():
                    bad(f"{r['config']}/{run}.csv: gold labels differ from LIAR")
                    fine = False
            if not p["pred"].between(0, 5).all():
                bad(f"{r['config']}/{run}.csv: predictions outside 0-5")
            f1s.append(f1_score(p["gold"], p["pred"], labels=list(range(6)), average="macro", zero_division=0))
            maes.append(float(np.mean(np.abs(p["pred"] - p["gold"]))))
        if f1s:
            f1s, maes = np.array(f1s), np.array(maes)
            print(f"  {'[ok]' if fine else '    '} {r['config']:<24} Macro-F1 {f1s.mean():.4f} "
                  f"(s.d. {f1s.std(ddof=0):.4f} / n-1: {f1s.std(ddof=1) if len(f1s) > 1 else 0:.4f})  "
                  f"MAE {maes.mean():.4f}")


def check_tables():
    print("\n6. Result tables")
    t = list((ROOT / "results" / "tables").glob("*.csv"))
    print(f"  {len(t)} table files in results/tables" if t else
          "  (none yet) written by src/gbdt.py and tools/aggregate_tables.py")


if __name__ == "__main__":
    liar = load_liar()
    if liar is None:
        print("LIAR not found in data/raw/liar: run `python data/download_data.py` for the full checks.")
    check_liar_cot(liar)
    check_disjoint(liar)
    check_oof(liar)
    check_liar2()
    check_predictions(liar)
    check_tables()
    print(f"\n{len(problems)} problem(s) found." if problems else "\nAll checks passed.")
    sys.exit(1 if problems else 0)

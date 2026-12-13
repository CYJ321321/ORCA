"""Shared constants, readers and metrics."""
import json
import os
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
RESULTS = ROOT / "results"

LABELS = ["pants-fire", "false", "barely-true", "half-true", "mostly-true", "true"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
K = len(LABELS)
# LIAR's five credit-history bins, in the column order of the LIAR files.
BINS = ["barely_true", "false", "half_true", "mostly_true", "pants_fire"]
# label id -> bin name (true has no bin, matching LIAR's convention)
BIN_OF = {2: "barely_true", 1: "false", 3: "half_true", 4: "mostly_true", 0: "pants_fire"}
LIAR_COLS = ["id", "label", "statement", "subject", "speaker", "job", "state", "party",
             *BINS, "context"]


def read_liar(raw_dir=RAW / "liar"):
    """Read LIAR with quote processing disabled (otherwise rows with unbalanced quotes merge)."""
    parts = []
    for s in ("train", "valid", "test"):
        df = pd.read_csv(Path(raw_dir) / f"{s}.tsv", sep="\t", header=None, names=LIAR_COLS,
                         quoting=3, dtype=str, keep_default_na=False)
        df["orig_split"] = s
        parts.append(df)
    liar = pd.concat(parts, ignore_index=True)
    assert liar["id"].is_unique and len(liar) == 12836, "unexpected LIAR files"
    liar["y"] = liar["label"].map(LABEL2ID)
    assert liar["y"].notna().all()
    for b in BINS:
        liar[b] = pd.to_numeric(liar[b], errors="coerce").fillna(0.0)
    for c in ("speaker", "job", "state", "party"):
        liar[c] = liar[c].str.strip()
    return liar.set_index("id", drop=False)


def read_liar_cot(path=DATA / "liar_cot" / "liar_cot.jsonl"):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    return pd.DataFrame(rows).set_index("id")


def read_justifications(raw_dir=RAW / "liar_plus"):
    """LIAR-PLUS justifications (Alhindi et al., 2018), keyed by LIAR id.

    LIAR-PLUS lines are `index, id, label, ... , context, justification`; some
    justifications contain line breaks, so continuation lines are appended."""
    just = {}
    start = re.compile(r"^\d+\t\d+\.json\t")
    for f in ("train2.tsv", "val2.tsv", "test2.tsv"):
        cur = None
        for line in open(Path(raw_dir) / f, encoding="utf-8"):
            line = line.rstrip("\n")
            if start.match(line):
                fields = line.split("\t")
                cur = fields[1]
                just[cur] = fields[15] if len(fields) > 15 else ""
            elif cur is not None:
                just[cur] = (just[cur] + " " + line).strip()
    return just


def metrics(gold, pred):
    gold, pred = np.asarray(gold), np.asarray(pred)
    return {
        "macro_f1": f1_score(gold, pred, labels=list(range(K)), average="macro", zero_division=0),
        "weighted_f1": f1_score(gold, pred, labels=list(range(K)), average="weighted", zero_division=0),
        "mae": float(np.abs(gold - pred).mean()),
        "accuracy": accuracy_score(gold, pred),
        "off2": float((np.abs(gold - pred) >= 2).mean()),
    }


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass

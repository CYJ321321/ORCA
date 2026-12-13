"""Download LIAR, LIAR2 and LIAR-PLUS into data/raw/.

LIAR, LIAR2 and LIAR-PLUS are not redistributed in this repository. Run:

    python data/download_data.py

Resulting layout:
    data/raw/liar/{train,valid,test}.tsv
    data/raw/liar2/{train,valid,test}.csv
    data/raw/liar_plus/{train2,val2,test2}.tsv

If a download fails (URLs can move), download the files manually from the
sources printed below and place them at the paths above.
"""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

RAW = Path(__file__).resolve().parent / "raw"

# Original LIAR release (Wang, 2017).
LIAR_ZIP = "https://www.cs.ucsb.edu/~william/data/liar_dataset.zip"
# LIAR2 (Xu & Kechadi, 2024), Hugging Face dataset chengxuphd/liar2
# (also at https://github.com/chengxuphd/liar2).
LIAR2_BASE = "https://huggingface.co/datasets/chengxuphd/liar2/resolve/main/"
LIAR2_FILES = ["train.csv", "valid.csv", "test.csv"]
# LIAR-PLUS justifications (Alhindi et al., 2018), used only by the Alhindi et al. baseline.
LIAR_PLUS_BASE = "https://raw.githubusercontent.com/Tariq60/LIAR-PLUS/master/dataset/tsv/"
LIAR_PLUS_FILES = ["train2.tsv", "val2.tsv", "test2.tsv"]


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def get_liar() -> bool:
    out = RAW / "liar"
    out.mkdir(parents=True, exist_ok=True)
    if all((out / f"{s}.tsv").exists() for s in ("train", "valid", "test")):
        print("LIAR already present.")
        return True
    try:
        data = fetch(LIAR_ZIP)
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for s in ("train", "valid", "test"):
                (out / f"{s}.tsv").write_bytes(z.read(f"{s}.tsv"))
        print("LIAR downloaded to", out)
        return True
    except Exception as e:  # noqa: BLE001
        print(f"Could not download LIAR ({e}).\n  Download {LIAR_ZIP} manually and "
              f"extract train.tsv, valid.tsv, test.tsv into {out}")
        return False


def get_liar2() -> bool:
    out = RAW / "liar2"
    out.mkdir(parents=True, exist_ok=True)
    ok = True
    for f in LIAR2_FILES:
        if (out / f).exists():
            continue
        try:
            (out / f).write_bytes(fetch(LIAR2_BASE + f))
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"Could not download LIAR2 {f} ({e}).\n  Get it from "
                  "https://huggingface.co/datasets/chengxuphd/liar2 or "
                  f"https://github.com/chengxuphd/liar2 and place it in {out}")
    if ok:
        print("LIAR2 present in", out)
    return ok


def get_liar_plus() -> bool:
    out = RAW / "liar_plus"
    out.mkdir(parents=True, exist_ok=True)
    ok = True
    for f in LIAR_PLUS_FILES:
        if (out / f).exists():
            continue
        try:
            (out / f).write_bytes(fetch(LIAR_PLUS_BASE + f))
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"Could not download LIAR-PLUS {f} ({e}).\n  Get it from "
                  f"https://github.com/Tariq60/LIAR-PLUS (dataset/tsv) and place it in {out}")
    if ok:
        print("LIAR-PLUS present in", out)
    return ok


if __name__ == "__main__":
    good = get_liar() & get_liar2() & get_liar_plus()
    sys.exit(0 if good else 1)

"""Convert the raw GPT-4o annotation output into the released LIAR-CoT file.

    python tools/build_liar_cot.py --raw <dir with {train,valid,test}_with_cot.tsv>

Input: the annotation run's TSV files, one per LIAR split. Each line holds the 14 LIAR
columns followed by six annotation columns (true_cnt, llm_score, llm_reason,
cot_evidence, cot_reasoning, cot_confidence). Lines are read without quote handling,
exactly as LIAR itself must be read.

Output: data/liar_cot/liar_cot.jsonl in the format of data/FORMAT.md, and, with
--write-liar, the LIAR columns as data/raw/liar/{split}.tsv (git-ignored; not released).

Failure rules (paper Section 3.5.4 and Appendix B):
  * absent      -- the line has only the 14 LIAR columns (no annotation was written);
  * corrupted   -- the statement was annotated from text corrupted by a file-parsing
                   error (unbalanced quotation marks merged it with other lines), so the
                   rationale is about a different statement; listed in CORRUPTED below;
  * invalid     -- the confidence is not a number in [0, 1].
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIAR_COLS = ["id", "label", "statement", "subject", "speaker", "job", "state", "party",
             "barely_true_cnt", "false_cnt", "half_true_cnt", "mostly_true_cnt",
             "pants_fire_cnt", "context"]
ANN_COLS = ["true_cnt", "llm_score", "llm_reason", "cot_evidence", "cot_reasoning", "cot_confidence"]
# Statements whose rationale was generated from corrupted input text. Identified by
# unbalanced quotation marks together with a rationale about an unrelated claim.
CORRUPTED = {"1638.json", "2724.json", "1508.json", "789.json", "945.json",  # train
             "457.json", "624.json"}                                          # test


def read_split(path, split):
    lines = path.read_text(encoding="utf-8").split("\n")
    header = lines[0].split("\t")
    assert header == LIAR_COLS + ANN_COLS, f"unexpected header in {path}"
    out = []
    for line in lines[1:]:
        if not line:
            continue
        f = line.split("\t")
        rec = dict(zip(LIAR_COLS, f[:14]))
        if len(f) == 14:
            ann = None
        elif len(f) == 20:
            ann = dict(zip(ANN_COLS, f[14:]))
        else:  # a line with extra empty fields; the annotation is in the last six
            ann = dict(zip(ANN_COLS, f[-6:]))
        out.append((split, rec, ann))
    return out


def to_release(split, rec, ann):
    row = {"id": rec["id"], "split": split, "evidence_summary": "", "reasoning_chain": "",
           "confidence": None, "status": "failed", "failure_reason": ""}
    if ann is None:
        row["failure_reason"] = "absent from the annotation run"
        return row
    if rec["id"] in CORRUPTED:
        row["failure_reason"] = "annotated from text corrupted by a file-parsing error"
        return row
    try:
        c = float(ann["cot_confidence"])
    except ValueError:
        c = None
    if c is None or not 0.0 <= c <= 1.0 or not ann["cot_evidence"].strip() or not ann["cot_reasoning"].strip():
        row["failure_reason"] = "invalid confidence value"
        return row
    row.update(evidence_summary=ann["cot_evidence"].strip(), reasoning_chain=ann["cot_reasoning"].strip(),
               confidence=c, status="ok")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, type=Path)
    ap.add_argument("--write-liar", action="store_true")
    a = ap.parse_args()
    rows, liar = [], {}
    for split in ("train", "valid", "test"):
        recs = read_split(a.raw / f"{split}_with_cot.tsv", split)
        liar[split] = [r for _, r, _ in recs]
        rows += [to_release(*x) for x in recs]
    out = ROOT / "data" / "liar_cot" / "liar_cot.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {out.relative_to(ROOT)}: {len(rows)} rows")
    if a.write_liar:
        d = ROOT / "data" / "raw" / "liar"
        d.mkdir(parents=True, exist_ok=True)
        for split, recs in liar.items():
            (d / f"{split}.tsv").write_text(
                "".join("\t".join(r[c] for c in LIAR_COLS) + "\n" for r in recs), encoding="utf-8")
        print(f"wrote {d.relative_to(ROOT)}/{{train,valid,test}}.tsv (git-ignored)")


if __name__ == "__main__":
    main()

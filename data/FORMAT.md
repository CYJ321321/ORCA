# Data and result file formats

All files are UTF-8. Statement identifiers are the LIAR identifiers exactly as they
appear in the first column of the LIAR TSV files (e.g. `2635.json`).
Labels are ordinal integers:

| label | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| LIAR class | pants-fire | false | barely-true | half-true | mostly-true | true |

## `data/liar_cot/liar_cot.jsonl` — LIAR-CoT (paper Appendix B)

One JSON object per line, one line for each of the 12,836 statements of the standard partition.

| field | type | description |
|---|---|---|
| `id` | string | LIAR statement identifier |
| `split` | string | `train`, `valid` or `test` |
| `evidence_summary` | string | GPT-4o evidence summary (empty if failed) |
| `reasoning_chain` | string | GPT-4o reasoning chain (empty if failed) |
| `confidence` | number or null | GPT-4o probability that the statement is accurate, in [0, 1] |
| `status` | string | `ok` or `failed` |
| `failure_reason` | string | empty for `ok`; otherwise the reason |

Gold labels and LIAR metadata are **not** included; join on `id` with LIAR.
Expected: 12,783 `ok` (10,234 / 1,284 / 1,265) and 53 `failed` (35 train, 18 test).

## `data/splits_speaker_disjoint/partition_{1..5}.csv` — speaker-disjoint partitions

Columns: `id,split` with `split` in `train` / `valid` / `test`.
Every LIAR statement appears exactly once per file; no speaker occurs both in
`train` and in `valid`/`test`.

## `data/oof_credit/` — out-of-fold credit histories (paper Eqs. 4–5)

One file per protocol and seed:

* `standard_seed{0..4}.csv` — standard partition, seeds 0–4
* `disjoint_partition{1..5}.csv` — speaker-disjoint partitions

Columns:

| column | description |
|---|---|
| `id` | LIAR statement identifier |
| `split` | `train` / `valid` / `test` |
| `fold` | OOF fold of a training statement (0–4); `-1` for validation and test |
| `barely_true`, `false`, `half_true`, `mostly_true`, `pants_fire` | OOF counts **before** min–max normalisation |

Training rows: counts over training statements of the same speaker in the other four folds (Eq. 4).
Validation/test rows: (F−1)/F × counts over all training statements of the same speaker (Eq. 5).

## `data/liar2_dedup/` — LIAR2 overlap and leakage-free histories (paper Section 4.8)

* `liar2_test_in_liar_train.csv` — `liar2_id,liar_id`: the LIAR2 test statements that occur in LIAR training
  (match on the statement text lower-cased with non-alphanumeric characters removed)
* `liar2_test_dedup_ids.csv` — `liar2_id`: the remaining test statements
* `liar2_oof_seed{0..4}.csv` — `liar2_id,split,fold` and six bins (`true`, `mostly_true`, `half_true`,
  `barely_true` (LIAR2 `mostly_false`), `false`, `pants_fire`), before normalisation

## `results/predictions/<config>/` — per-seed test predictions

* standard partition: `seed0.csv` … `seed4.csv`
* speaker-disjoint partitions: `partition1.csv` … `partition5.csv`

Columns: `id,gold,pred` (integers 0–5) and `p0`…`p5`, the CE-head class probabilities
(the prediction itself comes from the CORAL head whenever the configuration has one).
The configuration names are listed in `results/manifest.csv`.

## `results/tables/`

One CSV per table of the paper (e.g. `table7_main.csv`), with mean and standard deviation
over seeds for every metric reported, including Weighted-F1 for every configuration.

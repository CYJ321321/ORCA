# Credibility-Aware Ordinal Learning for Fine-Grained Fake News Detection with LLM Supervision

Code and data for the paper *"Credibility-Aware Ordinal Learning for Fine-Grained Fake News
Detection with LLM Supervision"* (under review).
This anonymised copy is provided for peer review.

Per-seed predictions, training logs and result tables are written to `results/` when the code is run.

| Paper | Files |
|---|---|
| LIAR-CoT, 12,783 GPT-4o annotations (Sec. 3.5.1, App. A–B) | `data/liar_cot/liar_cot.jsonl` (built by `tools/build_liar_cot.py`) |
| Speaker-disjoint partitions (Sec. 4.2.1) | `data/splits_speaker_disjoint/partition_{1..5}.csv` |
| Out-of-fold credit histories, every seed (Eqs. 4–5) | `data/oof_credit/` |
| LIAR2 overlap and de-duplicated test set (Sec. 4.8) | `data/liar2_dedup/` |
| Partitions, OOF histories, LIAR2 matching | `src/prepare_data.py` |
| ORCA (MGSM, OCM/CORAL, LATM) and all re-implemented baselines | `src/models.py` |
| Every configuration of Tables 7, 9, 10, 12 with its hyperparameters (Table 5) | `src/configs.py` |
| Training and evaluation | `src/train.py` |
| Hyperparameter selection on validation (Sec. 3.6) | `src/tune.py` |
| Metadata-only GBDT, leakage probes (Tables 6, 7, 12, 13) | `src/gbdt.py` |
| Cost (Table 14) | `src/measure_cost.py` |
| Per-seed test predictions of every configuration (written when run) | `results/predictions/` (list in `results/manifest.csv`) |
| Training logs: curves, selected epoch, time, memory (written when run) | `results/logs/` |
| All table values, incl. Weighted-F1, and every paired test (written when run) | `results/tables/` (`tools/aggregate_tables.py`) |
| Paired significance tests (Sec. 4.2.2) | `tools/paired_tests.py` |

File formats are documented in [`data/FORMAT.md`](data/FORMAT.md). `bash run_all.sh` runs everything.

## 1. Setup

```bash
conda create -n orca python=3.9 -y && conda activate orca
pip install -r requirements.txt
python data/download_data.py      # LIAR, LIAR2 and LIAR-PLUS are not redistributed; this downloads them
```

LIAR must be read with quote processing disabled (`quoting=csv.QUOTE_NONE`); otherwise rows with
unbalanced quotation marks are merged and lost (Sec. 4.2.1).

## 2. Check the released files (no GPU, about a minute)

```bash
python tools/check_release.py     # formats, counts, OOF histories recomputed from LIAR, LIAR2 matching
```

## 3. Data preparation and leakage probes (CPU, about 15 minutes)

```bash
python src/prepare_data.py        # partitions, OOF histories (seeds 0-4, partitions 1-5), LIAR2 matching
python src/gbdt.py                # Table 6, GBDT rows of Tables 7 and 12, Table 13
```

## 4. Train and evaluate (one NVIDIA A30, 24 GB; about 13 min per ORCA run)

```bash
python src/train.py --config orca --seed 0                      # standard partition, seeds 0-4
python src/train.py --config orca_disjoint --partition 1        # speaker-disjoint partitions 1-5
python tools/aggregate_tables.py                                # results/tables/
python tools/paired_tests.py orca roberta_base                  # one paired comparison (Macro-F1)
python tools/paired_tests.py orca roberta_base --metric mae     # ... and MAE
```

A seed fixes initialisation, data order, the OOF fold assignment and dropout masks. Configuration
names follow `results/manifest.csv`; `python src/train.py --help` lists the options.
Hyperparameters were selected on the validation partition with `src/tune.py` (groups `lam`,
`p_id`, `alpha`, `kd`, in this order; three tuning seeds).

## 5. LIAR-CoT

`data/liar_cot/liar_cot.jsonl` holds one record per statement of the standard LIAR partition:
`id, split, evidence_summary, reasoning_chain, confidence, status, failure_reason`.
Annotations were produced with `gpt-4o-2024-05-13` (temperature 0.2, at most 512 output tokens);
the annotation specification is in Appendix A of the paper. The snapshot was retired on
23 October 2026, so these files, not the model, are the reproducible artefact. Rationales are not
verified by humans and may contain factual errors; they are released as training signal, not as
fact-checks. 53 statements have no usable annotation (`status = failed`, with the reason).
Only training-partition annotations are used in training.

## 6. Licence

Code: MIT (see `LICENSE`). LIAR-CoT, partitions and OOF histories: CC BY-NC 4.0
(see `DATA_LICENSE.md`). LIAR, LIAR2 and LIAR-PLUS remain under their own terms and are not included.

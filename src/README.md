# Source code

| File | Content |
|---|---|
| `common.py` | labels, LIAR / LIAR-CoT / LIAR-PLUS readers (quote processing disabled), metrics, seeding |
| `prepare_data.py` | speaker-disjoint partitions, OOF credit histories (Eqs. 4–5), LOO histories, LIAR2 matching and OOF |
| `data.py` | one run's data: partition, min–max normalised histories, speaker vocabularies (missing = 0, unknown = 1, min. frequency 2), LIAR-CoT, sample weights (Eq. 18 and the controls of Table 10), tokenisation |
| `models.py` | ORCA (MGSM, CORAL head, LATM teacher branch and gate), Liu et al. BERT, Wang et al. CNN, Long et al. LSTM, Kirilin & Strube, Alhindi et al.; losses (CE + λ·CORAL, Eq. 16 distillation, batch objective of Section 3.6) |
| `configs.py` | every configuration of `results/manifest.csv` with the selected hyperparameters |
| `train.py` | training (AdamW, 2e-5 / 1e-3, warm-up 10 %, bf16, clipping 1.0, early stopping on the student's validation Macro-F1) and test predictions |
| `tune.py` | sequential validation search over λ, p_id, α, (μ, τ) with three tuning seeds |
| `gbdt.py` | metadata-only GBDT with raw / LOO / OOF histories on LIAR (standard and disjoint) and LIAR2 |
| `measure_cost.py` | Table 14 |

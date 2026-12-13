# Data licence

The following files are released under the Creative Commons Attribution-NonCommercial 4.0
International licence (CC BY-NC 4.0, https://creativecommons.org/licenses/by-nc/4.0/):

* `data/liar_cot/` (GPT-4o rationales and confidence scores for LIAR)
* `data/splits_speaker_disjoint/`, `data/oof_credit/`, `data/liar2_dedup/`
* `results/predictions/`, `results/tables/`

They are intended for research use, consistent with the research-only terms of LIAR and with the
OpenAI terms of use applicable when the annotations were generated.

LIAR (Wang, 2017) and LIAR2 (Xu & Kechadi, 2024) are **not** redistributed here; obtain them with
`python data/download_data.py` and use them under their own terms. The files above contain only
statement identifiers, derived counts and model outputs, never LIAR statements, labels or metadata
(prediction files contain gold labels as integers so that metrics can be recomputed).

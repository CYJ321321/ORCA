#!/usr/bin/env bash
# Reproduce every number of the paper.  Run from the repository root.
#   bash run_all.sh            # everything
#   bash run_all.sh neural     # only the neural configurations
# GPU time on one A30: ORCA ~13 min per run; all 25 neural configurations x 5 runs ~ 20-30 h.
set -euo pipefail
cd "$(dirname "$0")"
STAGE="${1:-all}"

if [[ "$STAGE" == all ]]; then
  python data/download_data.py                       # LIAR, LIAR2, LIAR-PLUS -> data/raw/ (not redistributed)
  python src/prepare_data.py                         # partitions, OOF histories, LIAR2 matching
  python src/gbdt.py                                 # Table 6, GBDT rows of Tables 7 and 12, Table 13
fi

# neural configurations (results/manifest.csv)
STANDARD="roberta_base orca liu_bert wang_cnn long_lstm kirilin_strube alhindi orca_raw \
roberta_coral mgsm_categorical mgsm_full latm_weight_only orca_wo_coral orca_wo_mgsm orca_wo_name \
orca_wo_iddrop none_class_reweight none_prob_weight none_decisive_unnorm zero_uniform zero_eq18 distill_uniform"
DISJOINT="roberta_base_disjoint orca_wo_name_disjoint orca_disjoint"

for c in $STANDARD; do
  for s in 0 1 2 3 4; do
    [[ -f results/predictions/$c/seed$s.csv ]] && continue      # resume after interruption
    python src/train.py --config "$c" --seed "$s" 2>&1 | tee -a results/train.log
  done
done
for c in $DISJOINT; do
  for k in 1 2 3 4 5; do
    [[ -f results/predictions/$c/partition$k.csv ]] && continue
    python src/train.py --config "$c" --partition "$k" 2>&1 | tee -a results/train.log
  done
done

python tools/aggregate_tables.py                     # results/tables/*.csv incl. paired tests and strata
python src/measure_cost.py                           # Table 14
python tools/check_release.py

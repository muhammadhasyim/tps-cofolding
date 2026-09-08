#!/usr/bin/env bash
# Generate STATE (MBAR journal) fes_four plots for active class-ladder + FES survey runs.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
PY="${ROOT}/.pixi/envs/default/bin/python"
LOG_DIR="${ROOT}/logs"
mkdir -p "${LOG_DIR}"
PLOT=( "${PY}" scripts/plot_shoot_edm_four_fes.py --state-height-rule mbar )

runs=(
  outputs/shoot_edm_class_ladder_journal/chignolin/unsteered
  outputs/shoot_edm_class_ladder_journal/chignolin/steer
  outputs/shoot_edm_class_ladder_journal/cryptic/unsteered
  outputs/shoot_edm_class_ladder_journal/cryptic/steer
  outputs/shoot_edm_class_ladder_journal/kinase/unsteered
  outputs/shoot_edm_class_ladder_journal/kinase/steer
  outputs/shoot_edm_class_ladder_journal/mek1/unsteered
  outputs/shoot_edm_class_ladder_journal/mek1/steer
  outputs/mek1_fes_survey_100kbt_fixedsigma_pathweight_journal_v3/replay
  outputs/mek1_fes_survey_100kbt_fixedsigma_pathweight_journal_v3/metad
  outputs/fes_survey_100kbt_pathweight_journal_v3_slurm/chignolin/explore
  outputs/fes_survey_100kbt_pathweight_journal_v3_slurm/chignolin/metad
  outputs/fes_survey_100kbt_pathweight_journal_v3_slurm/mek1/explore
  outputs/fes_survey_100kbt_pathweight_journal_v3_slurm/mek1/metad
  outputs/fes_survey_100kbt_pathweight_journal_v3_slurm/cryptic/explore
  outputs/fes_survey_100kbt_pathweight_journal_v3_slurm/cryptic/metad
  outputs/fes_survey_100kbt_pathweight_journal_v3_slurm/1a9u/explore
  outputs/fes_survey_100kbt_pathweight_journal_v3_slurm/1a9u/metad
  outputs/fes_survey_100kbt_pathweight_journal_v3_slurm/kinase/explore
  outputs/fes_survey_100kbt_pathweight_journal_v3_slurm/kinase/metad
)

for run in "${runs[@]}"; do
  tag="${run//\//_}"
  log="${LOG_DIR}/fes_four_mbar_${tag}.log"
  echo "=== $(date -Is) ${run} ===" | tee -a "${LOG_DIR}/fes_four_mbar_batch.log"
  if "${PLOT[@]}" "${run}" 2>&1 | tee "${log}"; then
    echo "OK ${run}" | tee -a "${LOG_DIR}/fes_four_mbar_batch.log"
  else
    echo "FAIL ${run} exit=$?" | tee -a "${LOG_DIR}/fes_four_mbar_batch.log"
  fi
done

echo "=== batch complete $(date -Is) ===" | tee -a "${LOG_DIR}/fes_four_mbar_batch.log"

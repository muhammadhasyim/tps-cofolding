#!/usr/bin/env bash
# MEK1 long-run quartet: four-estimator FES with STATE journal heights = SNIS.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
PY="${ROOT}/.pixi/envs/default/bin/python"
LOG_DIR="${ROOT}/logs"
mkdir -p "${LOG_DIR}"
PLOT=(
  "${PY}" scripts/plot_shoot_edm_four_fes.py
  --state-height-rule snis
  --fit-axes balanced
  --balanced-fes-vmax-kbt 50
  --device auto
  --kernel-scout-bins 64
  --parallel "${FES_PARALLEL:-4}"
)

runs=(
  outputs/mek1_fes_survey_fixedsigma_replay_long_slurm
  outputs/mek1_opes_composite_pt_v1_long/explore
  outputs/mek1_fes_survey_fixedsigma_metad_pergroup_long/metad
  outputs/mek1_opes_composite_pt_v1_metad_long_slurm
)

batch_log="${LOG_DIR}/fes_four_mek1_long_snis_batch.log"
echo "=== batch start $(date -Is) ===" | tee -a "${batch_log}"

for run in "${runs[@]}"; do
  tag="${run//\//_}"
  log="${LOG_DIR}/fes_four_mek1_long_snis_${tag}.log"
  echo "=== $(date -Is) ${run} ===" | tee -a "${batch_log}"
  if "${PLOT[@]}" "${run}" 2>&1 | tee "${log}"; then
    echo "OK ${run}" | tee -a "${batch_log}"
  else
    echo "FAIL ${run} exit=$?" | tee -a "${batch_log}"
    exit 1
  fi
done

echo "=== batch complete $(date -Is) ===" | tee -a "${batch_log}"

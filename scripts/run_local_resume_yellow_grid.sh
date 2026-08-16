#!/usr/bin/env bash
# Local concurrent resume for yellow + grid_mismatch perturbation cells.
# Uses 2 GPUs (CUDA 0/1). Does not touch SLURM wrap jobs.
#
# Usage (from repo root, on a GPU node):
#   nohup bash scripts/run_local_resume_yellow_grid.sh \
#     > logs/local_resume_yellow_grid.log 2>&1 &
#
# Env:
#   N_ROUNDS=500000   (default)
#   MAX_PARALLEL=2    (default; one job per GPU)
#   SKIP_PREP=1

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
mkdir -p logs outputs/analysis

N_ROUNDS="${N_ROUNDS:-500000}"
MAX_PARALLEL="${MAX_PARALLEL:-2}"
SKIP_PREP="${SKIP_PREP:-1}"
RESUME="${RESUME:-auto}"

# Priority: yellow first (closest to green), then grid_mismatch
CELLS=(
  "outputs/perturbation_ladder/confornet_phi/1a9u|confornet_phi|1a9u"
  "outputs/perturbation_ladder/confornet_phi/kinase|confornet_phi|kinase"
  "outputs/perturbation_ladder/boltz2/kinase|boltz2|kinase"
  "outputs/perturbation_ladder/afsample3_p0.2/4dgm|afsample3_p0.2|4dgm"
  "outputs/perturbation_ladder/afsample3_p0.2/O74933|afsample3_p0.2|O74933"
  "outputs/perturbation_ladder/afsample3_p0.2/P0AEX9|afsample3_p0.2|P0AEX9"
  "outputs/perturbation_ladder/afsample3_p0.2/P79345|afsample3_p0.2|P79345"
  "outputs/calibration_validation/boltz2/chignolin|boltz2|chignolin"
)

_run_one() {
  local out="$1" model="$2" target="$3" gpu="$4"
  local log="logs/local_resume_${model}_${target}.log"
  echo "[$(date -Is)] START gpu=${gpu} ${model}/${target} -> ${out}" | tee -a outputs/analysis/local_resume.log
  CUDA_VISIBLE_DEVICES="${gpu}" \
    TARGET="${target}" MODEL="${model}" OUTPUT="${out}" \
    N_ROUNDS="${N_ROUNDS}" MODE=prod RESUME="${RESUME}" SKIP_PREP="${SKIP_PREP}" \
    bash scripts/slurm/run_oneopes_score_tempering.slurm \
    >"${log}" 2>&1
  local rc=$?
  echo "[$(date -Is)] END gpu=${gpu} ${model}/${target} rc=${rc}" | tee -a outputs/analysis/local_resume.log
  return "${rc}"
}

echo "[$(date -Is)] local resume: ${#CELLS[@]} cells, max_parallel=${MAX_PARALLEL}, n_rounds=${N_ROUNDS}" \
  | tee outputs/analysis/local_resume.log

idx=0
declare -A PIDS=()
declare -A GPU_OF=()

_wait_slot() {
  while (( ${#PIDS[@]} >= MAX_PARALLEL )); do
    for pid in "${!PIDS[@]}"; do
      if ! kill -0 "${pid}" 2>/dev/null; then
        wait "${pid}" || true
        unset "PIDS[${pid}]"
        unset "GPU_OF[${pid}]"
      fi
    done
    sleep 30
  done
}

_free_gpu() {
  local used=""
  for pid in "${!GPU_OF[@]}"; do
    used+=" ${GPU_OF[${pid}]}"
  done
  for g in $(seq 0 $((MAX_PARALLEL - 1))); do
    if [[ " ${used} " != *" ${g} "* ]]; then
      echo "${g}"
      return
    fi
  done
  echo "0"
}

for entry in "${CELLS[@]}"; do
  IFS='|' read -r out model target <<<"${entry}"
  _wait_slot
  gpu="$(_free_gpu)"
  _run_one "${out}" "${model}" "${target}" "${gpu}" &
  pid=$!
  PIDS[${pid}]=1
  GPU_OF[${pid}]="${gpu}"
  idx=$((idx + 1))
done

for pid in "${!PIDS[@]}"; do
  wait "${pid}" || true
done

echo "[$(date -Is)] all local resumes finished" | tee -a outputs/analysis/local_resume.log

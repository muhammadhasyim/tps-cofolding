#!/usr/bin/env bash
#SBATCH --job-name=ablation_packed
#SBATCH --account=torch_pr_283_chemistry
#SBATCH --partition=a100_chemistry
#SBATCH --qos=gpu48
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=240G
#SBATCH --gres=gpu:1
#SBATCH --time=47:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
# Early warning to the batch shell only (B:), forwarded to every packed cell so
# each finishes its round and checkpoints; see run_oneopes_ablation_array.slurm.
#SBATCH --signal=B:USR1@1800
#SBATCH --output=logs/slurm/packed_%j.out
#
# Several small ablation cells on one GPU. A 148-walker chignolin cell leaves an
# A100 mostly idle, and more walkers per cell only slow its round rate, so the
# GPU is filled with independent cells instead: each is a full
# run_oneopes_ablation_array.slurm run (own output, checkpoints, Triton cache),
# started side by side.
#
#   CELLS  space-separated matrix cells, each INDEX[:SEED]. A seed other than the
#          array default writes to OUTPUT=<OUT_ROOT>/<target>/<method>_seed<SEED>
#          (an independent replicate), the default to the usual cell directory.
#
#   sbatch --export=ALL,OUT_ROOT=outputs/ablation_5x11_adaptive_sigma,CELLS="1 2 1:20260725 2:20260725" \
#       scripts/slurm/run_oneopes_packed.slurm
#
# Env passed through to every cell: OUT_ROOT (required), N_ROUNDS, RESUME, MODE.
# The gpu-burn companion is off; packing is what fills the GPU.

set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${ROOT}"
mkdir -p "${ROOT}/logs/slurm"
: "${CELLS:?set CELLS to space-separated matrix cells INDEX[:SEED]}"
: "${OUT_ROOT:?set OUT_ROOT to the ablation run root}"
DEFAULT_SEED=20260724

echo "packed job=${SLURM_JOB_ID:-local} host=$(hostname) $(date)  CELLS=${CELLS}"
nvidia-smi || true

pids=()
k=0
for spec in ${CELLS}; do
  index="${spec%%:*}"
  seed="${DEFAULT_SEED}"
  [[ "${spec}" == *:* ]] && seed="${spec#*:}"
  log="logs/slurm/packed_${SLURM_JOB_ID:-local}_${index}_${seed}"
  (
    export CELL_INDEX="${index}" SEED="${seed}" TRITON_CACHE_TAG="c${k}" GPU_BURN_COMPANION=0
    if [[ "${seed}" != "${DEFAULT_SEED}" ]]; then
      # Replicate: same cell, own directory.
      eval "$(pixi run --frozen -e default python scripts/ablation_matrix.py --index "${index}" --export-shell | /usr/bin/grep -E '^(export )?(TARGET|METHOD)=')"
      export OUTPUT="${OUT_ROOT}/${TARGET}/${METHOD}_seed${seed}"
    fi
    exec bash scripts/slurm/run_oneopes_ablation_array.slurm
  ) >"${log}.out" 2>"${log}.err" &
  pids+=("$!")
  echo "  cell ${index} seed ${seed} -> pid $! log ${log}.{out,err}"
  k=$((k + 1))
done

# Each child is the array script, whose own USR1 trap forwards to its python.
_forward_usr1() {
  echo "SIGUSR1 received at $(date); forwarding to ${pids[*]}" >&2
  kill -USR1 "${pids[@]}" 2>/dev/null || true
}
trap '_forward_usr1' USR1

rc=0
for pid in "${pids[@]}"; do
  while :; do
    set +e
    wait "${pid}"
    status=$?
    set -e
    kill -0 "${pid}" 2>/dev/null && continue  # woken by the USR1 trap
    break
  done
  echo "pid ${pid} exited rc=${status}"
  (( status != 0 )) && rc="${status}"
done
echo "Finished: $(date) rc=${rc}"
exit "${rc}"

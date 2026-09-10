#!/usr/bin/env bash
#SBATCH --job-name=pf0708_xfer
#SBATCH --account=torch_pr_283_chemistry
#SBATCH --partition=l40s_public,a100_chemistry
#SBATCH --qos=gpu48
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm/pf0708_xfer_%x_%j.out
#SBATCH --error=logs/slurm/pf0708_xfer_%x_%j.err
#
# One protein x one arm: OF3p IID or PF0708 ConforNet transfer.
set -euo pipefail

# Greene copies this file to /opt/slurm/data; do not source via BASH_SOURCE.
_MEMB_LIB=""
for _cand in "${SLURM_SUBMIT_DIR:-}" "${ROOT:-}" "${WT:-}"; do
  if [[ -f "${_cand}/scripts/slurm/lib/resolve_membrane_job_root.sh" ]]; then
    _MEMB_LIB="${_cand}/scripts/slurm/lib/resolve_membrane_job_root.sh"
    break
  fi
done
if [[ -z "${_MEMB_LIB}" ]]; then
  echo "ERROR: cannot find scripts/slurm/lib/resolve_membrane_job_root.sh (SLURM_SUBMIT_DIR=${SLURM_SUBMIT_DIR:-unset} ROOT=${ROOT:-unset})" >&2
  exit 2
fi
# shellcheck source=scripts/slurm/lib/resolve_membrane_job_root.sh
source "${_MEMB_LIB}"
unset _MEMB_LIB _cand

TEST_CASE="${TEST_CASE:?TEST_CASE is required}"
ARM="${ARM:?ARM is required}"
MODE="${MODE:-${ARM}}"
OUT="${OUT:?OUT is required}"
ASSETS="${ASSETS:-/scratch/mh7373/confornet_assets}"
CKPT="${CKPT:-${ROOT}/.cache/openfold/of3-p2-155k.pt}"
OF3P_PY="${OF3P_PY:-${ROOT}/.pixi/envs/of3p/bin/python}"
NUM_STEPS="${NUM_STEPS:-200}"
NUM_RECYCLES="${NUM_RECYCLES:-0}"
SAVE_STEP="${SAVE_STEP:-20}"

export TMPDIR="${TMPDIR:-/scratch/mh7373/tmp/pf0708-transfer/${TEST_CASE}/${ARM}/${SLURM_JOB_ID:-local}}"
export XDG_CACHE_HOME="${ROOT}/.cache/xdg"
export TRITON_CACHE_DIR="${ROOT}/.cache/triton"
export TORCH_HOME="${ROOT}/.cache/torch"
export PYTHONPATH="${WT}:${WT}/third_party/confornets${PYTHONPATH:+:$PYTHONPATH}"
export PATH="${ROOT}/.pixi/envs/of3p/bin:${PATH}"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
unset LD_PRELOAD

mkdir -p "${TMPDIR}" "${OUT}" "${WT}/logs/slurm" "${TRITON_CACHE_DIR}"
cd "${WT}"

if [[ ! -x "${OF3P_PY}" ]]; then
  echo "ERROR: of3p python missing: ${OF3P_PY}" >&2
  exit 2
fi
if [[ ! -f "${CKPT}" ]]; then
  echo "ERROR: OF3p checkpoint missing: ${CKPT}" >&2
  exit 2
fi

echo "============================================================"
echo "PF0708 transfer  TEST_CASE=${TEST_CASE} ARM=${ARM} MODE=${MODE} host=$(hostname) job=${SLURM_JOB_ID:-local}"
echo "  assets=${ASSETS}  out=${OUT}"
command -v nvidia-smi >/dev/null && nvidia-smi || true
echo "============================================================"

if [[ "${ARM}" == "iid" || "${MODE}" == "baseline" ]]; then
  "${OF3P_PY}" -u "${WT}/scripts/run_pf0708_transfer_one.py" \
    --arm baseline \
    --test-case "${TEST_CASE}" \
    --checkpoint "${CKPT}" \
    --assets-dir "${ASSETS}" \
    --output-dir "${OUT}/iid" \
    --num-seeds "${NUM_SEEDS:-20}" \
    --num-samples "${NUM_SAMPLES:-5}" \
    --num-steps "${NUM_STEPS}" \
    --num-recycles "${NUM_RECYCLES}"
else
  DIV_ROOT="${DIV_ROOT:?DIV_ROOT is required for transfer}"
  CONFORNET_GLOB="${CONFORNET_GLOB:-${DIV_ROOT}/seed_*/PF0708_step_${SAVE_STEP}_confornet_*.pt}"
  "${OF3P_PY}" -u "${WT}/scripts/run_pf0708_transfer_one.py" \
    --arm xfer \
    --test-case "${TEST_CASE}" \
    --checkpoint "${CKPT}" \
    --assets-dir "${ASSETS}" \
    --output-dir "${OUT}/${ARM}" \
    --confornet-glob "${CONFORNET_GLOB}" \
    --save-step "${SAVE_STEP}" \
    --num-samples "${NUM_SAMPLES:-25}" \
    --num-steps "${NUM_STEPS}" \
    --num-recycles "${NUM_RECYCLES}"
fi

echo "Finished ${TEST_CASE} ${ARM}: $(date)"

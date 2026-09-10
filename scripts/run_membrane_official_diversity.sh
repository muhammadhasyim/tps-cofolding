#!/usr/bin/env bash
# Official k=2 diversity / ColabFold batches / eval for one membrane test case.
# TEST_CASE is required. Does not load TM_0287v2_6QV1_B.pt.
set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Pin to this checkout. sbatch --export=ALL from another clone leaked
# ROOT=/scratch/mh7373/tps-cofolding-git-ops and failed MSA in 2 s.
ROOT="$(cd "${_SCRIPT_DIR}/.." && pwd)"
WT="${ROOT}"
SCRATCH="${SCRATCH:-/scratch/mh7373}"
ASSETS="${ASSETS:-${SCRATCH}/confornet_assets}"
TEST_CASE="${TEST_CASE:?TEST_CASE is required}"
OUT="${OUT:-${WT}/outputs/membrane_paper_colabfold/${TEST_CASE}}"
CKPT="${ROOT}/.cache/openfold/of3-p2-155k.pt"
OF3P_PY="${ROOT}/.pixi/envs/of3p/bin/python"
MODE="${MODE:-diversity}"
NUM_SAMPLES="${NUM_SAMPLES:-5}"
NUM_STEPS="${NUM_STEPS:-200}"
NUM_RECYCLES="${NUM_RECYCLES:-0}"
OBJECTIVE="${OBJECTIVE:-coord_mse}"
SEED="${SEED:-}"

case "${MODE}" in
  batches|diversity|eval) ;;
  *)
    echo "ERROR: MODE must be batches|diversity|eval (got ${MODE})" >&2
    exit 2
    ;;
esac

export TMPDIR="${TMPDIR:-${SCRATCH}/tmp/membrane-official/${TEST_CASE}/${SLURM_JOB_ID:-local}}"
export XDG_CACHE_HOME="${ROOT}/.cache/xdg"
export TRITON_CACHE_DIR="${ROOT}/.cache/triton"
export TORCH_HOME="${ROOT}/.cache/torch"
export PYTHONPATH="${WT}:${WT}/third_party/confornets${PYTHONPATH:+:$PYTHONPATH}"
export PATH="${ROOT}/.pixi/envs/of3p/bin:${PATH}"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
unset LD_PRELOAD

mkdir -p "${TMPDIR}" "${OUT}" "${WT}/logs/slurm" "${TRITON_CACHE_DIR}"
cd "${WT}/third_party/confornets"

if [[ ! -x "${OF3P_PY}" ]]; then
  echo "ERROR: of3p python missing: ${OF3P_PY}" >&2
  exit 2
fi
# ColabFold fetch + featurize only need of3p python. Weights are for GPU diversity.
if [[ "${MODE}" == "diversity" && ! -f "${CKPT}" ]]; then
  echo "ERROR: OF3p checkpoint missing: ${CKPT}" >&2
  exit 2
fi

if [[ "${MODE}" == "diversity" ]]; then
  if command -v nvidia-smi >/dev/null && [[ "${FORCE_SHARED_GPU:-0}" != "1" ]]; then
    FREE_MB="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | awk 'BEGIN{m=0} {if($1+0>m)m=$1+0} END{print m}')"
    if [[ -n "${FREE_MB}" && "${FREE_MB}" -lt 70000 ]]; then
      echo "ERROR: official batched k=2 needs H100/H200 (>=80 GiB). Max free ${FREE_MB} MiB." >&2
      exit 2
    fi
  fi
fi

echo "============================================================"
echo "membrane ${TEST_CASE}  MODE=${MODE}  host=$(hostname)  job=${SLURM_JOB_ID:-local}"
echo "  assets=${ASSETS}  out=${OUT}  recycles=${NUM_RECYCLES}  objective=${OBJECTIVE}"
command -v nvidia-smi >/dev/null && nvidia-smi || true
echo "============================================================"

case "${MODE}" in
  batches)
    "${OF3P_PY}" -u "${WT}/scripts/fetch_membrane_colabfold_msa.py" \
      --root "${WT}" \
      --test-case "${TEST_CASE}"
    "${OF3P_PY}" -u "${WT}/scripts/prep_membrane_official_batches.py" \
      --root "${WT}" \
      --assets-dir "${ASSETS}" \
      --test-case "${TEST_CASE}" \
      --skip-existing
    ;;
  diversity)
    if [[ ! -f "${ASSETS}/membrane/batch/${TEST_CASE}.pt" ]]; then
      echo "ERROR: missing ${ASSETS}/membrane/batch/${TEST_CASE}.pt; run MODE=batches first" >&2
      exit 2
    fi
    if [[ -z "${SEED}" ]]; then
      echo "ERROR: SEED is required for array diversity" >&2
      exit 2
    fi
    "${OF3P_PY}" -u "${WT}/scripts/run_membrane_diversity_one_seed.py" \
      --assets-dir "${ASSETS}" \
      --checkpoint "${CKPT}" \
      --test-case "${TEST_CASE}" \
      --k-confornets 2 \
      --objective "${OBJECTIVE}" \
      --max-steps 21 \
      --save-steps 5 10 15 20 \
      --num-steps "${NUM_STEPS}" \
      --num-recycles "${NUM_RECYCLES}" \
      --num-samples "${NUM_SAMPLES}" \
      --seed "${SEED}" \
      --output-dir "${OUT}/diversity"
    ;;
  eval)
    USALIGN="${WT}/third_party/confornets/packages/USalign"
    if [[ ! -x "${USALIGN}" ]]; then
      echo "ERROR: USalign binary missing at ${USALIGN}" >&2
      exit 2
    fi
    DEFAULT_PY="${DEFAULT_PY:-${ROOT}/.pixi/envs/default/bin/python}"
    if [[ -d "${OUT}/diversity/membrane" ]]; then
      "${OF3P_PY}" -u -m scripts.evaluate \
        --samples-dir "${OUT}/diversity/membrane" \
        --benchmark membrane \
        --mode diversity \
        --assets-dir "${ASSETS}" \
        --test-cases "${TEST_CASE}" \
        --output "${OUT}/eval/diversity.pkl"
      "${DEFAULT_PY}" -u "${WT}/scripts/plot_tm0287v2_official_fes.py" \
        --eval-pkl "${OUT}/eval/diversity.pkl" \
        --target-id "${TEST_CASE}" \
        --label "diversity_${TEST_CASE}" \
        --output-dir "${OUT}/eval/diversity_fes"
      "${DEFAULT_PY}" -u "${WT}/scripts/score_diversity_by_step.py" \
        --eval-pkl "${OUT}/eval/diversity.pkl" \
        --test-case "${TEST_CASE}" \
        --output "${OUT}/eval/diversity_by_step.json"
    fi
    ;;
  *)
    echo "ERROR: MODE must be batches|diversity|eval (got ${MODE})" >&2
    exit 2
    ;;
esac

echo "Finished ${TEST_CASE} MODE=${MODE}: $(date)"

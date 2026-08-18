#!/usr/bin/env bash
# Official TM_0287v2 two-state protocol: batches, k=2 diversity, OF3p baseline, eval.
# Does not load TM_0287v2_6QV1_B.pt.
set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-$(cd "${_SCRIPT_DIR}/.." && pwd)}"
WT="${WT:-${ROOT}}"
SCRATCH="${SCRATCH:-/scratch/mh7373}"
ASSETS="${ASSETS:-${SCRATCH}/confornet_assets}"
OUT="${OUT:-${WT}/outputs/tm0287v2_official}"
CKPT="${CKPT:-${ROOT}/.cache/openfold/of3-p2-155k.pt}"
OF3P_PY="${OF3P_PY:-${ROOT}/.pixi/envs/of3p/bin/python}"
MODE="${MODE:-diversity}"
NUM_RUNS="${NUM_RUNS:-1}"
NUM_SEEDS="${NUM_SEEDS:-20}"
NUM_SAMPLES="${NUM_SAMPLES:-5}"
NUM_STEPS="${NUM_STEPS:-200}"
NUM_RECYCLES="${NUM_RECYCLES:-0}"
OBJECTIVE="${OBJECTIVE:-coord_mse}"
SEED="${SEED:-}"

export TMPDIR="${TMPDIR:-${SCRATCH}/tmp/tm0287v2-official/${SLURM_JOB_ID:-local}}"
export XDG_CACHE_HOME="${ROOT}/.cache/xdg"
export TRITON_CACHE_DIR="${ROOT}/.cache/triton"
export TORCH_HOME="${ROOT}/.cache/torch"
export PYTHONPATH="${WT}/third_party/confornets${PYTHONPATH:+:$PYTHONPATH}"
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
if [[ ! -f "${CKPT}" ]]; then
  echo "ERROR: OF3p checkpoint missing: ${CKPT}" >&2
  exit 2
fi

# Official batched k=2 Pairformer on TM_0287v2 needs >44 GiB (OOM on exclusive L40S).
# MEM_SAVE=1 uses sequential k=1 + checkpointing and can run on ~24 GiB.
# FORCE_SHARED_GPU=1 skips the check.
if [[ "${MODE}" == "diversity" && "${MEM_SAVE:-0}" != "1" ]]; then
  if command -v nvidia-smi >/dev/null && [[ "${FORCE_SHARED_GPU:-0}" != "1" ]]; then
    FREE_MB="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | awk 'BEGIN{m=0} {if($1+0>m)m=$1+0} END{print m}')"
    if [[ -n "${FREE_MB}" && "${FREE_MB}" -lt 70000 ]]; then
      echo "ERROR: official batched k=2 needs H100/H200 (>=80 GiB). Max free ${FREE_MB} MiB." >&2
      echo "Use MEM_SAVE=1 for a sequential L40S smoke, or submit to h200_public,h100." >&2
      exit 2
    fi
  fi
fi

echo "============================================================"
echo "TM_0287v2 official  MODE=${MODE}  host=$(hostname)  job=${SLURM_JOB_ID:-local}"
echo "  assets=${ASSETS}  out=${OUT}  runs=${NUM_RUNS}  recycles=${NUM_RECYCLES}"
command -v nvidia-smi >/dev/null && nvidia-smi || true
echo "============================================================"

case "${MODE}" in
  batches)
    BATCH_MSA=()
    if [[ "${ALLOW_AF2_MSA:-0}" == "1" ]]; then
      BATCH_MSA+=(--allow-af2-msa)
    else
      BATCH_MSA+=(--msa-source colabfold)
    fi
    "${OF3P_PY}" -u "${WT}/scripts/prep_tm0287v2_official_batches.py" \
      --root "${WT}" \
      --assets-dir "${ASSETS}" \
      "${BATCH_MSA[@]}"
    ;;
  diversity)
    if [[ ! -f "${ASSETS}/membrane/batch/TM_0287v2.pt" ]]; then
      echo "ERROR: missing ${ASSETS}/membrane/batch/TM_0287v2.pt; run MODE=batches first" >&2
      exit 2
    fi
    if [[ -n "${SEED}" ]]; then
      extra=()
      if [[ "${MEM_SAVE:-0}" == "1" ]]; then
        extra+=(--mem-save)
      fi
      "${OF3P_PY}" -u "${WT}/scripts/run_tm0287v2_diversity_one_seed.py" \
        --assets-dir "${ASSETS}" \
        --checkpoint "${CKPT}" \
        --k-confornets 2 \
        --objective "${OBJECTIVE}" \
        --max-steps 21 \
        --save-steps 5 10 15 20 \
        --num-steps "${NUM_STEPS}" \
        --num-recycles "${NUM_RECYCLES}" \
        --num-samples "${NUM_SAMPLES}" \
        --seed "${SEED}" \
        --output-dir "${OUT}/diversity" \
        "${extra[@]}"
    else
      "${OF3P_PY}" -u -m scripts.run_diversity \
        --benchmark membrane \
        --test-case TM_0287v2 \
        --assets-dir "${ASSETS}" \
        --checkpoint "${CKPT}" \
        --k-confornets 2 \
        --objective "${OBJECTIVE}" \
        --max-steps 21 \
        --save-steps 5 10 15 20 \
        --num-steps "${NUM_STEPS}" \
        --num-recycles "${NUM_RECYCLES}" \
        --num-samples "${NUM_SAMPLES}" \
        --num-runs "${NUM_RUNS}" \
        --output-dir "${OUT}/diversity"
    fi
    ;;
  baseline)
    if [[ ! -f "${ASSETS}/membrane/batch/TM_0287v2.pt" ]]; then
      echo "ERROR: missing ${ASSETS}/membrane/batch/TM_0287v2.pt; run MODE=batches first" >&2
      exit 2
    fi
    "${OF3P_PY}" -u -m scripts.run_baseline \
      --benchmark membrane \
      --test-case TM_0287v2 \
      --assets-dir "${ASSETS}" \
      --checkpoint "${CKPT}" \
      --num-seeds "${NUM_SEEDS}" \
      --num-samples "${NUM_SAMPLES}" \
      --num-steps "${NUM_STEPS}" \
      --num-recycles "${NUM_RECYCLES}" \
      --output-dir "${OUT}/baseline"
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
        --test-cases TM_0287v2 \
        --output "${OUT}/eval/diversity.pkl"
      "${DEFAULT_PY}" -u "${WT}/scripts/plot_tm0287v2_official_fes.py" \
        --eval-pkl "${OUT}/eval/diversity.pkl" \
        --label diversity \
        --control-json "${WT}/data/benchmarks/confornets/membrane/tm0287v2_transfer_control.json" \
        --output-dir "${OUT}/eval/diversity_fes"
    fi
    if [[ -d "${OUT}/baseline/membrane" ]]; then
      "${OF3P_PY}" -u -m scripts.evaluate \
        --samples-dir "${OUT}/baseline/membrane" \
        --benchmark membrane \
        --mode of3p \
        --assets-dir "${ASSETS}" \
        --test-cases TM_0287v2 \
        --output "${OUT}/eval/baseline.pkl"
      "${DEFAULT_PY}" -u "${WT}/scripts/plot_tm0287v2_official_fes.py" \
        --eval-pkl "${OUT}/eval/baseline.pkl" \
        --label baseline \
        --control-json "${WT}/data/benchmarks/confornets/membrane/tm0287v2_transfer_control.json" \
        --output-dir "${OUT}/eval/baseline_fes"
    fi
    if [[ -f "${OUT}/eval/diversity.pkl" ]]; then
      "${OF3P_PY}" -u -m scripts.summarize \
        --input "${OUT}/eval/diversity.pkl" \
        --output "${OUT}/eval/diversity_summary" || true
    fi
    ;;
  *)
    echo "ERROR: MODE must be batches|diversity|baseline|eval (got ${MODE})" >&2
    exit 2
    ;;
esac

echo "Finished MODE=${MODE}: $(date)"

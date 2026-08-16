#!/usr/bin/env bash
#SBATCH --job-name=ladder_of3p_fes
#SBATCH --account=torch_pr_283_chemistry
#SBATCH --partition=l40s_public,h200_public
#SBATCH --qos=gpu48
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:l40s:1
#SBATCH --time=47:00:00
#SBATCH --output=logs/slurm/ladder_of3p_fes_%x_%j.out
#SBATCH --error=logs/slurm/ladder_of3p_fes_%x_%j.err
#
# OneOPES score-tempering FES for one transfer-ladder rung (OF3p+ConforNet).
# Does not go through the 17-target matrix registry.
set -euo pipefail

ROOT="${ROOT:-/scratch/mh7373/tps-cofolding}"
WT="${WT:-/scratch/mh7373/worktrees/tps-cofolding-ladder-of3p-fes}"
SCRATCH="${SCRATCH:-/scratch/mh7373}"

export TMPDIR="${SCRATCH}/tmp/ladder-fes/${SLURM_JOB_ID:-local}"
export XDG_CACHE_HOME="${ROOT}/.cache/xdg"
export TRITON_CACHE_DIR="${ROOT}/.cache/triton"
export TORCH_HOME="${ROOT}/.cache/torch"
export PYTHONPATH="${WT}/src${PYTHONPATH:+:$PYTHONPATH}"
export PATH="${ROOT}/.pixi/envs/of3p/bin:${PATH}"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
unset LD_PRELOAD

mkdir -p "${TMPDIR}" "${WT}/logs/slurm" "${TRITON_CACHE_DIR}"
cd "${WT}"

if [[ -z "${RUNG:-}" ]]; then
  echo "ERROR: set RUNG=..." >&2
  exit 2
fi

YAML="${YAML:-data/campaigns/studies/oneopes_confornets_${RUNG}_score_tempering.yaml}"
QUERY="${OF3P_QUERY_JSON:-data/of3p_queries/confornets/${RUNG}.json}"
OUTPUT="${OUTPUT:-${WT}/outputs/confornet_transfer_ladder/of3p_confornet_tm0287v2_fes/${RUNG}}"
N_ROUNDS="${N_ROUNDS:-500000}"
RESUME="${RESUME:-auto}"

if [[ ! -f "${YAML}" ]]; then
  echo "ERROR: missing campaign YAML ${YAML}" >&2
  exit 2
fi
if [[ ! -f "${QUERY}" ]]; then
  echo "ERROR: missing OF3p query ${QUERY}" >&2
  exit 2
fi
if ! grep -q '"use_msas": true' "${QUERY}"; then
  echo "ERROR: ${QUERY} still has use_msas=false; run the AF2 MSA search first" >&2
  exit 2
fi

echo "============================================================"
echo "ladder OF3p FES  RUNG=${RUNG}  host=$(hostname)  job=${SLURM_JOB_ID:-local}"
echo "  YAML=${YAML}  QUERY=${QUERY}  OUTPUT=${OUTPUT}  N_ROUNDS=${N_ROUNDS}"
nvidia-smi || true
echo "============================================================"

mkdir -p "${OUTPUT}"
"${ROOT}/.pixi/envs/of3p/bin/python" -u -m tps_cofolding.evaluation.tps.studies.oneopes \
  --yaml "${YAML}" \
  --output "${OUTPUT}" \
  --n-rounds "${N_ROUNDS}" \
  --device cuda:0 \
  --integrator euler \
  --seed 20260816 \
  --n-walkers 1 \
  --collect-replica0-interval 50 \
  --checkpoint-interval 2000 \
  --checkpoint-keep-last 4 \
  --resume "${RESUME}" \
  --reshuffle-prob 0.35 \
  --model-id of3p_confornet_tm0287v2 \
  --query-json "${QUERY}"

echo "Finished RUNG=${RUNG}: $(date)"

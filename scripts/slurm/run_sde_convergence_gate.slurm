#!/usr/bin/env bash
#SBATCH --job-name=sde_conv_gate
#SBATCH --account=torch_pr_283_chemistry
#SBATCH --partition=l40s_public
#SBATCH --qos=gpu48
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
# Generic --gres=gpu:1; a typed L40S GRES request trips QOSMaxGRESPerUser
# on this cluster and the job never starts.
#SBATCH --gres=gpu:1
#SBATCH --time=47:00:00
#SBATCH --array=0-2
#SBATCH --mail-type=FAIL,END
#SBATCH --mail-user=mh7373@nyu.edu
#SBATCH --output=logs/slurm/sde_conv_%A_%a.out
#SBATCH --error=logs/slurm/sde_conv_%A_%a.err
#
# P3 GATE: is SDE discretization error negligible at the step counts the
# ablation matrix will run?
#
# The two backends are NOT comparable by step count -- Boltz covers 3.44
# log-sigma units at 64 stochastic-Heun steps, OF3p covers 12.9 at 200
# reverse-SDE Euler steps -- so each is laddered separately and each must show
# its own FES has stopped moving between its two largest step counts.
#
# Every cell runs the *unbiased* arm. Two reasons, both necessary:
#   1. A biased arm keeps almost no weight after reweighting. The real MEK1
#      composite run retains ESS 1444 of 170200 samples, leaving ~14 of 100
#      bins above a 10-effective-sample floor, so the comparison would have no
#      power to detect a moving curve. On the unbiased arm every sample carries
#      unit weight and ESS = N.
#   2. A biased arm carries an OPES bank that itself differs between step
#      counts, which would confound discretization error with OPES convergence.
# The unbiased arm has score_scale 1.0, so gamma = 1, the drift shift vanishes
# identically and the integrator is the only thing under test.
#
# Array layout (see TABLE below):
#   0-2  chignolin  iid  Boltz  stochastic_heun    32 /  64 / 128 steps
#   6    chignolin  iid  Boltz  stochastic_heun   256 steps (64 vs 128 failed)
#   3-5  PF0708     iid  OF3p   reverse_sde_euler 100 / 200 / 400 steps
#
# The OF3p half is deliberately NOT in the default --array range: its round
# cost is what p2-of3p-bench measures, and submitting 400-step cells before
# that number exists risks burning the queue on cells that cannot finish. Once
# the bench reports, submit them explicitly:
#   sbatch --array=3-5 scripts/slurm/run_sde_convergence_gate.slurm
#
# Submit the Boltz half from the repo root:
#   sbatch scripts/slurm/run_sde_convergence_gate.slurm
#
# Then read the verdict (no GPU needed):
#   pixi run python scripts/check_sde_convergence.py report \
#     --report-dir outputs/gates/sde_convergence/chignolin --seed 20260911 \
#     --report-json outputs/gates/sde_convergence/chignolin/verdict.json
#
# Exit 1 from `report` means the FES is still moving and the step count must
# rise. Everything here goes through Slurm, so the local node's GPUs are
# never touched.

set -euo pipefail

ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${ROOT}"
mkdir -p "${ROOT}/logs/slurm"

# shellcheck source=scripts/slurm/lib/bootstrap_repo.sh
source "${ROOT}/scripts/slurm/lib/bootstrap_repo.sh"

# label|cell_yaml|n_sde_steps|pixi_env|n_rounds|report_subdir
TABLE=(
  "chignolin_s32|data/campaigns/studies/ablation_5x11/oneopes_chignolin_iid.yaml|32|default|150|chignolin"
  "chignolin_s64|data/campaigns/studies/ablation_5x11/oneopes_chignolin_iid.yaml|64|default|150|chignolin"
  "chignolin_s128|data/campaigns/studies/ablation_5x11/oneopes_chignolin_iid.yaml|128|default|150|chignolin"
  "pf0708_s100|data/campaigns/studies/ablation_5x11/oneopes_confornets_PF0708_iid.yaml|100|of3p|60|pf0708"
  "pf0708_s200|data/campaigns/studies/ablation_5x11/oneopes_confornets_PF0708_iid.yaml|200|of3p|60|pf0708"
  "pf0708_s400|data/campaigns/studies/ablation_5x11/oneopes_confornets_PF0708_iid.yaml|400|of3p|60|pf0708"
  "chignolin_s256|data/campaigns/studies/ablation_5x11/oneopes_chignolin_iid.yaml|256|default|150|chignolin"
)

CELL_INDEX="${CELL_INDEX:-${SLURM_ARRAY_TASK_ID:?set SLURM_ARRAY_TASK_ID or CELL_INDEX}}"
if (( CELL_INDEX < 0 || CELL_INDEX >= ${#TABLE[@]} )); then
  echo "ERROR: CELL_INDEX=${CELL_INDEX} outside 0-$(( ${#TABLE[@]} - 1 ))" >&2
  exit 1
fi
IFS='|' read -r LABEL CELL_YAML N_STEPS PIXI_ENV N_ROUNDS REPORT_SUBDIR <<< "${TABLE[${CELL_INDEX}]}"

N_STEPS="${N_STEPS_OVERRIDE:-${N_STEPS}}"
LABEL="${LABEL_OVERRIDE:-${LABEL}}"
N_ROUNDS="${N_ROUNDS_OVERRIDE:-${N_ROUNDS}}"
REPORT_DIR="${REPORT_ROOT:-outputs/gates/sde_convergence}/${REPORT_SUBDIR}"
# One seed for the whole ladder. Different draws per step count would confound
# discretization error with ordinary sampling noise, which is the single
# easiest way to make this gate meaningless.
SEED="${SEED:-20260911}"
export TPS_COFOLDING_PIXI_ENV="${PIXI_ENV}"
PIXI="pixi run --frozen -e ${PIXI_ENV}"

echo "============================================================"
echo "sde_convergence_gate  cell=${LABEL}  index=${CELL_INDEX}"
echo "  host=$(hostname)  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "  YAML=${CELL_YAML}"
echo "  n_sde_steps=${N_STEPS}  n_rounds=${N_ROUNDS}  seed=${SEED}"
echo "  REPORT_DIR=${REPORT_DIR}  PIXI_ENV=${PIXI_ENV}"
echo "  job=${SLURM_JOB_ID:-local}  array=${SLURM_ARRAY_TASK_ID:-}"
nvidia-smi || true
echo "============================================================"

if [[ ! -f "${CELL_YAML}" ]]; then
  echo "ERROR: missing campaign YAML: ${CELL_YAML}" >&2
  exit 1
fi

mkdir -p "${REPORT_DIR}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_MAX_THREADS="${NUMEXPR_MAX_THREADS:-1}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# Bounds VRAM per denoiser call independently of the 148 walkers in the YAML,
# so a wide arm still fits one L40S.
export TPS_CROSS_REPLICA_SHOOT_BATCH="${SHOOT_BATCH:-148}"
export TPS_ASYNC_CHECKPOINT="${TPS_ASYNC_CHECKPOINT:-1}"

# resume=auto, not never: a cell killed at the wall would otherwise lose the
# whole rollout and never reach the extraction step. Rounds of the unbiased arm
# are independent draws, so continuing one is the same distribution as
# restarting it.
set -x
${PIXI} python scripts/check_sde_convergence.py run \
  --yaml "${CELL_YAML}" \
  --n-sde-steps "${N_STEPS}" \
  --report-dir "${REPORT_DIR}" \
  --n-rounds "${N_ROUNDS}" \
  --seed "${SEED}" \
  --resume auto \
  --device cuda:0
set +x

echo "Finished ${LABEL}: $(date)"
echo "REPORT_DIR=${REPORT_DIR}"

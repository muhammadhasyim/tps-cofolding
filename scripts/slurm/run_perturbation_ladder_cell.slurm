#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
# Deprecated wrapper: perturbation matrix cells now run live OneOPES.
# Prefer submit_perturbation_ladder_matrix.sh → run_oneopes_score_tempering.slurm.
#
# Env (new): TARGET, MODEL, OUTPUT, N_ROUNDS
# Env (legacy aliases): SYSTEM→TARGET, PERTURBATION→MODEL, OUT_DIR→OUTPUT

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"

TARGET="${TARGET:-${SYSTEM:-}}"
MODEL="${MODEL:-${PERTURBATION:-boltz2}}"
OUTPUT="${OUTPUT:-${OUT_DIR:-}}"
: "${TARGET:?set TARGET (or legacy SYSTEM)}"
: "${OUTPUT:?set OUTPUT (or legacy OUT_DIR)}"
export TARGET MODEL OUTPUT
export N_ROUNDS="${N_ROUNDS:-500000}"
export MODE="${MODE:-prod}"
export RESUME="${RESUME:-auto}"

exec bash "${ROOT}/scripts/slurm/run_oneopes_score_tempering.slurm"

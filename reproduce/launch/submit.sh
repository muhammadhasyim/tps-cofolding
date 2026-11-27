#!/usr/bin/env bash
# Submit cells of the paper to Slurm, one GPU job per cell; the job runs reproduce/launch/run_cell.sh.
#
#   reproduce/launch/submit.sh <case> <target> <method>     one cell
#   reproduce/launch/submit.sh --case <case>                every cell of a case
#
# Run from the repository root. What is particular to a site (account, partition, quality of service, modules or
# environment activation) comes from a site file, reproduce/launch/site.env by default (SITE_ENV=<file> names
# another); copy site.env.example and fill it in. It may set:
#   SBATCH_ARGS     extra sbatch options, for instance "--account=<account> --partition=<partition>"
#   TIME            time limit of one job (default 2-00:00:00); a job that hits it checkpoints 30 minutes before
#                   and is requeued, and the run resumes
#   CPUS, MEM       CPUs and memory of one job (default 8 and 128G)
#   LOG_DIR         folder of the job logs (default logs)
#   SETUP           a command run in the job before the cell (module loads, activating the environment)
# and any variable run_cell.sh reads (ROUNDS, OUTPUT_ROOT, BOLTZ_CACHE, TPS_AMARO_CKPT, PYTHON).
# DRY_RUN=1 prints the sbatch commands and submits nothing.
#SBATCH --job-name=tps_cell
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@1800
set -euo pipefail

if [[ -n "${SLURM_JOB_ID:-}" && "${TPS_CELL_JOB:-0}" == "1" ]]; then
  # inside the job
  cd "${SLURM_SUBMIT_DIR}"
  if [[ -n "${SETUP:-}" ]]; then eval "${SETUP}"; fi
  exec reproduce/launch/run_cell.sh "$@"
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SITE_ENV="${SITE_ENV:-${HERE}/site.env}"
if [[ -f "${SITE_ENV}" ]]; then
  # shellcheck disable=SC1090
  set -a
  source "${SITE_ENV}"
  set +a
else
  echo "note: no site file ${SITE_ENV}; submitting with the scheduler's defaults (see site.env.example)" >&2
fi
PYTHON="${PYTHON:-python}"
LOG_DIR="${LOG_DIR:-logs}"

if [[ "${1:-}" == "--case" && $# -eq 2 ]]; then
  mapfile -t CELLS < <("${PYTHON}" -B "${HERE}/cell.py" --list --case "$2")
  [[ ${#CELLS[@]} -gt 0 ]] || { echo "no cells in case $2" >&2; exit 2; }
elif [[ $# -eq 3 ]]; then
  CELLS=("$1 $2 $3")
else
  echo "usage: $0 <case> <target> <method> | --case <case>" >&2
  exit 2
fi

mkdir -p "${LOG_DIR}"
for cell in "${CELLS[@]}"; do
  read -r case target method <<<"${cell}"
  "${PYTHON}" -B "${HERE}/cell.py" "${case}" "${target}" "${method}" >/dev/null  # fail early on an unknown cell
  # shellcheck disable=SC2206
  cmd=(sbatch --parsable --job-name "${case}.${target}.${method}" --time "${TIME:-2-00:00:00}"
       --cpus-per-task "${CPUS:-8}" --mem "${MEM:-128G}" --output "${LOG_DIR}/%x_%j.out"
       --export "ALL,TPS_CELL_JOB=1" ${SBATCH_ARGS:-} "${HERE}/submit.sh" "${case}" "${target}" "${method}")
  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    printf '%q ' "${cmd[@]}"; echo
  else
    echo "${case}/${target}/${method}: job $("${cmd[@]}")"
  fi
done

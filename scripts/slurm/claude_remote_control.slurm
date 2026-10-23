#!/usr/bin/env bash
# Always-on `claude remote-control` for this repo, hosted in tmux inside a 1-CPU job.
#
# Submit once (it re-queues its own successor):
#   export PATH=/scratch/mh7373/.pixi/bin:$PATH
#   sbatch scripts/slurm/claude_remote_control.slurm
#
# Attach to the live tmux session from anywhere on the cluster:
#   bash scripts/slurm/claude_remote_control.slurm --attach
#
# Stop the whole chain:
#   scancel -n claude_rc
#SBATCH --job-name=claude_rc
#SBATCH --account=torch_pr_283_chemistry
#SBATCH --partition=cs
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=7-00:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/mh7373/tps-cofolding/logs/claude_rc/slurm-%j.out
#SBATCH --error=/scratch/mh7373/tps-cofolding/logs/claude_rc/slurm-%j.err
set -uo pipefail

ROOT=/scratch/mh7373/tps-cofolding
TMUX=/scratch/mh7373/.pixi/envs/tmux/bin/tmux
SESSION=rc
NAME=tps-cofolding
STATE_DIR="${ROOT}/logs/claude_rc"
SUCCESSOR_DELAY="${SUCCESSOR_DELAY:-now+4days}"
mkdir -p "${STATE_DIR}"

if [[ "${1:-}" == "--attach" ]]; then
  job="$(squeue -u "$USER" -n claude_rc -t R -h -o %i | head -1)"
  [[ -n "${job}" ]] || { echo "no running claude_rc job" >&2; exit 1; }
  exec srun --jobid="${job}" --overlap --pty "${TMUX}" attach -t "${SESSION}"
fi

export PATH="${HOME}/.local/bin:/scratch/mh7373/.pixi/bin:${PATH}"
cd "${ROOT}"

# Queue the successor ahead of our end; at most one pending claude_rc job at a time
# (a requeue of this job would otherwise submit another chain).
if [[ -z "$(squeue -u "$USER" -n claude_rc -t PD -h -o %i)" ]]; then
  sbatch --begin="${SUCCESSOR_DELAY}" "${ROOT}/scripts/slurm/claude_remote_control.slurm" \
    | tee -a "${STATE_DIR}/chain.log"
fi

echo "${SLURM_JOB_ID} $(hostname -s) $(date -u +%FT%TZ)" > "${STATE_DIR}/current_job.txt"

# Supervisor loop inside tmux: restarts remote-control if it exits or crashes.
"${TMUX}" kill-session -t "${SESSION}" 2>/dev/null || true
"${TMUX}" new-session -d -s "${SESSION}" -c "${ROOT}" \
  "while true; do claude remote-control --name ${NAME}; echo \"[\$(date -u +%T)] remote-control exited; restarting in 20s\"; sleep 20; done"

while "${TMUX}" has-session -t "${SESSION}" 2>/dev/null; do
  sleep 60
done

#!/usr/bin/env bash
# Local matrix validation: static preflight + short GPU smokes for every model×target cell.
#
# Phase 1 (always): preflight + doctor_multimodel
# Phase 2: submit N_ROUNDS smokes via SLURM (default) or run on local GPU if RUN_LOCAL=1
#
# Usage (from repo root):
#   bash scripts/smoke_perturbation_matrix_local.sh
#   DRY_RUN=1 bash scripts/smoke_perturbation_matrix_local.sh
#   TARGETS="kinase chignolin" MODELS="boltz2 decaf" N_ROUNDS=20 bash scripts/smoke_perturbation_matrix_local.sh
#   RUN_LOCAL=1 CUDA_VISIBLE_DEVICES=1 N_ROUNDS=10 bash scripts/smoke_perturbation_matrix_local.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
mkdir -p "${ROOT}/logs/smoke_matrix" "${ROOT}/outputs/smoke_matrix"

# shellcheck disable=SC2206
MODELS=(${MODELS:-boltz2 shallow_msa_8 afsample3_p0.2 confornet_phi decaf protenix of3p})
TARGETS=(${TARGETS:-kinase cryptic chignolin mek1 1a9u 1br5 1dzm 1qy1 1std 1sv3 2nq6 3nwb 4dgm 4huo O74933 P0AEX9 P79345})
N_ROUNDS="${N_ROUNDS:-20}"
DRY_RUN="${DRY_RUN:-0}"
RUN_LOCAL="${RUN_LOCAL:-0}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/smoke_matrix}"
SLURM_QOS="${SLURM_QOS:-gpu48}"
SLURM_PARTITION="${SLURM_PARTITION:-l40s_public,h200_public,a100_chemistry}"
TIME_LIMIT="${TIME_LIMIT:-2:00:00}"
JOB_CAP="${JOB_CAP:-130}"
SKIP_PREFLIGHT="${SKIP_PREFLIGHT:-0}"

if [[ "${SKIP_PREFLIGHT}" != "1" ]]; then
echo "=== Phase 1: static preflight ==="
pixi run python scripts/preflight_perturbation_matrix.py --require-prep \
  --models "${MODELS[@]}" --targets "${TARGETS[@]}"
pixi run python scripts/doctor_multimodel.py --strict
fi

echo ""
echo "=== Phase 2: GPU smokes (models=${#MODELS[@]} targets=${#TARGETS[@]} n_rounds=${N_ROUNDS}) ==="
echo "  run_local=${RUN_LOCAL}  out_root=${OUT_ROOT}"

_cell_done() {
  local cell="$1"
  local target_rounds="$2"
  if [[ -f "${cell}/cell_meta.json" ]] && grep -q '"status": "done"' "${cell}/cell_meta.json" 2>/dev/null; then
    return 0
  fi
  if [[ -f "${cell}/oneopes_summary.json" ]]; then
    local completed
    completed="$(python3 -c "import json; print(json.load(open('${cell}/oneopes_summary.json')).get('completed_round', 0))" 2>/dev/null || echo 0)"
    if (( completed >= target_rounds )); then
      return 0
    fi
  fi
  local latest="${cell}/checkpoints/LATEST"
  if [[ -f "${latest}" ]]; then
    local step
    step="$(tr -d '[:space:]' < "${latest}" || true)"
    if [[ "${step}" =~ step_0*([0-9]+) ]]; then
      local n="${BASH_REMATCH[1]}"
      n=$((10#${n}))
      if (( n >= target_rounds )); then
        return 0
      fi
    fi
  fi
  return 1
}

_submit_smoke() {
  local model="$1"
  local target="$2"
  local out="${OUT_ROOT}/${model}/${target}"
  if _cell_done "${out}" "${N_ROUNDS}"; then
    echo "  skip (done): ${model}/${target}"
    return 0
  fi
  if [[ "${RUN_LOCAL}" == "1" ]]; then
    if [[ -d "${out}" ]]; then
      echo "  clearing partial output for resume=never: ${out}"
      rm -rf "${out}"
    fi
    echo "  local smoke: ${model}/${target} -> ${out}"
    mkdir -p "${out}"
    eval "$(pixi run --frozen -e default python scripts/slurm/resolve_matrix_cell.py --target "${target}" --model "${model}")"
    PIXI_ENV="${PIXI_ENV:-default}"
    PIXI="pixi run --frozen -e ${PIXI_ENV}"
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
    ${PIXI} python -m tps_cofolding.evaluation.tps.studies.oneopes \
      --yaml "${YAML}" \
      --output "${out}" \
      --n-rounds "${N_ROUNDS}" \
      --device "${SMOKE_DEVICE:-cuda:0}" \
      --integrator euler \
      --seed 20260726 \
      --n-walkers 1 \
      --collect-replica0-interval 50 \
      --checkpoint-interval 1000000 \
      --resume never \
      --reshuffle-prob 0.35 \
      --model-id "${model}" \
      ${OF3P_QUERY_JSON:+--query-json "${OF3P_QUERY_JSON}"} \
      ${PROTENIX_JSON:+--protenix-json "${PROTENIX_JSON}"}
    python3 -c "import json, pathlib; p=pathlib.Path('${out}'); p.mkdir(parents=True, exist_ok=True); json.dump({'model':'${model}','target':'${target}','n_rounds':${N_ROUNDS},'status':'done'}, open(p/'cell_meta.json','w'), indent=2); open(p/'cell_meta.json','a').write('\n')"
    echo "  done: ${model}/${target} ($(date -Is))"
    return 0
  fi
  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "  DRY_RUN sbatch: ${model}/${target} -> ${out}"
    return 0
  fi
  local jobid
  jobid="$(sbatch --parsable \
    --job-name="sm_${model}_${target}" \
    --account="${SLURM_ACCOUNT:-torch_pr_283_chemistry}" \
    --partition="${SLURM_PARTITION}" \
    --qos="${SLURM_QOS}" \
    --gres="${SLURM_TRAIN_GRES:-gpu:1}" \
    --time="${TIME_LIMIT}" \
    --output="${ROOT}/logs/smoke_matrix/sm_${model}_${target}_%j.out" \
    --error="${ROOT}/logs/smoke_matrix/sm_${model}_${target}_%j.err" \
    --export=ALL,TARGET="${target}",MODEL="${model}",MODE=smoke,N_ROUNDS="${N_ROUNDS}",OUTPUT="${out}",RESUME=never,SKIP_PREP=0 \
    "${ROOT}/scripts/slurm/run_oneopes_score_tempering.slurm")"
  echo "  ${model}/${target} -> ${jobid}"
}

n_submitted=0
for model in "${MODELS[@]}"; do
  for target in "${TARGETS[@]}"; do
    _submit_smoke "${model}" "${target}"
    n_submitted=$((n_submitted + 1))
    if [[ "${DRY_RUN}" != "1" && "${RUN_LOCAL}" != "1" && "${n_submitted}" -ge "${JOB_CAP}" ]]; then
      echo "Stopping at JOB_CAP=${JOB_CAP}; re-run to submit remaining cells."
      break 2
    fi
  done
done

echo ""
echo "Smoke matrix validation launched (${n_submitted} cells)."
echo "Monitor: squeue -u \$USER -n sm_"
echo "Logs:    logs/smoke_matrix/"

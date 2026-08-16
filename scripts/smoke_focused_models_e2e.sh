#!/usr/bin/env bash
# End-to-end Stage-B smoke: resolve + short oneopes (and optional iid) per model.
# Mirrors scripts/slurm/run_focused_paper_cell.slurm for opes_pt.
#
# Usage:
#   bash scripts/smoke_focused_models_e2e.sh
#   N_ROUNDS=10 TARGET=chignolin bash scripts/smoke_focused_models_e2e.sh

set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

TARGET="${TARGET:-chignolin}"
N_ROUNDS="${N_ROUNDS:-10}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/focused_paper_smoke_e2e}"
LOGDIR="${ROOT}/logs/smoke_e2e"
mkdir -p "${OUT_ROOT}" "${LOGDIR}"

declare -A PIXI_ENV=(
  [boltz2]=default
  [confornet_phi]=default
  [decaf]=decaf
  [of3p]=of3p
  [protenix]=protenix
)

run_opes_pt() {
  local model="$1" gpu="$2"
  local env="${PIXI_ENV[$model]}"
  local out="${OUT_ROOT}/${model}/${TARGET}/opes_pt"
  local log="${LOGDIR}/${model}_${TARGET}_opes_pt.log"
  local rc=0
  mkdir -p "${out}"
  {
    echo "[$(date -Is)] START ${model}/${TARGET}/opes_pt gpu=${gpu} n_rounds=${N_ROUNDS}"
    eval "$(pixi run --frozen -e default python scripts/slurm/resolve_focused_cell.py \
      --target "${TARGET}" --model "${model}" --sampler opes_pt --stage b --check)"
    EXTRA=()
    [[ -n "${OF3P_QUERY_JSON:-}" ]] && EXTRA+=(--query-json "${OF3P_QUERY_JSON}")
    [[ -n "${PROTENIX_JSON:-}" ]] && EXTRA+=(--protenix-json "${PROTENIX_JSON}")
    CUDA_VISIBLE_DEVICES="${gpu}" pixi run --frozen -e "${env}" \
      python -m tps_cofolding.evaluation.tps.studies.oneopes \
        --yaml "${YAML}" \
        --output "${out}" \
        --n-rounds "${N_ROUNDS}" \
        --device cuda:0 \
        --integrator euler \
        --seed 20260727 \
        --n-walkers 1 \
        --collect-replica0-interval 5 \
        --checkpoint-interval 1000 \
        --checkpoint-keep-last 2 \
        --resume never \
        --reshuffle-prob 0.35 \
        --model-id "${model}" \
        "${EXTRA[@]}"
    rc=$?
    echo "[$(date -Is)] DONE ${model} rc=${rc}"
  } >"${log}" 2>&1
  return "${rc}"
}

run_iid() {
  local model="$1" gpu="$2"
  local env="${PIXI_ENV[$model]}"
  local out="${OUT_ROOT}/${model}/${TARGET}/iid"
  local log="${LOGDIR}/${model}_${TARGET}_iid.log"
  local rc=0
  mkdir -p "${out}"
  {
    echo "[$(date -Is)] START ${model}/${TARGET}/iid gpu=${gpu}"
    eval "$(pixi run --frozen -e default python scripts/slurm/resolve_focused_cell.py \
      --target "${TARGET}" --model "${model}" --sampler iid --stage a --check)"
    CUDA_VISIBLE_DEVICES="${gpu}" pixi run --frozen -e "${env}" \
      python scripts/run_focused_iid_baseline.py \
        --target "${TARGET}" \
        --model "${model}" \
        --eval-yaml "${YAML}" \
        --output "${out}" \
        --out-root "${OUT_ROOT}" \
        --n-samples 1 \
        --n-rounds "${N_ROUNDS}" \
        --device cuda:0 \
        --score
    rc=$?
    echo "[$(date -Is)] DONE ${model} iid rc=${rc}"
  } >"${log}" 2>&1
  return "${rc}"
}

echo "E2E smoke TARGET=${TARGET} N_ROUNDS=${N_ROUNDS} OUT_ROOT=${OUT_ROOT}"
echo "Wave 1 opes_pt: boltz2@0 of3p@1 protenix@3"
run_opes_pt boltz2 0 &
p1=$!
run_opes_pt of3p 1 &
p2=$!
run_opes_pt protenix 3 &
p3=$!
wait "$p1"; e1=$?
wait "$p2"; e2=$?
wait "$p3"; e3=$?
echo "wave1 rc boltz2=${e1} of3p=${e2} protenix=${e3}"

echo "Wave 2 opes_pt: confornet_phi@0 decaf@3"
run_opes_pt confornet_phi 0 &
p4=$!
run_opes_pt decaf 3 &
p5=$!
wait "$p4"; e4=$?
wait "$p5"; e5=$?
echo "wave2 rc confornet=${e4} decaf=${e5}"

echo "Wave 3 iid (1 sample): boltz2@0 of3p@1 protenix@3"
run_iid boltz2 0 &
i1=$!
run_iid of3p 1 &
i2=$!
run_iid protenix 3 &
i3=$!
wait "$i1"; ie1=$?
wait "$i2"; ie2=$?
wait "$i3"; ie3=$?
echo "wave3 iid rc boltz2=${ie1} of3p=${ie2} protenix=${ie3}"

echo "Wave 4 iid: confornet_phi@0 decaf@3"
run_iid confornet_phi 0 &
i4=$!
run_iid decaf 3 &
i5=$!
wait "$i4"; ie4=$?
wait "$i5"; ie5=$?
echo "wave4 iid rc confornet=${ie4} decaf=${ie5}"

echo "======== E2E SUMMARY ========"
OUT_ROOT="${OUT_ROOT}" TARGET="${TARGET}" N_ROUNDS="${N_ROUNDS}" python3 - <<'PY'
import json
import os
from pathlib import Path

root = Path(os.environ["OUT_ROOT"])
target = os.environ["TARGET"]
n_rounds = int(os.environ["N_ROUNDS"])
models = ["boltz2", "of3p", "protenix", "confornet_phi", "decaf"]
ok_all = True
for model in models:
    for sampler in ("opes_pt", "iid"):
        cell = root / model / target / sampler
        meta = cell / "cell_meta.json"
        summary = cell / "oneopes_summary.json"
        status = "MISSING"
        detail = ""
        if summary.is_file():
            d = json.loads(summary.read_text())
            status = "OK" if int(d.get("completed_round", 0)) >= n_rounds else "PARTIAL"
            detail = f"completed_round={d.get('completed_round')}"
        elif (cell / "terminal_ensemble.npz").is_file() or list(cell.glob("*.npz")):
            status = "OK"
            detail = "ensemble present"
        elif meta.is_file():
            d = json.loads(meta.read_text())
            status = str(d.get("status", "unknown")).upper()
            detail = f"meta={status}"
        else:
            log = Path("logs/smoke_e2e") / f"{model}_{target}_{sampler}.log"
            if log.is_file():
                tail = log.read_text()[-400:].replace("\n", " | ")
                detail = tail[-200:]
            ok_all = False
        if status not in {"OK", "DONE"}:
            ok_all = False
        print(f"{status:8s} {model:15s} {sampler:8s} {detail}")
raise SystemExit(0 if ok_all else 1)
PY

#!/usr/bin/env bash
# A/B gate for Phase-4 precision / solver knobs against fp32 stochastic Heun.
#
# Runs matched-round cryptic cells for reference and candidate YAMLs, then
# compares reweighted ESS/n from oneopes_summary.json (full FES QC: sweep_replica_span_fes_qc.py).
#
# Usage:
#   bash scripts/precision_ab_cryptic_heun.sh
#   CANDIDATE_YAML=path/to/bf16.yaml N_ROUNDS=500 bash scripts/precision_ab_cryptic_heun.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

N_ROUNDS="${N_ROUNDS:-500}"
SEED="${SEED:-20260724}"
REFERENCE_YAML="${REFERENCE_YAML:-data/campaigns/studies/oneopes_cryptic_stochastic_heun_dense_regrow_path_weight.yaml}"
CANDIDATE_YAML="${CANDIDATE_YAML:-data/campaigns/studies/oneopes_cryptic_stochastic_heun_dense_regrow_path_weight.yaml}"
REFERENCE_OUT="${REFERENCE_OUT:-outputs/oneopes/ab_reference_fp32_heun}"
CANDIDATE_OUT="${CANDIDATE_OUT:-outputs/oneopes/ab_candidate}"
GPU="${GPU:-0}"

run_cell() {
  local yaml="$1"
  local out="$2"
  local tag="$3"
  YAML="${yaml}" OUTPUT="${out}" LOG_DIR="logs/oneopes/${tag}" \
    N_ROUNDS="${N_ROUNDS}" SEED="${SEED}" RESUME=never GPU="${GPU}" NGPU=1 \
    bash scripts/run_cryptic_stochastic_heun_dense.sh
  local pid
  pid="$(cat "logs/oneopes/${tag}/study.pid")"
  wait "${pid}"
}

echo "Reference: ${REFERENCE_YAML} -> ${REFERENCE_OUT}"
run_cell "${REFERENCE_YAML}" "${REFERENCE_OUT}" "ab_reference"

echo "Candidate: ${CANDIDATE_YAML} -> ${CANDIDATE_OUT}"
run_cell "${CANDIDATE_YAML}" "${CANDIDATE_OUT}" "ab_candidate"

pixi run --frozen -e default python - <<'PY'
import json
from pathlib import Path

ref = Path("outputs/oneopes/ab_reference_fp32_heun/oneopes_summary.json")
cand = Path("outputs/oneopes/ab_candidate/oneopes_summary.json")
for label, path in ("reference", ref), ("candidate", cand):
    if not path.is_file():
        raise SystemExit(f"missing {label} summary: {path}")
payload = {
    "reference": json.loads(ref.read_text()),
    "candidate": json.loads(cand.read_text()),
}
out = Path("outputs/oneopes/ab_precision_qc.json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(payload, indent=2) + "\n")
print(f"Wrote {out}")
print("Run scripts/sweep_replica_span_fes_qc.py on completed occupancy runs for full FES parity QC.")
PY

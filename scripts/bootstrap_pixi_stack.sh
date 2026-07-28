#!/usr/bin/env bash
# Install editable third_party packages into a pixi multi-model environment.
# Pixi owns the interpreter + CUDA torch; this script fills in the stack-specific
# packages that are awkward for uv to solve (openfold3, shadowed boltz, etc.).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

STACK="${1:-}"
if [[ -z "$STACK" ]]; then
  echo "usage: $0 {of3p|decaf|protenix|conformix|all}" >&2
  exit 2
fi

pip_in() {
  local env_name="$1"
  shift
  echo "[bootstrap] pixi -e $env_name -- python -m pip $*"
  pixi run -e "$env_name" -- python -m pip "$@"
}

do_of3p() {
  echo "[bootstrap] of3p"
  pip_in of3p install -U pip setuptools wheel
  pip_in of3p install -e "third_party/openfold-3"
  pip_in of3p install -e "third_party/confornets"
  pip_in of3p install -e ".[allatom,analysis,cli,dev]"
  pip_in of3p install "huggingface_hub>=0.20"
  pixi run -e of3p -- python - <<'PY'
import openfold3, confornet, tps_cofolding
print("openfold3", openfold3.__file__)
print("confornet", confornet.__file__)
print("tps_cofolding", tps_cofolding.__file__)
try:
    import boltz
    raise SystemExit(f"FAIL: boltz must not be in of3p env: {boltz.__file__}")
except ImportError:
    print("ok: boltz not in of3p env")
PY
}

do_decaf() {
  echo "[bootstrap] decaf"
  pip_in decaf install -U pip setuptools wheel
  pip_in decaf install -e "third_party/decaf"
  pip_in decaf install -e ".[boltz,allatom,analysis,cli,dev]"
  pip_in decaf install "huggingface_hub>=0.20"
  pixi run -e decaf -- python - <<'PY'
import boltz, tps_cofolding
print("boltz", boltz.__file__)
assert "decaf" in str(boltz.__file__), boltz.__file__
print("tps_cofolding", tps_cofolding.__file__)
print("ok: DeCAF boltz shadow is intentional")
PY
}

do_protenix() {
  echo "[bootstrap] protenix"
  pip_in protenix install -U pip setuptools wheel
  # Prefer a CPU-lean install when possible; fall back to full requirements.
  if ! pixi run -e protenix -- python -m pip install -e "third_party/Protenix" -- \
      --cpu 2>/dev/null; then
    pip_in protenix install -e "third_party/Protenix" || \
      pip_in protenix install -e "third_party/Protenix" --no-build-isolation
  fi
  pip_in protenix install -e ".[allatom,analysis,cli,dev]"
  pip_in protenix install "huggingface_hub>=0.20"
  pixi run -e protenix -- python - <<'PY'
import protenix, tps_cofolding
print("protenix", protenix.__file__)
print("tps_cofolding", tps_cofolding.__file__)
try:
    import boltz
    raise SystemExit(f"FAIL: boltz must not be in protenix env: {boltz.__file__}")
except ImportError:
    print("ok: boltz not in protenix env")
PY
}

do_conformix() {
  echo "[bootstrap] conformix"
  pip_in conformix install -U pip setuptools wheel
  pip_in conformix install -e "third_party/conformix/conformix_boltz"
  pip_in conformix install -e ".[allatom,analysis,cli,dev]"
  pip_in conformix install "huggingface_hub>=0.20"
  pixi run -e conformix -- python - <<'PY'
import boltz, tps_cofolding
print("boltz", boltz.__file__)
assert "conformix" in str(boltz.__file__), boltz.__file__
print("tps_cofolding", tps_cofolding.__file__)
print("ok: ConforMix boltz shadow is intentional")
PY
}

case "$STACK" in
  of3p) do_of3p ;;
  decaf) do_decaf ;;
  protenix) do_protenix ;;
  conformix) do_conformix ;;
  all)
    do_of3p
    do_decaf
    do_protenix
    do_conformix
    ;;
  *)
    echo "unknown stack: $STACK" >&2
    exit 2
    ;;
esac

echo "[bootstrap] done ($STACK)"

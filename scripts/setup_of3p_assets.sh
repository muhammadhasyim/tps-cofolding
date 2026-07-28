#!/usr/bin/env bash
# Download OF3p2 checkpoint, Biotite CCD, and compile USalign for ConforNets eval.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

CACHE="${OPENFOLD_CACHE:-$ROOT/.cache/openfold}"
export OPENFOLD_CACHE="$CACHE"
mkdir -p "$CACHE"

echo "[setup-of3p-assets] OPENFOLD_CACHE=$OPENFOLD_CACHE"
# Prefer the explicit weight fetcher (lands in $OPENFOLD_CACHE). setup_openfold
# ignores OPENFOLD_CACHE and defaults to ~/.openfold3.
if [[ ! -f "$CACHE/of3-p2-155k.pt" ]]; then
  if [[ -x "$ROOT/.pixi/envs/default/bin/python" ]]; then
    "$ROOT/.pixi/envs/default/bin/python" "$ROOT/scripts/fetch_model_weights.py" --stacks of3p \
      || echo "WARNING: fetch_model_weights of3p failed"
  elif command -v setup_openfold >/dev/null 2>&1; then
    setup_openfold || echo "WARNING: setup_openfold failed; run pixi run fetch-model-weights"
  else
    echo "WARNING: of3-p2-155k.pt missing; run: pixi run fetch-model-weights -- --stacks of3p"
  fi
else
  echo "[setup-of3p-assets] of3-p2-155k.pt already present"
fi

# Compile USalign into third_party/confornets/packages/
USALIGN_DIR="$ROOT/third_party/confornets/packages"
mkdir -p "$USALIGN_DIR"
if [[ ! -x "$USALIGN_DIR/USalign" ]]; then
  TMP="$(mktemp -d)"
  if curl -fsSL "https://aideepmed.com/US-align/bin/module/USalign.cpp" -o "$TMP/USalign.cpp"; then
    g++ -O3 -ffast-math -o "$USALIGN_DIR/USalign" "$TMP/USalign.cpp" || \
      g++ -O3 -o "$USALIGN_DIR/USalign" "$TMP/USalign.cpp" || \
      echo "WARNING: USalign compile failed"
  else
    echo "WARNING: could not download USalign.cpp"
  fi
  rm -rf "$TMP"
fi
ls -la "$USALIGN_DIR/USalign" 2>/dev/null || true
echo "[setup-of3p-assets] done"

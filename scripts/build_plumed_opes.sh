#!/usr/bin/env bash
# Compile the PLUMED "opes" module (OPES_METAD / OPES_EXPLORE) as a LOAD-able
# plugin against the conda-forge "plumed" kernel.
#
# Why this exists: the "opes" module ships with PLUMED2 but is *default-off*
# upstream (third_party/plumed2/src/opes/module.type), and conda-forge's
# "plumed" binary package does not enable it either (`plumed config has opes`
# reports "not found"). Rather than building all of PLUMED from source (slow,
# and duplicates the conda-forge binary we already depend on), this compiles
# just the opes/*.cpp sources from the pinned third_party/plumed2 submodule
# into a shared library that PLUMED loads at runtime via `LOAD FILE=...`,
# exactly the mechanism PLUMED documents for adding actions to a prebuilt
# kernel (`plumed mklib`).
#
# ABI note: the object code must be compiled with a compiler whose libstdc++
# matches the one the conda-forge "plumed" package links against (currently
# GCC 14), *not* whatever system compiler happens to be on PATH -- otherwise
# typeinfo/vtable mismatches across the two independently-compiled C++ TUs
# cause a segfault inside PLUMED's ActionRegister the first time the loaded
# action is used. `pixi run -e plumed-build` provides that matched compiler
# (see the `plumed-build` feature in pixi.toml); this script fails loudly if
# it is not on PATH instead of silently falling back to a mismatched one.
#
# Usage:
#   pixi run -e plumed-build bash scripts/build_plumed_opes.sh
#
# Note: under the pixi "mpi" env, opes is compiled into the MPI kernel via
# scripts/build_plumed_mpi.sh (--enable-modules=all); Opes.so is not needed.
#
# Output: $TPS_COFOLDING_PLUMED_OPES_LIB (default:
#   $TPS_COFOLDING_CACHE_ROOT/plumed_modules/Opes.so), picked up automatically
# by PlumedMDSession for the opes_metad / opes_explore methods.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OPES_SRC_DIR="${REPO_ROOT}/third_party/plumed2/src/opes"
CACHE_ROOT="${TPS_COFOLDING_CACHE_ROOT:-${REPO_ROOT}/.cache}"
OUT_LIB="${TPS_COFOLDING_PLUMED_OPES_LIB:-${CACHE_ROOT}/plumed_modules/Opes.so}"
DEFAULT_RUNTIME_PREFIX="${REPO_ROOT}/.pixi/envs/default"

if [ -z "${CONDA_PREFIX:-}" ]; then
  echo "ERROR: CONDA_PREFIX is not set. Run this inside the pixi environment that" >&2
  echo "provides the ABI-matched compiler, e.g.:" >&2
  echo "  pixi run -e plumed-build bash scripts/build_plumed_opes.sh" >&2
  exit 1
fi

# The plugin must link against the *exact same* libplumedKernel.so file (by
# path) that the runtime Python process will dlopen via PLUMED_KERNEL --
# otherwise two independent copies of PLMD::ActionRegister/RTTI end up
# loaded in one process and PLUMED segfaults the first time the plugin's
# action runs. The compiler comes from CONDA_PREFIX (plumed-build, GCC 14 to
# match conda-forge's plumed build), but the *headers and kernel* to link
# against are the runtime env's (default: the "gpu" env actually used to run
# tps-cofolding), which may differ from CONDA_PREFIX when this script is
# invoked via `pixi run -e plumed-build` (a separate env/prefix from "gpu").
# Default to the serial gpu env kernel (pixi activation PLUMED_KERNEL), NOT
# .cache/plumed_mpi — linking against MPI when runtime uses serial causes
# undefined-symbol failures at plugin load.
RUNTIME_PREFIX="${TPS_COFOLDING_PLUMED_RUNTIME_PREFIX:-${DEFAULT_RUNTIME_PREFIX}}"
if [ ! -f "${RUNTIME_PREFIX}/lib/libplumedKernel.so" ]; then
  RUNTIME_PREFIX="${REPO_ROOT}/.pixi/envs/gpu"
fi
if [ ! -f "${RUNTIME_PREFIX}/lib/libplumedKernel.so" ] && [ -n "${CONDA_PREFIX:-}" ]; then
  RUNTIME_PREFIX="${CONDA_PREFIX}"
fi
if [ -n "${PLUMED_KERNEL:-}" ] && [ -f "${PLUMED_KERNEL}" ]; then
  PLUMED_KERNEL_LIB="${PLUMED_KERNEL}"
  RUNTIME_PREFIX="$(dirname "$(dirname "${PLUMED_KERNEL}")")"
else
  PLUMED_KERNEL_LIB="${RUNTIME_PREFIX}/lib/libplumedKernel.so"
fi
if [ ! -f "${PLUMED_KERNEL_LIB}" ]; then
  echo "ERROR: PLUMED kernel not found at ${PLUMED_KERNEL_LIB}" >&2
  exit 1
fi
PLUMED_CONFIG="${RUNTIME_PREFIX}/lib/plumed/src/config/config.txt"
if [ -f "${PLUMED_CONFIG}" ]; then
  if grep -qi '^has mpi on' "${PLUMED_CONFIG}"; then
    echo "  kernel MPI    : on"
  else
    echo "  kernel MPI    : off (serial — matches default pixi gpu env)"
  fi
fi
PLUMED_INCLUDEDIR="${RUNTIME_PREFIX}/include"
COMPILE_OPTS_SH="${RUNTIME_PREFIX}/lib/plumed/src/config/compile_options.sh"
if [ ! -f "${COMPILE_OPTS_SH}" ]; then
  echo "ERROR: ${COMPILE_OPTS_SH} not found; is PLUMED installed at ${RUNTIME_PREFIX}?" >&2
  exit 1
fi

if [ ! -f "${OPES_SRC_DIR}/OPESmetad.cpp" ]; then
  echo "ERROR: ${OPES_SRC_DIR} is missing (submodule not checked out)." >&2
  echo "  git submodule update --init third_party/plumed2" >&2
  exit 1
fi

# Matched compiler from the plumed-build feature (gxx_linux-64, GCC 14 to
# match conda-forge's plumed build). Falls back to searching PATH for the
# conda cross-compiler name but refuses to silently use $CXX/system g++.
MATCHED_CXX="${PLUMED_OPES_BUILD_CXX:-}"
if [ -z "${MATCHED_CXX}" ]; then
  MATCHED_CXX="$(command -v x86_64-conda-linux-gnu-g++ || true)"
fi
if [ -z "${MATCHED_CXX}" ] || [ ! -x "${MATCHED_CXX}" ]; then
  echo "ERROR: could not find the ABI-matched compiler (x86_64-conda-linux-gnu-g++)." >&2
  echo "Run this script via: pixi run -e plumed-build bash scripts/build_plumed_opes.sh" >&2
  exit 1
fi

echo "== Building PLUMED opes module =="
echo "  source dir     : ${OPES_SRC_DIR}"
echo "  matched g++    : ${MATCHED_CXX}"
echo "  plumed kernel  : ${PLUMED_KERNEL_LIB}"
echo "  output library : ${OUT_LIB}"

WORKDIR="$(mktemp -d)"
trap 'rm -rf "${WORKDIR}"' EXIT
cp "${OPES_SRC_DIR}"/*.cpp "${OPES_SRC_DIR}"/*.h "${WORKDIR}/"
cd "${WORKDIR}"

export PLUMED_INCLUDEDIR
export PLUMED_PROGRAM_NAME=plumed
# shellcheck source=/dev/null
source "${COMPILE_OPTS_SH}"
compile_cmd="$(printf '%s' "${compile}" | sed "s|^[^ ]*|${MATCHED_CXX}|")"

objs=()
for f in *.cpp; do
  obj="${f%.cpp}.o"
  eval "${compile_cmd}" -o "${obj}" "${f}"
  objs+=("${obj}")
done

link_cmd="$(printf '%s' "${link_installed}" | sed "s|^[^ ]*|${MATCHED_CXX}|")"
# Strip the trailing bare libplumedKernel.so path from the extracted link
# command (it drops the DT_NEEDED entry under --as-needed with no otherwise
# resolvable symbol) and re-add it explicitly with --no-as-needed so the
# built plugin always finds the kernel's symbols (PLMD::Action typeinfo,
# ActionRegister, ...) at dlopen time regardless of link-time symbol usage
# heuristics.
link_cmd="${link_cmd% "${PLUMED_KERNEL_LIB}"}"

mkdir -p "$(dirname "${OUT_LIB}")"
eval "${link_cmd}" "${objs[@]}" -Wl,--no-as-needed "${PLUMED_KERNEL_LIB}" \
  -Wl,-rpath,"$(dirname "${PLUMED_KERNEL_LIB}")" -o "${OUT_LIB}"

echo "== Built ${OUT_LIB} =="
ldd "${OUT_LIB}" | grep -i plumed || true

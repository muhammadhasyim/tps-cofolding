#!/usr/bin/env bash
# Build PLUMED 2.10 from third_party/plumed2 with MPI + the opes module enabled.
#
# The conda-forge "plumed" package is serial-only (has mpi off). WALKERS_MPI and
# setMPIComm require a kernel compiled with MPI. This script uses the conda
# toolchain from the pixi "mpi" environment (GCC 14 + OpenMPI) so the resulting
# libplumedKernel.so and mpi4py load the same libmpi.so from $CONDA_PREFIX.
#
# PLUMED does not support a fully out-of-tree build: configure runs inside
# third_party/plumed2 (Makefile.conf lands in the submodule). Use
# `make distclean` there to reset.
#
# Usage:
#   pixi run -e mpi build-plumed-mpi
#
# With opes compiled into the kernel (--enable-modules=all), you do NOT need the
# separate Opes.so plugin from scripts/build_plumed_opes.sh.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PLUMED_SRC="${REPO_ROOT}/third_party/plumed2"
CACHE_ROOT="${TPS_COFOLDING_CACHE_ROOT:-${REPO_ROOT}/.cache}"
INSTALL_PREFIX="${TPS_COFOLDING_PLUMED_MPI_PREFIX:-${CACHE_ROOT}/plumed_mpi}"
JOBS="${PLUMED_MPI_BUILD_JOBS:-$(nproc 2>/dev/null || echo 4)}"
STAMP="${INSTALL_PREFIX}/.build_stamp"

if [ -z "${CONDA_PREFIX:-}" ]; then
  echo "ERROR: CONDA_PREFIX is not set. Run inside the pixi mpi env, e.g.:" >&2
  echo "  pixi run -e mpi build-plumed-mpi" >&2
  exit 1
fi

# Always use conda OpenMPI from this pixi env. Do not honor MPICXX/MPI CC from the
# login shell (Torch often exports cluster OpenMPI from module load).
export PATH="${CONDA_PREFIX}/bin:${PATH}"
unset MPICXX MPICC 2>/dev/null || true

MPICXX="${PLUMED_MPI_MPICXX:-${CONDA_PREFIX}/bin/mpicxx}"
MPICC="${PLUMED_MPI_MPICC:-${CONDA_PREFIX}/bin/mpicc}"
if [ ! -x "${MPICXX}" ]; then
  echo "ERROR: MPI C++ wrapper not found at ${MPICXX}." >&2
  echo "Install the mpi feature (openmpi) and run: pixi run -e mpi build-plumed-mpi" >&2
  exit 1
fi
echo "  mpicxx uses: $(${MPICXX} -show 2>/dev/null | head -c 160)..."

if [ ! -f "${PLUMED_SRC}/configure" ]; then
  echo "ERROR: ${PLUMED_SRC}/configure missing. Run:" >&2
  echo "  git submodule update --init third_party/plumed2" >&2
  exit 1
fi

cd "${PLUMED_SRC}"

echo "== Configuring PLUMED (MPI + all modules incl. opes) =="
echo "  source     : ${PLUMED_SRC}"
echo "  prefix     : ${INSTALL_PREFIX}"
echo "  mpicxx     : ${MPICXX}"
echo "  jobs       : ${JOBS}"

need_configure=1
if [ -f "${PLUMED_SRC}/Makefile.conf" ] && [ -f "${STAMP}" ]; then
  if grep -q "prefix=${INSTALL_PREFIX}" "${STAMP}" 2>/dev/null \
     && grep -qi '^has mpi on' "${PLUMED_SRC}/Makefile.conf" 2>/dev/null \
     && grep -q "mpicxx=${MPICXX}" "${STAMP}" 2>/dev/null \
     && grep -q "^CXX=${MPICXX}" "${PLUMED_SRC}/Makefile.conf" 2>/dev/null; then
    need_configure=0
    echo "  (reusing existing Makefile.conf; delete ${STAMP} or run make distclean to reconfigure)"
  elif grep -q "^CXX=" "${PLUMED_SRC}/Makefile.conf" 2>/dev/null \
     && ! grep -q "^CXX=${MPICXX}" "${PLUMED_SRC}/Makefile.conf" 2>/dev/null; then
    echo "  (Makefile.conf uses a different mpicxx; reconfiguring with ${MPICXX})"
    make distclean 2>/dev/null || true
  fi
fi

if [ "${need_configure}" -eq 1 ]; then
  rm -f "${STAMP}"
  export LDFLAGS="-Wl,-rpath,${CONDA_PREFIX}/lib ${LDFLAGS:-}"
  CXX="${MPICXX}" CC="${MPICC}" \
    ./configure \
      --prefix="${INSTALL_PREFIX}" \
      --enable-modules=all \
      --disable-python
  mkdir -p "${INSTALL_PREFIX}"
  echo "prefix=${INSTALL_PREFIX}" > "${STAMP}"
  echo "mpicxx=${MPICXX}" >> "${STAMP}"
fi

echo "== Building =="
make -j"${JOBS}"

echo "== Installing to ${INSTALL_PREFIX} =="
make install

KERNEL="${INSTALL_PREFIX}/lib/libplumedKernel.so"
CFG="${INSTALL_PREFIX}/lib/plumed/src/config/config.txt"
if [ ! -f "${KERNEL}" ]; then
  echo "ERROR: expected kernel at ${KERNEL}" >&2
  exit 1
fi

echo "== Verifying =="
if grep -qi '^has mpi on' "${CFG}"; then
  echo "  MPI support : ON"
else
  echo "ERROR: ${CFG} does not report 'has mpi on'" >&2
  exit 1
fi

if "${INSTALL_PREFIX}/bin/plumed" config -h 2>/dev/null | grep -qi opes; then
  echo "  opes module : present in kernel"
else
  echo "  WARNING: 'plumed config' did not list opes; OPES actions may still work if module linked."
fi

cat <<EOF

== MPI PLUMED installed ==

  pixi run -e mpi mpirun -n 2 python scripts/run_plumed_walkers_mpi_parity.py -o /tmp/mpi_test

EOF

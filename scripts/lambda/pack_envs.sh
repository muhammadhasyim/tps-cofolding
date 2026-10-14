#!/usr/bin/env bash
# Pack the four pixi envs into one zstd tarball each on Torch and send them to the Lambda filesystem
# as large files. Lambda's shared filesystem creates ~190 small files/s (local disk ~48,000/s), so
# shipping the envs as loose files takes hours; tarballs go at network speed and are unpacked onto
# the instance's local disk by bootstrap_instance.sh.
#
#   REMOTE_BASE=/lambda/nfs/<fs> scripts/lambda/pack_envs.sh <ssh-host>
set -euo pipefail
HOST="${1:?ssh host}"; : "${REMOTE_BASE:?set REMOTE_BASE}"
KEY="${LAMBDA_KEY:-$HOME/.ssh/id_ed25519_lambda}"
PACK=/scratch/mh7373/tps-cofolding/.lambda_pack
SSH="ssh -i ${KEY} -o ServerAliveInterval=30 -o ServerAliveCountMax=6"
mkdir -p "${PACK}"
ssh -i "${KEY}" "${HOST}" "mkdir -p ${REMOTE_BASE}/pack"
pids=()
for e in default of3p mpi plumed-build; do
  (
    t0=$(date +%s)
    nice -n 19 tar -C /scratch/mh7373 -cf - "tps-cofolding/.pixi/envs/${e}" | nice -n 19 zstd -T2 -3 -q -o "${PACK}/env_${e}.tar.zst" -f
    rsync -a --partial --timeout=300 -e "${SSH}" "${PACK}/env_${e}.tar.zst" "${HOST}:${REMOTE_BASE}/pack/"
    echo "env ${e}: packed+sent in $(( $(date +%s) - t0 )) s, $(du -h "${PACK}/env_${e}.tar.zst" | cut -f1)"
  ) & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
echo "pack_envs done"

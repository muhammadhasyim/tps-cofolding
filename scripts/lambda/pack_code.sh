#!/usr/bin/env bash
# Pack code + small caches into one tarball and send it, with the two large weight sets as plain
# files, to the Lambda filesystem (see pack_envs.sh for why: the filesystem is slow on small files).
#
#   REMOTE_BASE=/lambda/nfs/<fs> scripts/lambda/pack_code.sh <ssh-host>
set -euo pipefail
HOST="${1:?ssh host}"; : "${REMOTE_BASE:?set REMOTE_BASE}"
KEY="${LAMBDA_KEY:-$HOME/.ssh/id_ed25519_lambda}"
SSH="ssh -i ${KEY} -o ServerAliveInterval=30 -o ServerAliveCountMax=6"
B=/scratch/mh7373
WT=tps-cofolding/.claude/worktrees/score-tempering-v2
PACK=${B}/tps-cofolding/.lambda_pack; mkdir -p "${PACK}"
CKPT=tps-cofolding/outputs/campaigns/membrane/membrane_paper_colabfold_dist/PF0708/diversity/membrane/PF0708/seed_0/PF0708_step_20_confornet_0.pt

tar -C "${B}" -cf - \
  --transform="s#^cofolding-boltzmann/data/external/#${WT}/data/external/#" \
  --exclude="${WT}/logs" --exclude="${WT}/outputs" --exclude="${WT}/talks" --exclude="${WT}/.claude" \
  --exclude="${WT}/.cache" --exclude="${WT}/.pixi" --exclude="*.pptx" --exclude="__pycache__" --exclude="tps-cofolding/third_party/*/.git" --exclude=".pytest_cache" --exclude=".ruff_cache" \
  "${WT}" tps-cofolding/pixi.lock tps-cofolding/pixi.toml \
  tps-cofolding/cache cofolding-boltzmann/third_party/boltz .pixi/bin/pixi \
  cofolding-boltzmann/data/external/mdd_zenodo/extracted/1a9u \
  tps-cofolding/third_party/openfold-3 tps-cofolding/third_party/confornets "${CKPT}" \
  tps-cofolding/.cache/{plumed_mpi,plumed_modules,plumed_mpi_build,plumed_mpi_build2,amaro,huggingface} \
  | zstd -T4 -3 -q -f -o "${PACK}/code.tar.zst"

ssh -i "${KEY}" "${HOST}" "mkdir -p ${REMOTE_BASE}/pack ${REMOTE_BASE}/weights"
rsync -a --partial --timeout=300 -e "${SSH}" "${PACK}/code.tar.zst" "${HOST}:${REMOTE_BASE}/pack/"
# large single files: fine on the shared filesystem
rsync -a --partial --timeout=300 -e "${SSH}" "${B}/tps-cofolding/.cache/openfold/" "${HOST}:${REMOTE_BASE}/weights/openfold/"
rsync -a --partial --timeout=300 -e "${SSH}" --exclude='boltz2_aff.ckpt' --exclude='mols.tar' \
  "${B}/cofolding-boltzmann/.cache/boltz/" "${HOST}:${REMOTE_BASE}/weights/boltz/"
rsync -a --partial --timeout=300 -e "${SSH}" "${B}/tps-cofolding/.cache/decaf/ccd.pkl" "${HOST}:${REMOTE_BASE}/weights/ccd.pkl"
echo "pack_code done: $(du -h "${PACK}/code.tar.zst" | cut -f1)"

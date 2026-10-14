#!/usr/bin/env bash
# Run on a Lambda instance (as ubuntu) before starting cells. Rebuilds the Torch path layout on the
# instance's LOCAL disk: the shared filesystem makes ~190 small files/s (local disk ~48,000/s), so
# the pixi envs and the code are unpacked from tarballs onto local disk, and only the two large
# weight sets are linked in from the filesystem.
#
#   bash bootstrap_instance.sh /lambda/nfs/<filesystem>
#
# Needs <fs>/pack/{env_*.tar.zst,code.tar.zst} (pack_envs.sh, pack_code.sh) and <fs>/weights/{boltz,openfold}.
# Idempotent: envs that are already unpacked are skipped; the code archive is always re-extracted.
set -euo pipefail
FS="${1:?path of the persistent filesystem, e.g. /lambda/nfs/tps-cofolding-project}"
for f in "${FS}/pack/code.tar.zst" "${FS}/weights/boltz" "${FS}/weights/openfold" "${FS}/weights/ccd.pkl"; do
  [[ -e "${f}" ]] || { echo "missing ${f}: pack_envs.sh / pack_code.sh have not finished"; exit 1; }
done
ls "${FS}"/pack/env_*.tar.zst >/dev/null

sudo mkdir -p /scratch/mh7373 && sudo chown -R "$(id -u):$(id -g)" /scratch
[[ -L /scratch ]] && { echo "/scratch is a symlink from an older bootstrap; remove it first"; exit 1; }
sudo apt-get install -y -qq rsync tmux zstd >/dev/null 2>&1 || true

# 1) envs and code: tarballs unpacked in parallel onto local disk
pids=()
for t in "${FS}"/pack/env_*.tar.zst; do
  env="$(basename "${t}" .tar.zst)"; env="${env#env_}"
  if [[ -d "/scratch/mh7373/tps-cofolding/.pixi/envs/${env}/conda-meta" ]]; then echo "env ${env}: already unpacked"; continue; fi
  ( zstd -dc -T0 "${t}" | tar -C /scratch/mh7373 -xf - && echo "env ${env}: unpacked" ) & pids+=($!)
done
for p in "${pids[@]}"; do wait "${p}" || { echo "ERROR: an environment archive failed to unpack"; exit 1; }; done
# The code archive shares parent directories with the env archives, so it is unpacked afterwards, not in parallel
# (unpacking them together raced once and left the Boltz source half-written).
zstd -dc -T0 "${FS}/pack/code.tar.zst" | tar -C /scratch/mh7373 -xf - || { echo "ERROR: the code archive failed to unpack"; exit 1; }
echo "code: unpacked"

# 2) weights stay on the filesystem (few large files); recreate the Torch symlink chain
mkdir -p /scratch/mh7373/cofolding-boltzmann/.cache
ln -sfn "${FS}/weights/boltz" /scratch/mh7373/cofolding-boltzmann/.cache/boltz
ln -sfn /scratch/mh7373/cofolding-boltzmann/.cache/boltz /scratch/mh7373/tps-cofolding/.cache/boltz
ln -sfn "${FS}/weights/openfold" /scratch/mh7373/tps-cofolding/.cache/openfold
# boltz/ccd.pkl is a symlink into .cache/decaf (the rest of that 4 GB dir is not needed)
mkdir -p /scratch/mh7373/tps-cofolding/.cache/decaf
ln -sfn "${FS}/weights/ccd.pkl" /scratch/mh7373/tps-cofolding/.cache/decaf/ccd.pkl
mkdir -p /scratch/mh7373/tps-cofolding/.cache/{xdg,torch,huggingface,triton,torchinductor,torch_extensions,wandb,pixi,tmp}

# 3) worktree glue: its .pixi/envs, .cache and pixi.lock are symlinks into the main checkout on Torch
WT=/scratch/mh7373/tps-cofolding/.claude/worktrees/score-tempering-v2
mkdir -p "${WT}/outputs" "${WT}/logs/lambda" "${WT}/.pixi"
ln -sfn /scratch/mh7373/tps-cofolding/.pixi/envs "${WT}/.pixi/envs"
ln -sfn /scratch/mh7373/tps-cofolding/.cache "${WT}/.cache"
ln -sfn /scratch/mh7373/tps-cofolding/pixi.lock "${WT}/pixi.lock"
[[ -e "${WT}/outputs/campaigns" ]] || ln -s /scratch/mh7373/tps-cofolding/outputs/campaigns "${WT}/outputs/campaigns"
[[ -e "${WT}/third_party/boltz" ]] || ln -s /scratch/mh7373/cofolding-boltzmann/third_party/boltz "${WT}/third_party/boltz"

# 4) outputs go straight to the persistent filesystem (see link_outputs.sh)
bash "${WT}/scripts/lambda/link_outputs.sh" "${FS}"

export PATH="/scratch/mh7373/.pixi/bin:${PATH}"
command -v pixi >/dev/null || { echo "pixi missing"; exit 1; }
nvidia-smi --query-gpu=index,name,memory.total --format=csv
for e in default of3p mpi plumed-build; do
  [[ -d "/scratch/mh7373/tps-cofolding/.pixi/envs/${e}/conda-meta" ]] || { echo "env ${e} missing"; exit 1; }
done
echo "bootstrap ok. Next: python3 scripts/lambda/run_host.py start <label> --smoke"

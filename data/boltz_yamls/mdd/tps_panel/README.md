# MDD TPS pilot panel (10 targets)

Ten protein-ligand systems selected for TPS+OPES model FES evaluation against
reference MD landscapes under `outputs/mdd_fes/{target}/`.

| Tier | Targets | Notes |
|------|---------|-------|
| Trimodal `ligand_rmsd` | `1a9u`, `2nq6`, `1dzm`, `1sv3` | Three distinct RMSD wells |
| High-barrier bimodal | `1br5`, `1std`, `4dgm`, `1qy1` | ~4–5 kBT two-state binding |
| Large RMSD split | `3nwb`, `4huo` | Bound vs displaced modes |

## Prep workflow

```bash
export PYTHONPATH=src/python

# 1. MSA caches (ColabFoldDB required; falls back to query-only stubs if missing)
python scripts/build_mdd_msa_caches.py \
  --manifest data/boltz_yamls/mdd/tps_panel/manifest.json \
  --yaml-dir data/boltz_yamls/mdd/tps_panel \
  --full-corpus \
  --only 1a9u 2nq6 1dzm 1sv3 1br5 1std 4dgm 1qy1 3nwb 4huo

# 2. Boltz prep + native X1
python -m tps_cofolding.data.prep.build_caches \
  --source mdd \
  --manifest data/boltz_yamls/mdd/tps_panel/manifest.json \
  --yaml-dir data/boltz_yamls/mdd/tps_panel \
  --skip-msa --device cuda:0 \
  --only 1a9u 2nq6 1dzm 1sv3 1br5 1std 4dgm 1qy1 3nwb 4huo

# 3. Validate
python scripts/validate_mdd_pool_for_training.py \
  --manifest data/boltz_yamls/mdd/tps_panel/manifest.json \
  --require-msa-files --check-prep
```

## TPS eval (after adjoint checkpoint)

```bash
python scripts/eval_mdd_tps_fes.py \
  --yaml data/campaigns/adjoint_sde/mdd_bms_ctrl_1a9u_overfit.yaml \
  --checkpoint checkpoints/adjoint_sde/mdd_bms_ctrl_1a9u/adjoint_ckpt_ema_latest.pt \
  --target 1a9u \
  --kernel controller \
  --n-sde-steps 32 --integrator euler --no-compile-denoiser \
  --n-mc-steps 50 \
  --opes-cv ligand_rmsd,ligand_contacts \
  --output outputs/mdd_tps_fes/1a9u \
  --reference-fes outputs/mdd_fes/1a9u/fes_ligand_rmsd_ligand_contacts.npz
```

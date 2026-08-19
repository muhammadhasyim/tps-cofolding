# OPES postprocessing (PLUMED parity)

This project mirrors PLUMED OPES_METAD / OPES_METAD_EXPLORE postprocessing from
`third_party/plumed2/user-doc/tutorials/others/opes-metad/`.

Bias engine is set in campaign YAML (`bias.engine`; see [`plumed_bias.md`](plumed_bias.md)):

| Engine | Kernel STATE | Primary FES path |
|--------|--------------|------------------|
| **`plumed`** | Owned by the live PLUMED kernel | PLUMED-native STATE dumps → upstream `FES_from_State.py` |
| **`torch`** | `TorchOPESBias` JSON / exported PLUMED STATE | `fes_state_grid_2d` / eval `opes_state.dat` (GPU batched) |

Both paths use the same STATE math (`prob`, `F/kBT`, explore vs convergence `sf`). Use **`engine: torch`** when you need the in-repo GPU estimator or parity checks against PLUMED.

## FES from kernels (`FES_from_State.py`)

Internal OPES estimate from deposited Gaussians:

- `prob(s) = KDE_sum / (Zed × norm) + ε` with `norm = counter` (explore) or `sum_weights` (convergence)
- `F/kBT = -sf × log(prob / max prob)` with `sf = γ` (explore) or `1` (convergence)

**Torch engine:** `TorchOPESBias.fes_state_grid(grid_cv)` — batched `(P, N, D)` distances, one `.cpu()` for I/O. Eval runs also write `opes_state.dat` via `dump_plumed_state` for PLUMED-tool compatibility.

```bash
PYTHONPATH=src/python python scripts/opes_fes_from_state.py \
  --checkpoint checkpoints/.../adjoint_ckpt_latest.pt \
  --target-key data/boltz_yamls/torchmd/chignolin.yaml \
  --kt 1 --bin 60,60 -o fes.dat --device cuda:0
```

Imports live under ``tps_cofolding.physics.bias`` (formerly ``simulation.bias``).

## FES from reweighting (`FES_from_Reweighting.py`)

Equilibrium-style estimate from biased samples:

- `F(s) = -kBT × logsumexp_i [ bias_i − ½ ‖(s − s_i)/σ ‖² ]`
- `bias_i = V(s_i)/kBT` at sample time (instantaneous OPES bias)

Requires **COLVAR** logs from training (`opes.colvar_log_dir` in campaign YAML).

```bash
PYTHONPATH=src/python python scripts/opes_fes_from_reweighting.py \
  --colvar outputs/adjoint_sde/opes_colvar/chignolin/COLVAR \
  --sigma 0.5,0.5 --kt 1 --cv rmsd,rg -o fes-rew.dat
```

## Collection logging

```yaml
opes:
  colvar_log_dir: outputs/adjoint_sde/opes_colvar
  colvar_flush_stride: 256
  state_dump_dir: outputs/adjoint_sde/opes_state
  state_dump_on_flush: false
```

COLVAR rows use the **frozen** bias from the FKC rollout (`V_term/kBT`), not the bias after deferred kernel flush.

For **TPS eval**, set ``bias.pace: 1`` (deposit every MC step). Primary FES is written as
``opes_fes_*.npz`` via ``fes_state_grid_2d`` when using the torch engine (not histogram/GPR on terminal samples).

## When to use which

| Method | Data | Best for |
|--------|------|----------|
| FES from state | Checkpoint kernels | Quick landscape vs current OPES target |
| FES from reweighting | COLVAR + σ | Closer to equilibrium FES along CVs |

Explore-mode campaigns (`opes.mode: explore`) must **not** use `F ≈ −V/(γ−1)` (convergence-only identity).

### Shared explore deposit weighting

`bias.params.deposit_weight_mode` selects how shared OPES heights are set at
deposit time:

- **`vanilla`** — unit height, `kde_norm = counter` (default; unchanged behaviour).
- **`path_weight`** — height \(\propto \exp(\log W_r)\) from the depositing path.
- **`mbar_live`** — height from rolling MBAR optimal weights; falls back to
  `path_weight` until the readiness gate passes.

`local_explore: true` cells always use `vanilla` (per-replica banks).

Dual checkpoint outputs: `study.fes.estimators: [per_replica, mbar]` writes both
`all_replicas_*_reweight_fes.json` and `*_mbar.json`. See
[`score_tempering_reweighting.md`](score_tempering_reweighting.md) §5 for
comparison study design.

## Sync budget

Hot paths avoid per-sample `.item()` loops. Allowed GPU→CPU sync: checkpoint/COLVAR flush, degenerate guards, plotting.

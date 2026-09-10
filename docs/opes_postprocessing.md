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

## OneOPES pooled estimators (eval)

For tempered MW / path-tempering cells the sample log-factor is
\(\log W + a_r\,\beta V\). How those weights are pooled is named explicitly
(`resolve_pooling_policy` in `oneopes_fes.py`):

| Label | Formula / rule | Valid when |
|-------|----------------|------------|
| **OPES SNIS** (`opes_global` / `opes_r0`) | Global self-normalization, or r0-only SNIS | Shared Explore → `opes_global`. `bias_sharing: per_group` → `opes_r0` (independent of `preset`). |
| **ITRE–Girsanov** | \(\exp(\beta[V(s,t)-c(t)])\times W_r\) | Explore still depositing. \(c(t)\) is one offset per Explore-sharing group (Giberti et al., *JCTC* 2020). Does not replace MBAR. |
| **MBAR** | Multistate mixture on \((E,L,Q,D)\) | Path statistics present and `mbar_overlap_min` adequate. Rigorous cross-rung reference. |
| **STATE kernels** | Live OPES bank (`FES_from_State`): deposited \(c_i\), \(\sigma_i\), live heights; \(F/k_BT=-s_f\log(\hat P/\max\hat P)\) | Primary kernel FES. Explore uses \(s_f=\gamma\); Metad / convergence uses \(s_f=1\). Journal height rules remain a diagnostic reconstruct, not the four-panel STATE tile. |
| **OPES-Expanded score-PT** | \(v(\mathbf X)/k_BT+\log W_r(\mathbf X)\), analytic \(v\) replayed from checkpointed \(\Delta F\) | `bias.method: opes_expanded_score_pt`. No kernel bank — replays `expanded_journal.jsonl` via `deposit_journal.write_expanded_pt_reweight_fes` (log-weights from `expanded_pt_reference_log_weights`), not `FES_from_State`. |
| **Paper composite (local + \(V_{\mathrm{mt}}\))** | \(a_r\beta V_{\mathrm{kernel}}+ \beta V_{\mathrm{mt}}(-\log W_r)+\log W_r\) | `bias.method: opes_composite` with `bias_sharing: per_group`. Paper headline: replica-0 explore-only. Full composite: `write_composite_reweight_fes` + `multithermal_journal.jsonl`. Sample SNIS/MBAR via `write_pooled_reweight_fes`. STATE replay: `journal_kernel_fes_2d`. Script: `scripts/replay_composite_fes_from_checkpoint.py`. |
| **equal-rung legacy** | Per-rung `logsumexp` to unit mass | Diagnostic only. Not a statistically valid pooled estimator. |

Burn-in for SNIS is by each rung's own MC time. ITRE is the method that lets
you **keep** the Explore transient once \(c(t)\) is solved; after
`update_until` freezes \(V\), ITRE buys almost nothing. On runs that never
set `fes.bias_epoch_stride`, ITRE is reconstructed from surviving generation
checkpoints and must be labeled a coarse-epoch estimate.

Grand-panel regeneration: `scripts/plot_oneopes_grand_fes_panels.py`.
Replica-0 ITRE vs direct OPES: `scripts/compare_itre_r0_fes.py`.
See also [`score_tempering_reweighting.md`](score_tempering_reweighting.md) §9
and, for the OPES-Expanded score-PT bias, §10.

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

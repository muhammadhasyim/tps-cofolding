# Replica-exchange continuation-equivalent checkpointing

This document describes the checkpoint contract for replica-exchange TPS
campaigns. A valid published checkpoint is **continuation-equivalent**: resuming
with the same software stack, hardware topology, and campaign physics reproduces
the same future stochastic trajectory as an uninterrupted run.

## Checkpoint boundary

Checkpoints are written only at **safe outer-round boundaries**, after:

1. Every replica has completed shooting for round `t`
2. All bias commits for that round have finished
3. The exchange sweep (if scheduled) and parity increment completed
4. Replica-0 history collection (if scheduled) completed

Work after the last published boundary is intentionally discarded on interrupt;
the runner rolls back to the newest valid generation.

## Layout

```text
<output>/checkpoints/
  LATEST
  .staging-<generation>/
  step_{completed_round:012d}-{generation}/
    manifest.json
    rank_000/state.pt
    rank_000/hooks.json   # optional
    plumed/<session-id>/<action>.state   # when PLUMED STATE is published
  step_{completed_round:012d}/structures/   # structure dump, not pruned by keep_last
    all_walkers.npz      # coords, replica_idx, walker_idx, mc_step, score_scale,
                         # noise_scale, beta_scale, log_path_weight
    r{group:03d}_w{walker:03d}.cif   # formats: [mmcif]; mmcif_walkers caps the count
```

- `manifest.json` — schema version 1, compatibility fingerprint, file hashes
- `state.pt` — CPU tensors and primitives only (`torch.load(..., weights_only=True)`)
  - Torch bias graph (`bias_graph`), RNG snapshot (`rng`), optional `plumed` session
    descriptors, optional `evaluator_caches` for OpenMM energy backends
- `LATEST` — atomic pointer to the newest valid generation directory
- Each stored path carries, per step, the statistics its weight at any rung
  needs (`step_eps_quadratic`, `step_score_linear`, `step_score_quadratic`,
  `step_noise_dof`), the base draw `step_eps`, the tilt direction and the rung
  it was drawn on (`step_tilt_dir`, `step_tilt_shift`, `step_noise_scale`), and
  the two free thermometers (`step_shell_quadratic`, `step_virial`).
- The compatibility fingerprint includes `tilt_placement`, `tempering_gate`
  and `tempering_direction`. A stochastic-Heun manifest without
  `tilt_placement` is read as `legacy_corrector`, so a run made before the
  placement was configurable cannot resume under the new one.

## Campaign configuration

```yaml
study:
  seed: 20260710
  checkpoint:
    enabled: true
    interval_rounds: 10000
    keep_last: 3
    resume: auto       # auto | required | never
    exact: true
```

CLI overrides (Typer and argparse study driver):

- `--seed`
- `--checkpoint-interval`
- `--checkpoint-keep-last`
- `--resume`
- `--resume-from`

`--n-rounds` is the **absolute target** round count. On resume the runner executes
`target - completed_round` additional rounds.

## Resume ordering

1. Discover and validate manifest + compatibility fingerprint
2. `seed_all(rank_seed)` for deterministic construction only
3. Rebuild kernel, CV callbacks, and bias graph shell
4. Restore Torch bias tensors and evaluator caches from `state.pt`
5. Native PLUMED restart (or bounded replay for early `OPES_EXPANDED`)
6. **Restore RNG last** before any new stochastic work

## Compatibility (hard errors)

Must match between checkpoint and runtime:

- Replica count/order, `kbt`, bias scales, multithermal temperatures
- Exchange interval, walker count, collection cadence
- CV names/order, bias engine, PACE, shared-inner alias graph
- Master seed, MPI world size, device mapping
- PLUMED plugin topology for `WALKERS_MPI` campaigns

Allowed differences: output paths, checkpoint interval/retention, FES grid presentation.

## MPI publish (world_size > 1)

- Rank 0 broadcasts a shared `generation_id`; all ranks stage under
  `.staging-<generation_id>/`
- Each rank writes `rank_XXX/state.pt` (and optional hooks); rank 0 archives
  PLUMED STATE artifacts when present
- `MPI.Allgather` merges per-rank file descriptors; rank 0 writes the full
  manifest and atomically publishes the generation
- Non-zero ranks barrier and discard their staging directories after publish
- `WALKERS_MPI` study mode uses one shared `--output` directory (not per-rank
  subdirectories); pass `rank` / `world_size` into the study driver

## Exact continuation (`exact: true`)

When enabled, the study driver calls `configure_exact_runtime(strict=True)` before
sampling and records backend flags in the RNG snapshot. Checkpoint save synchronizes
used CUDA devices before capture.

## PLUMED notes

- `STATE_WFILE` is flushed on **normal commit** via `request_state_dump(step)`
- Omit positive `STATE_WSTRIDE` (checkpoint-only mode)
- `WALKERS_MPI`: local communicator `MPI.COMM_SELF`, multi-sim `MPI.COMM_WORLD`
- Walker 0 owns the shared STATE path; all ranks write Python/RNG shards
- Finalize each unique PLUMED session once in a `finally` block

## Signals

- `SIGUSR1` — checkpoint at next safe boundary, then continue
- `SIGTERM` / `SIGINT` — checkpoint at next boundary, then exit (status 130)

Handlers only set flags; MPI campaigns combine flags with all-reduce at round boundaries.

## Corruption recovery

If `LATEST` is corrupt, scan immutable `step_*` generations by `completed_round` and
use the newest fully valid manifest. Staging directories without a manifest are never
resumable.

## Operational commands

```bash
# Fresh long run with explicit seed and checkpoints every 10k rounds
pixi run study replica-exchange \
  --yaml data/campaigns/studies/oneopes_alanine_cv_tempering.yaml \
  --output outputs/oneopes_cv_tempering \
  --n-rounds 1000000 \
  --seed 20260710 \
  --checkpoint-interval 10000

# Resume (auto discovers LATEST)
pixi run study replica-exchange \
  --yaml data/campaigns/studies/oneopes_alanine_cv_tempering.yaml \
  --output outputs/oneopes_cv_tempering \
  --n-rounds 1000000 \
  --seed 20260710 \
  --resume required
```

## Testing

Focused suites:

- `tests/test_rng_state.py`, `tests/test_rng_state_cuda.py`
- `tests/test_bias_checkpoint_graph.py`
- `tests/test_oneopes_resume_state.py`
- `tests/test_oneopes_checkpoint_manager.py`
- `tests/test_oneopes_checkpoint_equivalence.py` (Torch explore/CV-tempering splits,
  evaluator cache payload, FES inputs)
- `tests/test_plumed_checkpoint_replay.py` (commit contract + replay helper)
- `tests/test_openmm_cache_checkpoint.py`
- PLUMED-marked: `tests/test_plumed_md_contract.py`, `tests/test_plumed_mpi_walkers.py`

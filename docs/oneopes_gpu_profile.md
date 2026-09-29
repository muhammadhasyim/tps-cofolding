# OneOPES round GPU profile

Where the 18-26 s cryptic round goes, how to re-measure it, and what each phase
of the round-time work is expected to move. Companion to
[`oneopes_throughput.md`](oneopes_throughput.md), which explains why a *round*
is not a *sample*; this file is about the wall clock of one round.

## The cell under test

The reference workload is the cryptic 58-rung stochastic-Heun cell that
[`resume_occ_only_local_wrap.sh`](../scripts/resume_occ_only_local_wrap.sh)
puts on GPU 0 (the same wrap puts a 139-rung mek1 cell on GPU 1):

| Knob | Value | Where |
|------|-------|-------|
| Rungs (`R`) | 58 | `oneopes_cryptic_stochastic_heun_dense_regrow_path_weight.yaml` |
| SDE steps (`L`) | 32 | `rollout.n_sde_steps` |
| Integrator | `stochastic_heun` | 2 NFE/step except the last |
| Compile | `reduce-overhead` | `system.boltz_compile` |
| Shoot batch | 58 | `TPS_CROSS_REPLICA_SHOOT_BATCH` |
| Checkpoint | every 200 rounds | `CHECKPOINT_INTERVAL` |

A suffix shoot from index `k` regenerates `L - k` steps, so the denoiser work per
round is roughly `58 x (L - k) x 2` row-evaluations, about `58 x 16 x 2 ~ 1.9k`
at the mean shoot index.

## Re-measuring

```bash
# Phase split for a live study: cheap enough to leave on.
TPS_PHASE_TIMING=1 TPS_PHASE_TIMING_PATH=logs/phase_timing.jsonl \
  bash scripts/resume_occ_only_local_wrap.sh

# Full kernel attribution: 3 warmup + 5 measured rounds under torch.profiler.
CUDA_VISIBLE_DEVICES=1 TPS_CROSS_REPLICA_SHOOT_BATCH=58 \
  pixi run python scripts/bench_oneopes_round.py \
    --yaml data/campaigns/studies/oneopes_cryptic_stochastic_heun_dense_regrow_path_weight.yaml \
    --rounds 5 --warmup 3 --report-dir outputs/profile/cryptic_round

# Does compile actually give us graphs, and does anything break them?
pixi run python scripts/probe_compile_graphs.py --synthetic
CUDA_VISIBLE_DEVICES=1 pixi run python scripts/probe_compile_graphs.py \
  --yaml data/campaigns/studies/oneopes_cryptic_stochastic_heun_dense.yaml --rounds 3
```

`bench_oneopes_round.py` writes `summary.json` (wall vs device ms per round,
launch-gap total, kernels per round, top-30 kernels), `kernels.csv`,
`phase_timing.jsonl`, and a chrome trace. The phase timers are inert unless
`TPS_PHASE_TIMING` is set, so leaving the instrumentation in the tree costs a
production run one boolean check per stage.

### Reading the numbers

- **`device_ms_per_round`** is summed self device time over every kernel. It is
  what the GPU was busy for.
- **`launch_gap_ms_per_round`** is `wall - device`. It is Python, host syncs, and
  kernel-launch latency. A large value means the round is launch-bound, and
  making individual kernels faster will not help.
- **`deposit` is nested inside `shoot`.** The round totals exclude it so the
  phases sum to the round; the per-phase row still reports it.

## What the probes have established

### CUDA graphs do engage, and every batch shape costs a capture

`triton.cudagraphs` reads `False` as a global default, which looks like graphs
are off. It is a false negative: `torch.compile(mode="reduce-overhead")` enables
graphs for its own compile without touching the global. Reading the live
cudagraph-tree manager instead
([`compile_diagnostics.cudagraphs_recorded`](../src/tps_cofolding/backends/boltz/compile_diagnostics.py))
shows graphs are captured on this path.

The consequence is the important part. Running the shoot at batch 58 and then a
regrow pair at batch 2 produces:

```
Recompiling function forward
  triggered by the following guard failure(s):
  - 0/0: tensor 'x' size mismatch at index 0. expected 58, actual 2
```

one Dynamo recompile plus a second graph capture. Each distinct batch shape the
round presents to the denoiser is paid for once in compile time and then keeps
its own graph. This is the concrete cost of the batch-2 regrow rollout sitting
next to the batch-58 shoot, and it is one of the reasons Phase 3 folds regrow
into the batched path.

### Only the denoiser is compiled, so the step loop cannot break its graph

The compile boundary is `preconditioned_network_forward` alone
([`gpu_core.py`](../src/tps_cofolding/backends/boltz/gpu_core.py)). The three
step-loop constructs that look like recompile triggers all sit *outside* it:

| Suspect | Verdict |
|---------|---------|
| `guide_fn` Python callback in `generate_segment` | Outside the compiled region. It produces `extra_shift` before the step; it cannot break the denoiser graph. |
| `isinstance(c, torch.Tensor)` tempering branch | Outside. Python branching in the integrator, not in the traced function. |
| `.cpu().item()` in `_stat_payload` | Outside. Costs a device sync that stalls launch-ahead, not a recompile. That is the 1.5 problem, not this one. |
| Varying input batch size | **Real.** Each distinct size is a fresh Dynamo capture. |

The batch size is the one that matters, and it matters more than a slow start
suggests: `cache_size_limit` is finite, and a frame that exceeds it falls back
to eager permanently. `BoltzSamplerCore` now hints the coordinate batch
dimension dynamic before each compiled call, so every size shares one compile.
Replaying the batch pattern of a round (`58, 2, 58, 4, 58, ...`) takes three
captures statically and exactly one with the hint;
`tests/test_denoiser_compile_stability.py` asserts that.

### Init seeding and pad-to-max were the two-hour stall, not compile warmup

On gl005 (2026-08-26), the completed MEK1 `mw_shoot_exchange` local A/B run timed
init separately from production using the gen-0 checkpoint mtime:

| Window | Wall time |
|--------|-----------|
| Process start → gen-0 checkpoint (148 serial `generate_path(batch=1)` + pad) | **118 min** |
| 100 MC rounds (`phase_timing.jsonl` sum) | **42 min** |

Each padded batch-1 call cost the same as a real batch-148 rollout (~48 s device
for round 1 reshuffle). `init_oneopes_state` now batches eligible ladders in one
cross-replica `generate_path` (see `_seed_initial_paths` in
[`replica_exchange.py`](../src/tps_cofolding/evaluation/tps/replica_exchange.py)),
and logs `"OneOPES: seeding N initial paths (batched cross-replica|serial per-slot)"`
plus elapsed seconds so a slow init is visible in the study log.

`TPS_COMPILE_BATCH_PAD=R` still collapses Dynamo shapes, but padding every call
to the full ladder width made batch-1 init and small regrow chunks pay for
148-row rollouts. `BoltzSamplerCore` now buckets pad targets (default four halving
steps up to `R`, env `TPS_COMPILE_BATCH_BUCKETS`): for `pad=148` the ladder is
`(19, 37, 74, 148)`. Regrow chunks of 48/48/42 bucket to 74 instead of 148
(~2× regrow savings). Pair with `regrow_pair_batch` wide enough to fit one
staggered sweep when possible.

### Per-round host syncs are O(1), and there is a test holding them there

The batched shoot reads back Metropolis results with two `.tolist()` calls for
the whole ladder, and the exchange sweep reads two for all pairs. Those sites are
tagged with `record_host_read`, and
`tests/test_phase_timing.py::test_per_round_host_reads_do_not_scale_with_replica_count`
runs a 4-replica and a 16-replica round and asserts the counts match. Any change
that reintroduces a per-replica or per-pair sync fails that test.

### OF3p: compile is numerically clean, bf16 is not, and neither is fast here

The same two levers ported to the OF3p denoiser
([`denoiser_accel.py`](../src/tps_cofolding/backends/of3p/denoiser_accel.py))
behave nothing like they do on Boltz.
`scripts/validate_of3p_accel_parity.py` A/Bs one real trunk across eager fp32,
compiled fp32 and compiled bf16 on identical inputs. It reports the error in the
*score* `s = (D(x) - x) / sigma^2` rather than in `D`, and sweeps sigmas across
the whole schedule, because OF3p spans 12.9 log units and the `1/sigma^2`
prefactor turns a fixed relative denoiser error into a growing drift error.

PF0708 (461 residues, 3460 atoms), batch 2, 200 steps, 3 recycles, one L40S,
`reduce-overhead`, 6 log-uniform sigmas
(`outputs/profile/of3p_accel/pf0708_b2_sigma_sweep.json`):

| sigma | compiled fp32 score err | compiled bf16 score err |
|-------|------------------------|-------------------------|
| 2560 | 2.9e-09 | 6.3e-05 |
| 205 | 3.8e-08 | 7.7e-04 |
| 15.6 | 2.4e-07 | 4.6e-03 |
| 1.22 | 4.9e-06 | **8.6e-02** |
| 0.099 | 3.6e-06 | 5.2e-02 |
| 0.0077 | 2.7e-06 | 4.0e-02 |

Compiled fp32 is numerically invisible (worst 4.9e-06, CUDA graphs engaged:
`cudagraphs_recorded` 2, delta 1 across the arm). **bf16 is rejected**: 8.6% on
the drift at sigma 1.2 is more than 4x the 2% budget, and no FES agreement test
is needed to reject a lever that already fails the cheaper upstream gate. Note
what a single-sigma probe would have concluded — at the schedule head bf16 reads
6.3e-05 and passes. The error peaks in the mid-sigma band where the denoiser
correction is still large *and* `1/sigma^2` has grown, then recedes once `D(x)`
approaches `x`. Sweeping the schedule is the whole point of the probe.

Speed on this node is **not measurable**: the local L40S runs a co-tenant
keep-alive job that saturates the SMs, and the eager arm read 223 ms/call in one
process and a dead-flat 107 ms/call (six sigmas, spread < 0.7 ms) in the next.
Within a single process, compiled fp32 costs 173 ms/call against eager's 107 ms —
a 1.6x *slowdown*, which is plausible on its face: at ~107 ms/call the denoiser
is compute-bound, so there is no launch overhead for CUDA graphs to recover and
the static-input copies are pure cost. Boltz's compile win came from a far
cheaper per-call kernel where overhead dominated. Treat the ratio as
directional only and re-measure through Slurm on an uncontended GPU before
enabling compile for OF3p cells; the config defaults to off.

### OF3p: the per-walker pair recompute was the cost, not the step count

In production the OF3p cells ran at ~35 ms per walker per denoiser call against
~3 ms for Boltz-2 (both 200 steps, both GPUs at 100%). The cause was the call
layout, not the network. `trunk.py` expanded the trunk tensors and the batch
features to every walker, so OpenFold3's `DiffusionConditioning` materialised a
`[1, m, N, N, 267]` concatenation and ran LayerNorm, a linear and two SwiGLU
transitions over it, and each of the 24 token blocks and 3 + 3 atom blocks
re-projected its pair bias, `m` times per call on every step. All of it depends
only on the trunk. OpenFold3's own sampler keeps these at sample width 1, and
Boltz-2 computes the equivalent once per trunk (`model.diffusion_conditioning`).

Three levers fix it (`backends/of3p/trunk.py`, `denoiser_accel.py`,
`diffusion_cache.py`):

* **width 1**: batch features and trunk conditioning stay at sample width 1;
  only `xl_noisy` carries the walkers, and a shared sigma is passed as `(1, 1)`;
* **per-trunk cache** (`system.of3p_cache_conditioning`, default on): the
  conditioned pair representation, every block's pair and mask bias, the atom
  conditioning `cl` and the blocked AdaLN inputs are built once per trunk in
  full float32 with OpenFold3's own layer methods and reused; only the
  `t`/`x`-dependent half of `DiffusionModule.forward` runs per call;
* **TF32** (`system.of3p_matmul_precision: high`), scoped to the denoiser call
  so the trunk, CVs and bias stay on full float32.

`scripts/validate_of3p_accel_parity.py` A/Bs every arm against the pre-fix
layout (`legacy_wide_fp32`, eager) on one trunk. PF0708, 32 walkers per call,
6 log-uniform sigmas, one H200
(`outputs/profile/of3p_accel/pf0708_b32_cache_tf32.json`):

| arm | ms/call | vs legacy | peak alloc | max score err | walker-alone err |
|-----|--------:|----------:|-----------:|--------------:|-----------------:|
| legacy_wide_fp32 (reference) | 802.7 | 1.0x | 30.9 GiB | -- | -- |
| width1_fp32 | 226.5 | 3.5x | 3.5 GiB | 7.0e-06 | 2.2e-06 |
| cached_fp32 | 207.1 | 3.9x | 3.2 GiB | 6.9e-06 | 2.3e-06 |
| cached_tf32 | 101.3 | 7.9x | 3.2 GiB | 4.9e-03 | 1.1e-03 |
| compiled_cached_fp32 | 163.9 | 4.9x | 2.7 GiB | 7.1e-06 | see below |
| compiled_cached_tf32 | 60.1 | 13.4x | 2.8 GiB | 5.0e-03 | see below |

The exact levers (width 1, cache, compile) stay at float32 rounding. TF32's
worst score error is 4.9e-03 at sigma 1.2, the same mid-sigma band where bf16
reached 8.6e-02; that is inside the 2% drift budget bf16 failed.
"Walker-alone err" is walker 0 denoised alone versus inside the 32-walker call:
float32 is batch-invariant to ~2e-06, TF32 to ~1e-03 (GEMM shape changes TF32
rounding). iid and TPS cells share one system block and one `denoise_net`, so
they run identical numerics; they differ only in how walkers are batched, which
under TF32 moves a walker's denoised output at the 1e-03 level.

The first run's compiled "walker-alone" figures were a probe artefact (the
probe held a CUDA-graph output across the next replay); the probe now clones.

The same probe on an A100 (`a100_chemistry`, 32 walkers per call):

| target | legacy ms/call | compiled_cached_tf32 ms/call | speedup | max score err (fp32 / tf32) |
|--------|---------------:|-----------------------------:|--------:|----------------------------:|
| PF0708 (3460 atoms) | 1527.0 | 130.8 | 11.7x | 6.8e-06 / 4.9e-03 |
| mdfA (2947 atoms) | 1166.7 | 113.3 | 10.3x | 8.4e-06 / 5.0e-03 |

### OF3p pCN fell back to per-replica shooting

With `pcn_prob: 1.0` every OF3p round logged "pCN requested but path lacks
step_eps; falling back to shoot": the generic score-tempering kernel
(`evaluation/tps/reverse_sde_kernel.py`) drew its Brownian increments inline
and stored none, so `_advance_shoot_stage` could not take the batched pCN path
(it needs `step_eps` on every replica) and dropped to `tps_step`, one replica
at a time, each shooting fresh noise rather than refreshing the old. A
148-slot PF0708 composite round took ~280 s on an A100 that way.

The kernel now stores each increment `eta_j ~ N(0, h_j I)` as `step_eps` (with
`step_noise_var = h_j`), which is rung-independent since `score_scale` only
moves the mean, and replays `step_eps_override` through the same integrator.
`LayoutRemappingKernel` permutes the stored increments with the trajectory and
un-permutes overrides. `tests/test_reverse_sde_kernel_pcn.py` pins exact
replay, rung independence, and that a pCN round issues one batched
`generate_suffix` with overrides and no fallback.

Real rounds after both fixes (`scripts/sweep_of3p_shoot_batch.py`, PF0708
composite_metad, 148 slots, pure pCN with EDM shooting points, compiled +
cached + TF32, one L40S; `outputs/profile/of3p_pf0708_cached_tf32_pcn`):

| walkers per call | s/round | peak alloc | peak reserved |
|-----------------:|--------:|-----------:|--------------:|
| 32 | 89.1 | 8.6 GiB | 13.7 GiB |
| 74 | 83.9 | 13.0 GiB | 19.9 GiB |
| 148 | 83.3 | 24.2 GiB | 30.9 GiB |

Every round was a batched pCN move. The denoiser is compute-bound already at
32 walkers, so the call width barely matters; 148 fits a 46 GiB L40S, which is
why `ABLATION_VRAM_MAX_WALKERS["of3p"]` is now 148 and each OF3p cell shoots in
one call. An unbiased (iid) PF0708 round regenerates all 119 walkers over 200
steps in ~230 s on the same GPU.

The 30.9 GiB peak was the m-fold pair tensor, which is what capped OF3p at 32
walkers per call; with the cache a 32-walker call allocates under 3 GiB.

Note: an empty Triton cache must rebuild Triton's C launcher stubs, which
include `cuda.h`, and the pixi envs ship no CUDA headers. OpenFold3 calls
Triton kernels directly (Boltz only runs Inductor kernels), so OF3p jobs need
`C_INCLUDE_PATH=/usr/local/cuda/include`; `scripts/slurm/lib/pixi_env.sh`
exports it when the node has the toolkit.

## Cost model

Attribution to fill in from `kernels.csv` on the target machine; the categories
are the ones the top-30 table separates into.

| Bucket | What it is | Expected lever |
|--------|-----------|----------------|
| GEMM | Boltz trunk and diffusion linear layers | bf16 tensor cores (Phase 4) |
| Attention | QK^T, softmax, AV in the atom/token attention stack | bf16 for QK^T and AV, fp32 softmax (Phase 4) |
| Elementwise | EDM update, masking, centring, tempering statistics | fusion; dropping dead per-step storage (Phase 1.4) |
| Launch gaps | Python between kernels, host syncs, graph replays | one batch shape per round (Phase 1.1-1.3, Phase 3) |
| Idle | Checkpoint stall, FES writes, CV dumps | async checkpoint thread (Phase 3) |

The checkpoint stall is measurable without the profiler: it is the `checkpoint`
phase in `phase_timing.jsonl`, and at a 200-round interval it amortises to a few
percent of round time at 100% GPU idle.

## Phase ledger

Every number in this table comes from a SLURM cell. Local wall-clock next to
the gl053 burners is not a measurement. MW cells write
`outputs/class_ladder_mw_r0x10_pace100_occ_only_n50k/<sys>/mw_r0x10/phase_timing.jsonl`
when submitted via `submit_class_ladder_mw.sh`.

| Phase | Change | wall ms/round | device ms/round | gap ms/round | Notes |
|-------|--------|---------------|-----------------|--------------|-------|
| 0 | baseline (serial reshuffle, fp32, einsum attn) | ~75000 | | | live mek1 MW, 2026-08-25, L40S, B=148. Confirm shoot/reshuffle split from `move` in jsonl |
| 1 | batched reshuffle (`generate_path` at B=R) | | | | correctness: `tests/test_batched_reshuffle.py`. Expected ~2x mean |
| 2 | `boltz_inference_dtype: bfloat16` | | | | ships on FES + ESS/n parity vs fp32 (chignolin/cryptic) |
| 3 | SDPA token attention | | | | allclose vs einsum: `tests/test_attention_pair_bias_sdpa.py` |
| 4 | static pad + cached kwargs + prealloc traj | | | | `TPS_COMPILE_BATCH_PAD`; expected 1.2-1.4x |
| 5 | 4-GPU `TPS_DDP_SHOOT` (decision) | | | | remaining gap to ~3 s/round; see below |

## Gate-sweep knobs (PF0708 / gl054)

The OF3p sizing sweep is launch-bound at small `TPS_CROSS_REPLICA_SHOOT_BATCH`.
Use these defaults unless a measurement says otherwise:

| Knob | Sizing sweep | Production / confirm |
|------|----------------|----------------------|
| `--no-profiler` | on | on (phase timers only) |
| `--rounds` / `--warmup` | 2 / 1 | 5 / 3 on the winning batch |
| `--collect-replica0-interval` | 10 | science cadence |
| `--structure-dump-interval` | past last round | campaign YAML |
| `TPS_ASYNC_CHECKPOINT` | 1 | 1 |
| `TPS_CROSS_REPLICA_SHOOT_BATCH` | 8→148 ladder | `R` (148) once VRAM fits |
| `TPS_COMPILE_BATCH_PAD` / `BUCKETS` | unset in eager | 148 / 4 only if compiled |
| `TPS_OF3P_COMPILE` | `0` (eager) | enable only if `launch_gap_ms/round > 30%` of wall |
| `TPS_STREAM_PREFETCH` | 1 | 1 (chunk prep + collect CV overlap) |
| `TPS_DDP_SHOOT` | off | 2-GPU wrap via `scripts/run_of3p_ddp_bench.sh` |

A/B compile policy for OF3p: compiled fp32 is numerically clean but was
**slower** than eager on an L40S when the denoiser is already compute-bound
(173 ms vs 107 ms/call). Default gate cells stay eager. Re-measure on an
uncontended GPU before flipping `boltz_compile` on for production.

`--in-process` reuses one loaded trunk across batch sizes. A CUDA OOM candidate
falls back to an isolated subprocess so the next size still has a clean
allocator. Wrap jobs need **128G** (`scripts/slurm/run_local_gate_wrap.slurm`);
the 64G cgroup killed batch-8 teardown after the rounds themselves finished.

Compare two `phase_timing.jsonl` files with
`scripts/compare_phase_timing.py` (exit 1 on a >10% shoot-wall regression).

### gl054 2-GPU DDP

DDP shutdown: rank 0 must call `finalize_distributed()` after FES/summary so
the worker `barrier()` is not a hang. Tube/reshuffle rounds broadcast
`suffix_ddp_active(False)` so workers skip NCCL collectives.

On the wrap node, stop gpu-burn on GPU 1 (the watchdog already yields to a
science PID) and run:

```bash
bash scripts/run_of3p_ddp_bench.sh
```

Expect ~1.5–1.8× shoot speedup, not 2×: rank 0 still serialises exchange,
deposit, and collect. Compare `outputs/profile/of3p_pf0708_ddp2/phase_timing.jsonl`
against the 1-GPU cell of the same batch.

| Phase | Change | wall ms/round | device ms/round | gap ms/round | Notes |
|-------|--------|---------------|-----------------|--------------|-------|
| local-p0 | profiler-free bench + 2+1 sizing | | | | `outputs/profile/of3p_pf0708/`; gl054 wrap 128G |
| local-p1 | in-process sweep + eager default | | | | one trunk load; compile off unless gap >30% |
| local-p3 | `TPS_STREAM_PREFETCH` chunk prep | | | | side-stream slice while previous chunk runs |
| local-p4 | 2-GPU `TPS_DDP_SHOOT` | | | | `scripts/run_of3p_ddp_bench.sh`; target ≥35% shoot drop |

## Phase 5: DDP row-sharding

Phases 1-4 are expected to land around 9-14 s/round on one L40S. The 0.1 s/step
target at B=148 and L=32 is 3.2 s/round and needs ~1200 row-NFE/s. That last
factor is not a single-GPU lever.

`src/tps_cofolding/evaluation/tps/distributed_shoot.py` already shards shoot
rows across ranks (`replica_shard_indices`) when `WORLD_SIZE > 1` and
`TPS_DDP_SHOOT` is unset-or-true. Running each MW cell with `--gres=gpu:4`
divides 148 rows four ways and should put the round near 2.5-4 s.

Do not flip this on while `QOSMaxGRESPerUser` is binding on `l40s_public` and
`a100_chemistry`. Measure Phases 1-4 on the existing 1-GPU cells first. If the
ledger is still above ~8 s/round after those land, submit one 4-GPU mek1 cell
and compare `phase_timing.jsonl` before expanding.

## Tube + staggered regrow ledger

Local tube+regrow tests write `outputs/oneopes/<sys>_tube_regrow_test/phase_timing.jsonl`
when launched via `scripts/run_tube_regrow_local.sh` (`TPS_PHASE_TIMING=1` by default).
SLURM cells write `outputs/tube_regrow_bf16_pad/<sys>/phase_timing.jsonl` via
`scripts/slurm/submit_tube_regrow_test.sh` (job prefix `shtr_*`).
Split `phases.shoot` (tube suffix) vs `phases.regrow` (staggered guided regrow chunks).

| Phase | Change | wall ms/round | shoot ms/round | regrow ms/round | Notes |
|-------|--------|---------------|----------------|-----------------|-------|
| 0 | fp32, no compile pad, sequential tube | ~74000 | | | mek1 tube+regrow, 2026-08-25, L40S, R=139, pair_batch=24 |
| 1 | bf16 + `TPS_COMPILE_BATCH_PAD=R` + persistent Inductor/Triton cache | | | | via `run_tube_regrow_local.sh`; target ~25-35 s/round |

# OneOPES round throughput vs Boltz i.i.d. sampling

## Round ≠ sample

Comparing **OneOPES MC rounds** to **i.i.d. Boltz samples** understates OneOPES GPU
work and overstates the apparent slowdown.

| Unit | Meaning (alanine CV-tempering, 8 replicas) |
|------|--------------------------------------------|
| i.i.d. sample | One full ~32-step Boltz structure (often batched, e.g. `batch_size=4`) |
| OneOPES round | **8 serial TPS shoots** + Metropolis/OPES (+ exchange every 10 rounds) |

A fairer metric is **GPU proposals per second** (shoots/s vs samples/s). Suffix
shooting regenerates only steps `k..L` (~half the ladder on average), so shoot
throughput can exceed full-sample throughput even when **rounds/s ≪ samples/s**.

## Why rounds are serial batch-1 today

In `advance_oneopes_round` ([`replica_exchange.py`](../src/tps_cofolding/evaluation/tps/replica_exchange.py)):

1. Loop over replicas and call `tps_step` once each (`n_walkers=1` → multiplicity 1).
2. Each step: pick shoot index `k`, `generate_suffix`, host syncs (CV, Metropolis,
   OPES `update`), path splice.
3. No cross-replica stacking into one `generate_suffix` call (until the batched
   path below).

i.i.d. sampling ([`sample_alanine_boltz_iid.py`](../scripts/sample_alanine_boltz_iid.py))
issues one `model(..., diffusion_samples=B)` forward with almost no host work
between GPU calls.

```text
IID one batch:     one model forward → B full paths
OneOPES one round: replica0 shoot → … → replica7 shoot → OPES ×8 → (exchange)
```

## Optimizations in this codebase

1. **Batched cross-replica shoots** — when `n_walkers=1`, no energy/multithermal/aux
   biases, and `reshuffle_prob=0` for the move: stack all replica frames at a
   **shared** shoot index `k` and call `generate_suffix` once with batch = R.
2. **`n_walkers>1`** — batches walkers *within* a replica (`run_tps_walkers`);
   still loops replicas unless combined with (1). Changes the compatibility
   fingerprint (resume-incompatible with `n_walkers=1` checkpoints).
3. **`system.boltz_compile: true`** — compile the Boltz denoiser for faster steps.
4. **CPU budget** — `_effective_cpu_budget` uses `Cpus_allowed_list` / cgroup
   cpuset (not `/proc/self/cpuset` path). Prefer SLURM `--cpus-per-task` ≥
   `n_replicas × n_walkers`.
5. **Host syncs** — skip clash-count D2H in `tps_step` when `step_diag` is unused.

## Launch knobs (alanine cuda:1)

```bash
# Resume-safe (keep n_walkers=1 matching existing checkpoints)
RESUME=auto bash scripts/run_alanine_1m_cuda1.sh

# Fresh run with more walker batching (new output dir / RESUME=never)
N_WALKERS=4 RESUME=never OUTPUT=outputs/oneopes/alanine_1m_cuda1_w4 \
  bash scripts/run_alanine_1m_cuda1.sh
```

See also [`oneopes_checkpointing.md`](oneopes_checkpointing.md) for resume /
fingerprint rules.

## Mixture round schedule keys

The following `study:` keys control the round-move schedule introduced for
reversible replica exchange:

| Key | Values | Default | Purpose |
|-----|--------|---------|---------|
| `move_schedule` | `composed`, `mixture` | `composed` | `composed`: deterministic shoot-then-exchange. `mixture`: categorical draw per round (exchange *or* shoot). |
| `exchange_prob` | (0, 1) | 0.5 | Under `mixture`, probability of drawing an exchange move. Ignored under `composed`. |
| `deposit_timing` | `inline`, `end_of_round` | `inline` | `inline`: deposit immediately after each accepted shoot. `end_of_round`: batch deposit after all replicas advance (required for provably correct bias under `mixture`). |
| `allow_biased_terminal_reshoot` | bool | `false` | Opt-in to `terminal_reshoot_dgamma` which omits path-generation weight terms in the swap acceptance ratio (an approximation). |

### Budget rescale under `mixture`

Under `mixture`, only a fraction `1 - exchange_prob` of rounds perform a local
(shoot) move. To match the number of local moves a `composed` campaign achieves
in `N` rounds, scale the round budget by approximately `1 / (1 - exchange_prob)`.

For example, with `exchange_prob: 0.5`, double the round count relative to a
`composed` baseline targeting the same number of accepted proposals.

When `regrow_exchange` is configured, the `exchange_prob` mass is split evenly
between standard exchange and regrow exchange, so the effective exchange
fraction per type is `exchange_prob / 2`.

The startup log line reports the realized local-move and exchange fractions for
the configured schedule.

### `allow_biased_terminal_reshoot`

**Warning:** setting this key to `true` acknowledges that `terminal_reshoot_dgamma`
omits forward/reverse path-generation weight terms from the swap acceptance
ratio. Accepted swaps therefore violate detailed balance relative to the
product-of-path ensemble. Use only when the large-Δγ pair approximation is
acceptable for the scientific question (e.g., the OneOPES-like exploratory
campaigns where rate accuracy is not the objective).

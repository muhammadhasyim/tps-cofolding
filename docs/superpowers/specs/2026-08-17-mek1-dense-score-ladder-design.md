# MEK1 dense stochastic-Heun score ladder

**Date:** 2026-08-17
**Status:** Implemented

## Problem

The Route A MEK1 cell (10 rungs, γ = 1.0 → 0.65, `integrator: stochastic_heun`)
had 0 / 315 accepted swaps at round 70. That is the same early-time pattern as
the old v_eff-scaled Heun job. A follow-up local cell packed 48 rungs down to
γ = 0.45 on one GPU and was still at 0 / 2115 swaps at round 90.

The live dump from that hot48 cell stores `path_score_quadratic` of about
1.8e5 on the cold rung and 3e5 on the hot rungs. Adjacent score-tempering KL
is `0.5 (Δγ)^2 Q`. At 48-rung spacing (`Δγ = 0.55/47`) that is 12-20 nats, so
neighbour exchange is dead. Adding rungs without sizing them to Q does not
recover acceptance.

## Decision

Keep the corrected reverse-SDE Heun pathway and the prefix-measurable drift
tilt (`x + h v_eff + (γ-1) h v0 + ΔW`). Do not go back to scaling `v_eff`.

Size the score ladder from the measured Q:

- `adjacent_score_rung_kl(γ_i, γ_{i+1}, Q) = 0.5 (Δγ)^2 Q`
- `Δγ = sqrt(2 target_kl / Q)`
- default `Q = 3e5` (hot-end conservative), `target_kl = 1` nat, `γ_hot = 0.45`

That produces about 215 rungs from 1.0 to 0.45. Cross-replica shoots already
chunk at `TPS_CROSS_REPLICA_SHOOT_BATCH`. The local GPU that ran hot48 fitted
a batch of 48, so the default launch uses `SHOOT_BATCH=48` and walks the 215
rungs in chunks. Rung count is set by overlap, not by one-pass GPU occupancy.

## What landed

- `plan_score_ladder` / `adjacent_score_rung_kl` in
  `evaluation/tps/tempering_ladder.py`
- generator `scripts/generate_stochastic_heun_dense_yamls.py`
- campaign `data/campaigns/studies/oneopes_mek1_fzc_stochastic_heun_dense.yaml`
- launch `scripts/run_mek1_stochastic_heun_dense.sh`

## Success

Neighbour swap acceptance should leave the 0% floor in the first few hundred
rounds (target tens of percent once the bias is up). Hot-rung CVs should still
open the pocket without the chain explosion seen on chignolin below γ ~ 0.78.
MBAR is not the early readout; swap rate and live CV span are.

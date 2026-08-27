# Regrow exchange (guided and prefix)

**Date:** 2026-08-17
**Status:** Implementation

## Problem

Neighbour path swap is exact and dead at large Δγ. The Hastings piece
`0.5 (Δγ)² Q` with `Q ~ 3e5` is thousands of nats between r0 and a distant
hot rung. Dropping `Δlog W` and still keeping the hot trajectory on r0
breaks detailed balance: the path-weight cross term *is* the Hastings
ratio, and r0's target is `π_{γ=1}`, not `π_{γ_hot}`.

The move we want is different. Exchange information about **terminals**,
grow a **new** path on each side at **that replica's** γ, and Metropolis
with the weights of those new paths. Never evaluate `W_{γ=1}(Ω_hot)`.

## Closed decisions

1. Integrator stays `stochastic_heun`. `euler_sde` is not used.
2. Forward-noise import is not built. An imported terminal is clean
   (`σ ≈ 0`). Feeding it to `generate_suffix` as frame `k` is invalid.
   Manufacturing `x_k = x + σ_k ε` and then scoring the manufactured
   prefix under the dest reverse law needs `log P_a(u_{0:k})`. That costs
   `k` denoiser calls and is only invertible when the reverse map is
   Gaussian in `x_{m+1}` given `x_m`. Stochastic Heun evaluates the
   corrector at `x + h v0 + dW`, so `dW` is not recoverable in closed
   form. We stay in latent space instead.

## Latent state

A replica stores `ξ = (x_0, {dW_m})`. The integrator writes

```
x_{m+1} = μ_m + s_a d_m + dW_m
```

with `s_a = c_a² γ_a − 1` and residual `r_m = x_{m+1} − μ_m`. Per-step
stats `(E_m, L_m, Q_m, D_m)` plus the vector `dW_m` (`step_eps`) are
already on `TPSPath`. The slot law and target are

```
P_a(ξ) = ρ(x_0) Π_m N(r_m; s_a d_m, c_a² q_m I)
π_a(ξ) ∝ P_a(ξ) exp(−β V_a(t(ξ)))
```

Metropolis–Hastings is on `ξ`. The trajectory `Ω` is a deterministic
function of `ξ`, used only for `V(t)` and reactivity. The `ξ → Ω`
Jacobian is common to target and proposal and cancels. We never invert
the Heun step.

The new suffix (or the whole new path) is drawn from the dest reverse
kernel, so its density cancels against the proposal. It does **not**
enter the Hastings ratio. `W_γ` is `log P_1 / P_γ` at a *fixed* path; it
is not a substitute for that cancellation once the path itself is new.

Bias on freshly grown terminals is two one-sided differences, not the
OneOPES Eq. 3 cross term:

```
−β [V_i(t_i') − V_i(t_i)] − β [V_j(t_j') − V_j(t_j)]
```

## Mode G: guided regrow

Closed-form attractor, no extra denoiser call:

```
g_m(x, z) = λ_m (Align(z, x) − x)
```

Kabsch-align `z` onto `x`, apply the atom mask, remove COM. `λ_m` is
windowed as a fraction of the ladder in log σ, because the realized
σ values come from Boltz `sample_schedule` (`adjoint_sde.sigma_max` /
`schedule_sigma_min` in σ_data units), not from ångströms.

Proposal (both sides drawn from the **old** terminals, simultaneously):

```
G_a(ξ; z) = ρ(x_0) Π_m N(r_m; s_a d_m + g_m(x_m, z), c_a² q_m I)
q(ξ'|ξ) = G_i(ξ_i'; t(ξ_j)) G_j(ξ_j'; t(ξ_i))
q(ξ|ξ') = G_i(ξ_i; t(ξ_j')) G_j(ξ_j; t(ξ_i'))
```

Girsanov increment, one function for both directions:

```
Λ_a(ξ; z) = −Σ_m [ dW_m · g_m(x_m, z) + ½ |g_m(x_m, z)|² ] / (c_a² q_m)
log α = −β Σ_a ΔV_a + Σ_a [ Λ_a(ξ_a'; z_a) − Λ_a(ξ_a; z_a') ]
```

`λ` is per side (`guide_lambda_cold`, `guide_lambda_hot`). Mode
`guided_cold_only` leaves the hot path untouched. That is detailed
balanced for the conditional `π(ξ_i | ξ_j)`: `ξ_j` never moves, so both
directions guide by the same `z`.

Generating `ξ_i'` first and guiding `ξ_j'` by `t(ξ_i')` makes the
proposal sequential. The reverse density is then a different object and
the written ratio is wrong.

There is no shooting index and no hidden auxiliary. The guidance target
`z = t(ξ_other)` is a deterministic function of the current state. No
composite `(Ω, k)` is required. Falkner needs `(Ω, k)` because the
shooting index is drawn from a state-dependent law and the proposal
density is not written in closed form. Neither is true here.

The accepted path is a sample from `π_a`, not from `G_a`. Stored
`(E, L, Q, D)` are the unguided residuals `r = s d + dW` (the extra
shift is subtracted before `_lq_stats`). `step_eps` remains `dW`. MBAR
and later neighbour swaps keep using the dest-γ weight of that path.

## Mode A: prefix swap

Draw `k ~ P(k)` independent of state. Exchange latent prefixes
`(x_0, r_0…r_{k−1})`, then `generate_suffix` from the imported `x_k` at
each replica's own γ. Suffix densities cancel. The remaining term is the
existing `_tempering_swap_log_path` on stats sliced to `m < k`.

`k = L` recovers an ordinary path swap. `k = 0` is two independent
regrows. `P(k)` must not see replica state. A state-dependent `k` (closest
frames, cheap prefix `Q`) requires either `k` in the state or
`log P(k|ξ') − log P(k|ξ)` in the ratio. Partner choice has the same
rule: a fixed list or a uniform draw over a fixed list.

These campaigns set `schedule_power: 0.0`, so `tempering_schedule_c ≡ 1`
and `Q^{<k} ≈ (k/L) Q`. Adjacent KL of 1 nat then gives

```
Δγ_allowed(k) = sqrt(L/k) · Δγ_neighbour
```

On cryptic (`L = 32`, `Q ≈ 2.8e5`) that is a few rungs, not the hot end
of a 58- or 215-rung ladder. Mode A can thin a ladder. It cannot replace
Mode G for r0 ↔ hot transfer.

## Diagnostics

Mode G is not a permutation. There is no ladder round-trip. Record
per-pair acceptance, the `log α` split (bias vs `Λ` or prefix `W`), and
whether the new r0 terminal lands near the imported CV. Success is r0
leaving the basin it is stuck in.

**Default pair schedule:** `staggered_neighbor` reuses the same even/odd
neighbour sweep as replica exchange (~69 pairs on a 139-rung ladder).
`pair_schedule: fixed` with `pairs: [[0, -1]]` remains for endpoint-only
funnel experiments.

## Files

- `evaluation/tps/regrow_exchange.py`
- `evaluation/tps/replica_config.py` (`RegrowExchangeConfig`)
- kernel `extra_shift` on `_affine_gamma_update` / `BoltzHeunKernel`,
  gated to `STOCHASTIC_HEUN_SOLVERS`
- `advance_oneopes_round` after the neighbour sweep

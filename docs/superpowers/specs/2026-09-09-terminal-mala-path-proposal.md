# Terminal CV shooting + min-energy guided suffix

**Date:** 2026-09-09
**Status:** Implementation
**Integrator:** `stochastic_heun` only (see [regrow-exchange spec](2026-08-17-regrow-exchange-design.md)).

## Problem

Shoot / tube / cSMC redraw from the generative reverse kernel. Typical
`x_L` is another 5.5 Å pose. OPES hills do not accumulate a persistent
CV-space walker. This move proposes a new **terminal CV** first, then
realizes it with a minimum-control-energy guided suffix.

## Locked flow

```
ξ → s = ζ(x_L) → s* ~ q_BE → k → guided suffix → ξ* → MH
```

v1 is **local feedback** (`extra_shift` / Mode G). Finite-horizon LQG is
level 2. No Euler MALA. No `F+V` drift. No `Jᵀ e / σ²` guide.

Target is unchanged:

```
μ(dξ) ∝ P_rev(dξ) exp(−β V(ζ(x_L))) 1_reactive(Ω)
```

`V` is the real (possibly clipped) OPES bias on **realized** CVs.

## 1. State-kernel FES and CV force

Live OPES kernels (PLUMED `FES_from_State`):

```
p(s) = KDE(s) / (Z · norm) + ε
F_state(s) / kBT = − s_F log p(s)
s_F = γ (explore), 1 (metad)
```

Code: `TorchOPESBias.fes_state_grid`, wrapper `fes_state_point` in
`physics/bias/opes_postprocess/fes_state.py`.

**`mintozero=False` is mandatory** for pointwise autodiff. A singleton
with `mintozero=True` sets `ref = p(s)`, so `F ≡ 0` and `∇F = 0`.

Slice dump CVs to leading `ndim`. Sync the bank with
`sync_steer_kernel_bank` once per move.

```
g_s(s) = − (β / γ) ∇_s F_state(s)
```

`γ = ∞` or empty bank ⇒ `g_s = 0` (Brownian on `s`). `γ` is the leading
kernel `biasfactor`. Autodiff `F_state` on `(B, 2)` only.

MH still uses `evaluate()` / `compute_acceptance_factor_batch` `V`, not
`F/γ`.

## 2. Backward Euler `q_BE`

```
s* = s + Δt g_s(s*) + √(2 Δt) η,   η ~ N(0, I_2)
```

Newton on `f(u) = u − Δt g_s(u) − y`, `y = s + √(2 Δt) η`:

```
Df = I + (β Δt / γ) ∇² F_state(u)
```

Fail / singular ⇒ reject that walker (`log A = −∞`).

```
log q_BE(s*|s) = − ||s* − s − Δt g_s(s*)||² / (4 Δt)
                 + log |det Df(s*)| + C
```

Reverse: swap endpoints; Jacobian at the **arrival**. Honor `cv_period`.

Code: `evaluation/tps/terminal_langevin.py` (`BackwardEulerCvKernel`).

## 3. Shooting index

`k ~ ρ(k|ξ)` via existing `_sample_shoot_index`. Prefix `ξ*_0:k = ξ_0:k`.
If `ρ` depends only on `L` and the σ-ladder it cancels in MH.

## 4. Stochastic Heun + Mode G

Do not fork the integrator. `generate_segment(..., guide_fn=)` adds
`extra_shift`:

```
q_m = σ_m² − σ_{m+1}²
h = σ_{m+1} − σ_m < 0
ΔW ~ N(0, c² q_m I)
x_pred = x + h v_0 + ΔW
x_next = x + h v_eff + s_a d_m + a_m + ΔW
```

`a_m` is prefix-measurable, **not** inside `v_0`/`v_1`. Stripped from
the residual that feeds `(L, Q)`.

## 5. Local-feedback controller

At the **start** of step `m`, reuse the denoiser `x̂_m = D_θ(x_m, σ_m)`
already computed for `v_0`.

```
e_m = s* − ζ(x̂_m)     (min-image / cv_period)
J_m = ∂ζ/∂x |_{x̂_m}
C_m = J_m J_mᵀ          (D_m = c² q_m I)
λ_m = q_m / (τ_m + τ_min)
τ_m = σ_m² − σ_L²
a_m = λ_m J_mᵀ (C_m + ε I)⁻¹ e_m
```

Efficient `J`: two batched `autograd.grad` of summed CV components, not
`jacobian` over `3N`. Batched `2×2` inverse by adjugate.

Code: `evaluation/tps/doob_bridge.py` (`local_feedback_extra_shift`).

`J a = λ e` on a linear `ζ`. Euclidean `Jᵀ e` does **not**.

## 6. Girsanov

```
Δ log w_m = − (a_m · r_m) / q_m + ||a_m||² / (2 q_m)
log w_guide = Σ_{m=k}^{L−1} Δ log w_m
```

Primitive: `log_rn_increment` in `physics/tilt.py`. Accumulate **inside**
the suffix loop as `(B,)`. Same omitted Heun-`det` bias as FKC.

Reverse guide: `Q_guide(ξ_{k:L} | ξ_{0:k}, s)`. Prefer one
`generate_segment` at batch `2B` (targets `s*` and `s`).

## 7. Acceptance

```
log A = Δ log P_rev
      − β [V(s_actual) − V(s)]
      + log q_BE(s|s*) − log q_BE(s*|s)
      + log w_guide^rev − log w_guide^fwd
```

`s_actual = ζ(x_L*)`. Accept if `log u < log A`. Newton failure or
invalid path ⇒ `log A = −∞`.

On r0 (`γ=1`, `c=1`) same-variance `dW` densities cancel against the
unguided noise proposal. Do not double-count them: Mode G lives in the
map + Girsanov.

Code: `evaluation/tps/terminal_mala.py` (`terminal_be_log_accept`,
`terminal_be_doob_step`).

## 8. Mixture

```
P(cv_be) = p_be
P(reshuffle) = p_r
P(tube) = p_t
P(shoot) = 1 − p_r − p_t − p_be
```

`p_r + p_t + p_be ≤ 1`. Default `cv_be_prob = 0`. Knobs: `cv_be_prob`,
`cv_be_dt` in `loop.py` / `replica_exchange.py`.

## 9. Vectorization

Batch axis is walkers (`B`), optionally `2B` for fwd+rev guide. No
Python loop over walkers or atoms. Time loop is allowed. Tests include
`B=4` vs a sequential reference.

## 10. Out of scope (v1)

Euler MALA; full-`x` implicit; Case III / IV; `Jᵀ e / σ²`; LQG;
implicit midpoint / local OU; hard clamp; iid KDE `F_0`; force matching;
live MultiCV retarget; arbitrarily large `Δt`.

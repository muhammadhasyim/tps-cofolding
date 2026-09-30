# Sampling the model distribution (not Boltzmann)

This note records the physics for trypsin unbinding / chignolin multi-basin
OneOPES studies that target the **Boltz generative model law**, not a
physical Boltzmann ensemble.

## Root failure of acceptance-only OPES

`tps_step` proposes suffixes from the unbiased Boltz kernel
(`generate_suffix(..., noise_scale, score_scale)`) with Boltz steering
disabled. OPES only enters the Metropolis factor. On a peaked cofolding prior,
`cv_tempering` merely rescales \(V\) in that acceptance — it cannot invent
unbound / unfolded states the proposal never visits.

Evidence (offline, `scripts/diagnose_oneopes_prior_coverage.py`):

- Trypsin cv_tempering @ 9761 rounds: **all** replicas have
  `frac(funnel_proj ≥ 1.5 nm) = 0`.
- Chignolin cv_tempering @ 36171 rounds: replica-0 CV std ≈ 0.02 Å.

## Exact reweighting to \(P_{\mathrm{model}}\)

Per-replica target with tempered proposal \(P^{(i)}\) and frozen bias \(V_i\):

\[
\pi_i(\mathbf X)\propto P^{(i)}(\mathbf X)\,e^{-V_i(s)/k_BT}.
\]

Reweight to the base model path law \(P_0\):

\[
\log w_i = V_i/k_BT + \log W_i,\qquad W_i=\frac{dP_0}{dP^{(i)}}.
\]

Implemented in `oneopes_fes.reweight_log_weights_for_samples` as
`explore_bias_kbt + log_path_weight` (for score/noise tempering). For
`cv_umbrella`, `explore_bias_kbt` also includes \(V_{\mathrm{umbrella}}/k_BT\).

**No physical energy \(U\) and no Boltzmann factor appear.**

## Supported proposal-driving modes

| Preset | Rung key | Proposal | Exchange | \(T/T_0\) of a harmonic mode |
|--------|----------|----------|----------|------------------------------|
| `thermal` | `beta_scale` \(=\beta\) | innovation mean shift \(\tfrac12(c^2\beta-1)\,d_k\) (drift direction) or \(-\theta(\beta)\,d_k\) (band-pass) | cross-\(\beta\) via \((E,L,Q,D)\) | \(1/\beta\) |
| `score` | `score_scale` \(=\gamma\) | mean shift \((\gamma-1)d_k\) at fixed variance | cross-\(\gamma\) via \((L,Q)\) | \(1/(2\gamma-1)\) |
| `noise` | `noise_scale` \(=c\) | variance \(c^2q_k\) at fixed drift (\(s=0\)) | cross-\(c\) via \((E,L,Q,D)\) | \(c^2\) |
| `joint` | both | \(\varepsilon_k\sim\mathcal N(s\,d_k,c^2q_kI)\), \(s=c^2\gamma-1\) | cross-\((\gamma,c)\) | \(c^2/(2c^2\gamma-1)\) |

The base model of every preset is the production stochastic-Heun sampler at
\(\beta=\gamma=c=1\). `thermal` is parsed onto the internal \((\gamma,c)\) of
`score` or `joint`, so weights, swaps and estimators are shared.

Former `fdt_tempering` is `preset: noise` with `noise_scale = sqrt(tau)`.
Former `cv_umbrella` is not a replica preset; use `bias.method: restraint`.
Walker count and `bias_sharing` are layout on \(B_i\), not seed-law modes.

## What temperature a rung has

The reverse-SDE drift is two things added together: the transport that
carries the noised law from one noise level to the next (the probability-flow
ODE, half the score), and a Langevin thermostat (the other half, paired with
the noise). A harmonic mode run with drift multiplier \(\kappa\) and noise
scale \(c\) ends at

\[
T/T_0=\frac{c^2}{2\kappa-1}
\]

times its untempered variance, whatever its stiffness.

`score_scale` multiplies the whole drift, transport included. That is why it
never read as a temperature: its rungs are at \(1/(2\gamma-1)\), not
\(1/\gamma\), and the scale runs away at \(\gamma=\tfrac12\). The earlier
version of this note called it "not a temperature" outright; for harmonic
modes it is one, under the wrong label. `beta_scale` multiplies the
thermostat half only and reads \(T=T_0/\beta\). A legacy rung \(\gamma\) is
the thermal rung \(\beta=2\gamma-1\).

Two qualifications, both in `docs/thermal_tempering.md`:

- The temperature is a fluctuation temperature, exact for harmonic modes. No
  rung samples an escort \(P_{\mathrm{model}}^{\beta}\) of an anharmonic model
  law; every rung is exactly reweightable to the base law regardless.
- Which modes are heated is a choice. With a noise floor
  (`adjoint_sde.tempering_gate`) modes softer than the floor are heated and
  covalent geometry is left at \(T_0\).

`preset: noise` heats by the diffusion alone (\(c=\sqrt\tau\), drift multiplier
1). It is a temperature too, and the expensive one: it is priced by
\(\approx n_{\mathrm{steps}}D(c-1)^2\), extensive in the atom count, against
\(\tfrac12 s^2\sum_kQ_k\) for a drift tilt. Usable \(\tau\) spacings are parts
in a thousand, not percent. See `docs/score_tempering_reweighting.md` §8,
`evaluation.tps.tempering_ladder.plan_tempering_ladder` for noise ladders and
`plan_temperature_ladder` for thermal ones.

Recommended production campaigns:

- `data/campaigns/studies/oneopes_trypsin_score_tempering_aggressive.yaml`
- `data/campaigns/studies/oneopes_chignolin_score_tempering_aggressive.yaml`
- `data/campaigns/studies/oneopes_alanine_score_tempering.yaml`
- Safety net: `oneopes_trypsin_cv_umbrella.yaml` (window ladder along `funnel_proj`)

## Convergence criteria

- **Trypsin:** reweighted samples must populate `funnel_proj` near the outer
  wall (~2.0–2.5 nm) with a connected bound→unbound corridor.
- **Chignolin:** reweighted FES must show ≥2–3 metastable basins, not a
  single pocket.
- Monitor ESS and per-replica CV coverage
  (`scripts/diagnose_oneopes_prior_coverage.py`).

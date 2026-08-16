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
\pi_i(\mathbf X)\propto P^{(i)}(\mathbf X)\,e^{-V_i(s)/k_BT}\,\mathbf 1_{\mathrm{reactive}}.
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

| Mode | Proposal | Exchange | Base model |
|------|----------|----------|------------|
| `score_tempering` | churn mean shift \((\gamma-1)d_k\) at fixed variance | cross-\(\gamma\) via \((L,Q)\) | production Heun+churn (\(\gamma=1\)) |
| `noise_tempering_edm` | churn variance \(c^2h_k\) at fixed drift | cross-\(c\) via \((E,L,Q,D)\) | production Heun+churn |
| `fdt_tempering` | the same ladder written as \(T\to\tau T\) | cross-\(\tau\) | production Heun+churn |
| `joint_tempering` | \(\eta_k\sim\mathcal N(s d_k,c^2h_kI)\), \(s=c^2\gamma-1\) | cross-\((\gamma,c)\) | production Heun+churn |
| `cv_umbrella` | production Heun (untempered) + umbrella acceptance | isothermal Eq. 3 | production Heun |

`cv_umbrella` alone cannot populate windows outside the prior support
(trypsin IID max `funnel_proj` ≈ 1.2 nm). Use it after score tempering has
opened the corridor, or combine with proposal tempering.

## `score_scale` is not a temperature

It is worth being blunt about this, because the name invites the wrong reading.
Tempering the *drift* alone, which is what `score_scale` does, breaks the
fluctuation–dissipation relation: raising a temperature by \(\tau\) scales the
diffusion by \(\tau\) and leaves the drift alone, so a rung that moves the drift
at fixed variance is not sampling \(P_{\mathrm{model}}^{1/\tau}\), nor
\(P_{\mathrm{model}}^{\gamma}\), nor any other escort of the model law. It is a
Girsanov tilt of the proposal — legitimate, exactly reweightable, and *not* a
thermodynamic state.

`fdt_tempering` is the mode that does temper temperature: with
\(c=\sqrt\tau\) and \(\gamma=1/\tau\) the drift multiplier \(c^2\gamma\) is
exactly 1, so the drift is untouched and only the diffusion scales. The cost of
that is the whole reason the two modes are not interchangeable: the drift tilt
is priced by \(\tfrac12(\gamma-1)^2\sum_kQ_k\), which the \(c(\sigma)\) gate
keeps small, while the temperature ladder is priced by
\(\approx n_{\mathrm{churn}}D(c-1)^2\), which is extensive in the atom count.
Usable \(\tau\) spacings are parts in a thousand, not percent. See
`docs/score_tempering_reweighting.md` §8 and
`evaluation.tps.tempering_ladder.plan_tempering_ladder`.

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

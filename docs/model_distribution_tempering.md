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
| `score_tempering` | reverse-SDE Euler with score scale \(\gamma\) | cross-\(\gamma\) via \((L,Q)\) | reverse-SDE Euler (\(\gamma=1\)) |
| `cv_umbrella` | production Heun (untempered) + umbrella acceptance | isothermal Eq. 3 | production Heun |

`cv_umbrella` alone cannot populate windows outside the prior support
(trypsin IID max `funnel_proj` ≈ 1.2 nm). Use it after score tempering has
opened the corridor, or combine with proposal tempering.
| `noise_tempering_edm` | Heun+churn noise scale \(c\) | **disabled** (`exchange_interval=0`) | production Heun+churn |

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

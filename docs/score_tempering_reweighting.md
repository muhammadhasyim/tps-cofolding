# Path reweighting for tempered Boltz sampling

Derivations for the `replicas.mode: noise_tempering_edm` OneOPES mode: each
replica keeps the **production** Boltz Heun+churn map `F_θ` byte-identical and
changes only the variance of the EDM churn-noise proposal. Path-space importance
weights map tempered samples back to the base generative law for FES estimation.

> LaTeX parity: `notes/score_tempering_reweighting.tex` (PDF via `notes/Makefile`).

## 1. Valid core: Gaussian transition ratios

If base and modified samplers share the same initial law and Gaussian Markov kernels

\[
K_k(y\mid x)=\mathcal N(y;\mu_k(x),\Sigma_k),
\qquad
K_k^{(\gamma)}(y\mid x)=\mathcal N(y;\mu_k^{(\gamma)}(x),\Sigma_k),
\]

then the path Radon–Nikodym derivative is

\[
W[\mathbf X]=\prod_k \frac{K_k(X_{k+1}\mid X_k)}{K_k^{(\gamma)}(X_{k+1}\mid X_k)}.
\]

With \(\Delta\mu_k=\mu_k^{(\gamma)}-\mu_k\) and \(X_{k+1}=\mu_k^{(\gamma)}+\sigma_k z_k\),

\[
\log W_k = -\frac{z_k\cdot\Delta\mu_k}{\sigma_k}-\frac{\|\Delta\mu_k\|^2}{2\sigma_k^2}.
\]

This is exact **only when** the conditional kernel is genuinely Gaussian with mean
depending on \(x_k\) alone (score/drift evaluated **before** fresh transition noise).

## 2. Why the old churn-recast score scaling was wrong

Production Boltz EDM churn evaluates the denoiser on the same noise it injects:

\[
x_{\mathrm{noisy}}=x_k+\epsilon,\qquad
D=D_\theta(x_{\mathrm{noisy}},t_{\hat{}}),\qquad
x_{k+1}=a(x_k+\epsilon)+(1-a)D_\theta(x_k+\epsilon,t_{\hat{}}).
\]

Conditional on \(x_k\), \(x_{k+1}=F(\epsilon;x_k)\) is a nonlinear pushforward of a
Gaussian, **not** \(\mathcal N(\mu_k(x_k),\Sigma_k)\). Rewriting
\(x_{k+1}=\mu_k(x_k)+a\epsilon\) with \(\mu_k\) depending on \(\epsilon\) does not
fix this. The true density requires inverse maps and Jacobian determinants.

Scaling the score in continuous-time reverse diffusion also does **not** imply the
endpoint is \(p_0^\gamma\): \(\gamma\nabla\log p_t\) is the score of the escort
\(p_t^\gamma\) at fixed noise level, but the time-marginal family
\(\{p_t^\gamma\}\) is generally inconsistent with the forward diffusion. Path
reweighting still maps the tempered path law back to the base model when the
**correct** likelihood ratio is used.

## 3. Implemented mode: `noise_tempering_edm`

Keep the deterministic map identical under every replica:

\[
X_{k+1}=F_\theta(X_k,Z_k),
\]

but draw churn noise from a tempered proposal on **real atoms only**:

\[
Z_k\sim\mathcal N(0,I)\quad\text{(base)},\qquad
Z_k\sim\mathcal N(0,c^2 I)\quad\text{(replica with noise\_scale }c\text{)}.
\]

Equivalently \(\epsilon_k=c\sqrt{h_k}\,Z_k\) on masked atoms with the same
\(F_\theta\). Padded atoms keep the base noise draw (it cancels in the weight).

### Per-step exact weight

With \(d=3n_{\mathrm{real}}\) and standard-normal draw \(Z\) before scaling,

\[
\boxed{
\log W_k = d\log c + \tfrac12(c^{-2}-1)\|Z_k\|^2
= d\log c + \tfrac12(1-c^2)\sum_{\mathrm{real}} Z^2.
}
\]

Accumulate \(\log W=\sum_k \log W_k\). This is exactly
\(\log\frac{dP_{\mathrm{base}}}{dP_c}\) for the discretized sampler because
\(F_\theta\) is the same function under both measures.

Steps with `noise_var = 0` (deterministic ODE / final Euler step): no churn draw,
\(c\) is not applied, \(\log W_k=0\) — no singular-kernel issue.

At \(c=1\): byte-identical to production Heun+churn (exact parity).

### Limitation

Global variance tempering in high-\(d\) atomistic systems concentrates
\(\|Z\|^2\); weights can degenerate (low ESS). Use mild \(c\) near 1 and monitor ESS.

## 4. TPS + OPES

For replica \(i\) with tempered path law \(P^{c_i}\) and fixed OPES bias \(V_i\),

\[
\pi_i(\mathbf X)\propto P^{c_i}(\mathbf X)\,e^{-V_i(\mathbf X)}\,\mathbf 1_{\mathrm{reactive}}.
\]

Suffix shooting from the exact \(P^{c_i}\) kernel cancels path probabilities in
the acceptance ratio when \(V_i\) is fixed:

\[
\alpha=\min\!\left[1,\,e^{-V_i(\mathbf X')+V_i(\mathbf X)}
\frac{\mathbf 1_{\mathrm{reactive}}(\mathbf X')}{\mathbf 1_{\mathrm{reactive}}(\mathbf X)}\right].
\]

**Adaptive OPES:** while \(V\) is updating, there is no single fixed \(\pi_i\).
For production-quality reweighting, freeze the bias before accumulating path weights.

### FES reweight (pooled replicas)

\[
\boxed{\log w = V_i/k_BT + \log W_{c_i}(\mathbf X)}.
\]

Implemented in `oneopes_fes.reweight_log_weights_for_samples` when
`log_path_weight` metadata is present (`reweight_mode: noise_tempering_edm`).

## 5. Deferred alternatives (documented, not implemented)

### `score_tempering_sde`

Genuine VE reverse-SDE Euler step with score evaluated **before** fresh noise:

\[
X_{k+1}=X_k+\gamma h_k s_\theta(X_k,\sigma_k)+\sqrt{h_k}\,Z_k.
\]

Yields exact Gaussian kernels and Girsanov weights, but changes the base law away
from production Heun+churn.

### Cross-replica exchange

Swapping paths between \(c_i\neq c_j\) requires cross-likelihood ratios:

\[
\log R_{\mathrm{path}}=
W_{c_i}(\mathbf X_i)+W_{c_j}(\mathbf X_j)-W_{c_i}(\mathbf X_j)-W_{c_j}(\mathbf X_i).
\]

v1 uses `exchange_interval: 0` (independent replicas). The validator rejects
non-zero exchange intervals until cross-\(c\) rescoring exists.

## 7. Reverse-SDE score tempering (implemented)

Score tempering uses `BoltzReverseSDEKernel` with an **effective sigma ladder**
truncated at `adjoint_sde.schedule_sigma_min`. Native `adjoint_sde.sigma_max` is
**not** used (Boltz's native schedule supplies \(\sigma_{\max}\)). Stochastic
integration stops at \(\sigma_{\min}\); a shared deterministic terminal denoise
follows with \(L=Q=0\). Paths store rescorable \((L_k,Q_k)\) statistics for
cross-\(\gamma\) replica exchange.

## 6. Code map

| Piece | Location |
|-------|----------|
| Churn noise scaling + per-step \(\log W_k\) | `backends/boltz/gpu_core.py` |
| Weight helper | `backends/boltz/edm_sampler.noise_tempering_log_increment` |
| Path accumulation | `evaluation/tps/kernel.TPSPath.step_logw` |
| TPS splice | `evaluation/tps/loop._splice_path` |
| Sample + FES | `evaluation/tps/oneopes_fes.py` |
| Config | `replicas.mode: noise_tempering_edm`, `noise_scale` per replica |
| Campaign | `data/campaigns/studies/oneopes_trypsin_noise_tempering.yaml` |

# Path reweighting for tempered Boltz sampling

Derivations for the tempered OneOPES modes. Every replica keeps the
**production** Boltz Heun+churn map `F_θ` byte-identical and changes only the
churn-noise proposal — its variance, its mean, or both. Path-space importance
weights map tempered samples back to the base generative law for FES estimation.

Sections 3 and 7 cover the two single-knob modes as they were built; §8 states
the joint \((\gamma,c)\) family that contains them, which is where the
fluctuation–dissipation derivation and the current formula live.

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
\(\|Z\|^2\); weights can degenerate (low ESS). The usable spacing is
\(c-1\lesssim(n_{\mathrm{churn}}D)^{-1/2}\), a few parts in a thousand for an
atomistic system — see §8.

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

This is implemented — see §8. Paths now store the statistics that make
\(W_{c}(\mathbf X)\) computable at any \(c\), so `noise_tempering_edm` no longer
requires `exchange_interval: 0`; it requires one rung at \(c=1\) to supply
base-law samples for the FES.

## 7. Reverse-SDE score tempering (implemented)

Score tempering uses `BoltzReverseSDEKernel` with an **effective sigma ladder**
truncated at `adjoint_sde.schedule_sigma_min`. Native `adjoint_sde.sigma_max` is
**not** used (Boltz's native schedule supplies \(\sigma_{\max}\)). Stochastic
integration stops at \(\sigma_{\min}\); a shared deterministic terminal denoise
follows with \(L=Q=0\). Paths store rescorable \((L_k,Q_k)\) statistics for
cross-\(\gamma\) replica exchange.

## 8. Joint \((\gamma,c)\) tempering and the fluctuation–dissipation ladder

Sections 3 and 7 describe two knobs that were implemented independently: a mean
shift on the churn noise (\(\gamma\), fixed variance) and a variance scale
(\(c\), fixed drift). They are the two edges of one two-parameter family, and
writing them that way is what makes a path rescorable across \(c\).

### The family

Let \(d_k=c(\sigma_k)\,h_k\,s_\theta(X_k,\sigma_k)\) be the gated drift
direction already used by score tempering, and let the base churn draw be
\(\eta_k\sim\mathcal N(0,h_k I)\). A rung at \((\gamma,c)\) draws

\[
\eta_k\sim\mathcal N(s\,d_k,\;c^2 h_k I),
\qquad
\boxed{s=c^2\gamma-1}.
\]

The drift *multiplier* relative to the base kernel is \(c^2\gamma\): scaling the
diffusion by \(c^2\) scales the drift a rung applies by the same factor, so
\(\gamma\) is the target exponent and \(s\) is what the sampler actually adds.
Both existing modes are corners of this square:

| Mode | \((\gamma,c)\) | \(s\) | What moves |
|------|----------------|-------|------------|
| `score_tempering` | \((\gamma,1)\) | \(\gamma-1\) | drift only |
| `noise_tempering_edm` | \((1/c^2,c)\) | \(0\) | variance only |
| `fdt_tempering` | \((1/\tau,\sqrt\tau)\) | \(0\) | temperature \(T\to\tau T\) |
| `joint_tempering` | \((\gamma,c)\) | \(c^2\gamma-1\) | both, independently |

### Why \(s=0\) is the thermodynamic ladder

For overdamped Langevin dynamics on a fixed potential, the Einstein relation
ties the diffusion constant to the temperature, \(D=k_BT/(m\zeta)\). Raising the
temperature to \(\tau T\) at fixed friction gives \(D\to\tau D\), so the noise
variance per step becomes \(\tau h\) while the drift
\((D/k_BT)(-\nabla U)=-\nabla U/(m\zeta)\) is *unchanged*. The stationary law is
\(p^{1/\tau}\).

Expressed against the base kernel, "variance \(\tau h\), drift unchanged" means
the drift multiplier is \(1\), i.e. \(c^2\gamma=1\) with \(c=\sqrt\tau\) and
\(\gamma=1/\tau\) — exactly \(s=0\). So `fdt_tempering` and
`noise_tempering_edm` are the same ladder, parameterized by \(\tau\) and by
\(c=\sqrt\tau\) respectively.

The converse is the point worth stating plainly: `score_tempering` moves the
drift while leaving the variance alone, which is not any temperature. It is a
Girsanov tilt whose weight we compute exactly; it is not \(p^\gamma\) and it is
not \(p^{1/\tau}\).

On the Heun+churn kernel the churn step is not a Langevin step of a fixed
potential, so "temperature" here names the drift/variance relation, not a
thermodynamic state of the model. The Radon–Nikodym weight below is exact
regardless, because it only compares two Gaussians with a shared, unchanged
\(F_\theta\).

### The unified weight

Against the base law, the exact per-step log weight
\(\log W_k=\log\frac{d\mathcal N(0,h_kI)}{d\mathcal N(s d_k,c^2h_kI)}(\eta_k)\)
expands into four frozen statistics:

\[
\boxed{
\log W_k(\gamma,c)=D_k\log c+\tfrac12(c^{-2}-1)E_k-\frac{s}{c^2}L_k
+\frac{s^2}{2c^2}Q_k
}
\]

\[
E_k=\frac{\|\eta_k\|^2}{h_k},\quad
L_k=\frac{\eta_k\cdot d_k}{h_k},\quad
Q_k=\frac{d_k\cdot d_k}{h_k},\quad
D_k=3n_{\mathrm{real}}.
\]

Two reductions, both exact rather than approximate, and both asserted in
`tests/test_physics_tilt.py`:

- \(c=1\): \(\log W_k=-(\gamma-1)L_k+\tfrac12(\gamma-1)^2Q_k\), the §7 formula.
- \(s=0\): \(\log W_k=D_k\log c+\tfrac12(1-c^2)\|Z_k\|^2\), the §3 formula.

Because \((E_k,L_k,Q_k,D_k)\) depend only on the *realized* \(\eta_k\) and the
\(d_k\) it was drawn against, a stored path can be scored at any
\((\gamma,c)\) — including rungs it was never sampled at. That is what makes the
cross-\(c\) exchange of §5 well posed: `attempt_replica_swap` exchanges whole
`TPSPath` objects, i.e. the extended state \((\mathbf X,\boldsymbol\eta)\), so
every term is a rescoring of frozen noise rather than a change of variables
through the Heun map.

### Ladder spacing is the practical constraint

The per-step divergence of a rung from the base law is exactly

\[
\mathrm{KL}_k=\tfrac12 D_k\!\left(c^2-1-2\log c\right)+\tfrac12 s^2Q_k
\;\approx\; D_k (c-1)^2 ,
\]

and the log-weight variance is
\(\operatorname{Var}\log W=s^2c^2Q+\tfrac12 D(1-c^2)^2\), giving
\(\mathrm{ESS}/n\approx e^{-\operatorname{Var}\log W}\).

The variance term is extensive in the system size while the drift term is not.
A ladder holding \(\mathrm{KL}\approx1\) per rung therefore needs

\[
c-1\;\lesssim\;\left(n_{\mathrm{churn}}D\right)^{-1/2},
\]

which for \(D=3000\) and 50 churn steps is \(c-1\lesssim0.003\), i.e.
\(\tau-1\lesssim0.006\). Ladders drawn by hand at "one or two percent" are an
order of magnitude too wide. Use
`evaluation.tps.tempering_ladder.plan_tempering_ladder` to emit a geometric
\(\tau\) ladder at a target per-rung KL, and
`estimate_tempering_kl` / `estimate_log_weight_variance` to price a rung against
a path you already have.

### Example ladder

```yaml
replicas:
  mode: fdt_tempering
  exchange_interval: 1
  configs:
    - {kbt: 2.4943398, temperature_scale: 1.000}
    - {kbt: 2.4943398, temperature_scale: 1.004}
    - {kbt: 2.4943398, temperature_scale: 1.008}
```

## 6. Code map

| Piece | Location |
|-------|----------|
| Drift shift \(s=c^2\gamma-1\) | `physics/tilt.drift_shift_scale` |
| Joint weight from stats | `physics/tilt.joint_tempering_log_weight_from_stats` |
| Churn noise scaling + per-step \(\log W_k\) | `backends/boltz/gpu_core.py` |
| Weight helper | `backends/boltz/edm_sampler.noise_tempering_log_increment` |
| Path accumulation | `evaluation/tps/kernel.TPSPath.step_logw` |
| Rescorable statistics | `TPSPath.step_score_linear/_quadratic`, `step_eps_quadratic`, `step_noise_dof` |
| TPS splice | `evaluation/tps/loop._splice_path` |
| \((\gamma,c)\) resolution | `evaluation/tps/replica_config.resolve_tempering_params` |
| Ladder cost + planning | `evaluation/tps/tempering_ladder.py` |
| Sample + FES | `evaluation/tps/oneopes_fes.py` |
| Config | `replicas.mode`: `score_tempering`, `noise_tempering_edm`, `fdt_tempering`, `joint_tempering` |

# Path reweighting for tempered Boltz sampling

Derivations for the tempered OneOPES modes. Every replica keeps the
**production** Boltz Heun+churn map `F_θ` byte-identical and changes only the
churn-noise proposal — its variance, its mean, or both. Path-space importance
weights map tempered samples back to the base generative law for FES estimation.

Sections 3 and 7 cover the two single-knob modes as they were built; §8 states
the joint \((\gamma,c)\) family that contains them, the temperature each of its
rungs has, and the current formula. Rungs written as temperatures
(`preset: thermal`), the noise floor, the band-pass direction and the
thermometers are in `docs/thermal_tempering.md`.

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
\pi_i(\mathbf X)\propto P^{c_i}(\mathbf X)\,e^{-V_i(\mathbf X)}.
\]

Suffix shooting from the exact \(P^{c_i}\) kernel cancels path probabilities in
the acceptance ratio when \(V_i\) is fixed:

\[
\alpha=\min\!\left[1,\,e^{-V_i(\mathbf X')+V_i(\mathbf X)}\right].
\]

**Adaptive OPES:** while \(V\) is updating, there is no single fixed \(\pi_i\).
For production-quality reweighting, freeze the bias before accumulating path weights.

### FKC-steered proposals (optional)

Forward-shoot and tube suffixes may add an OPES steer drift
\(a_j=\tfrac12 h_j\lambda\nabla_x b\) with \(b=-V_{\mathrm{kernel}}/k_BT\)
(`study.opes_steer_lambda`, default 0; requires `stochastic_heun` and a
differentiable CV kernel). Shared prefix implies
\(Q(X'|X)=\widetilde K(\mathrm{suffix}'\mid x_k)\), so the Metropolis ratio
for that round’s \(\pi_V\propto P\,e^{-V}\) is

\[
\frac{\pi(X')}{\pi(X)}\frac{Q(X|X')}{Q(X'|X)}
=e^{-\Delta V/k_BT}\frac{w(X')}{w(X)},
\qquad
\log w=\sum_j\Bigl(-\frac{a_j\cdot r_j}{h_j}+\frac{\|a_j\|^2}{2h_j}\Bigr).
\]

\(\Lambda=\log w\) is `opes_steer_log_rn` (same `log_rn_increment` as guided
regrow). Replay \(\Lambda\) on both the proposed and committed suffixes with
the **same committed \(V\)** (deposit after MH). Residual \(r_j\) is the
stored unsteered `step_eps`. \(\lambda=0\) is bit-identical to unsteered
shoot/tube.

The guide closure holds the live bias object. Every SDE step calls
`sync_steer_kernel_bank` then `evaluate_with_grad`, so after each MC
deposit or merge the force is the current \(V_k\), not a snapshot from
the first kernel.

Steer force uses `resolve_steer_bias`: plain `TorchOPESBias`, the inner
kernel of `ScaledExploreBias` (CV tempering), or `CompositeOpesBias.kernel`.
Composite factorization is \(V=V_k+V_{\mathrm{mt}}\); drift is \(\nabla_x V_k\)
only. Pure `opes_expanded_score_pt` has no coordinate gradient (path-level
Girsanov only). Terminal MH still uses the full scheme-specific \(\Delta V\)
(kernel × optional multithermal × optional `bias_scale`). Kernel deposits
and journal SNIS stay on the committed CV; \(\Lambda\) is MH-only
(`DepositRecord.log_steer_rn` is an audit field).

Steer CVs must be FKC-differentiable (`steer_cv_names`). `pocket_plddt` is
held as a detached tail via `make_steer_cv_fn`. `path_mh_log_ratio_fn`
composes by multiplying the same Metropolis factor but disables cross-replica
tube batching.

### FKC steer and FES

If MH is exact, accepted samples already target \(\pi\propto P\,e^{-V/k_BT}\).
Live and journal SNIS weights remain

\[
\log w = a_i\,V/k_BT + V_{\mathrm{mt}}/k_BT + \log W_{\gamma,c}(\mathbf X).
\]

Do **not** add \(\Lambda\) to FES logits. Freeze the bias before production
reweighting. Replica-exchange swaps use `replica_total_bias` plus path
rescoring; they do not include steer RN.

### Particle Gibbs (conditional SMC) vs paper FKC vs steer+MH

Three different uses of particles / steer on a TPS suffix:

| Move | What it is | Exact $\pi_V$? | Extra MH? |
|---|---|---|---|
| **Steer+MH** (`opes_steer_lambda>0`, `particle_gibbs_n=0`) | One steered Heun suffix, Metropolis $e^{-\Delta V}e^{\Lambda_{\mathrm{new}}-\Lambda_{\mathrm{old}}}$ | Yes, if MH is accepted | Yes |
| **Particle Gibbs / cSMC** (`particle_gibbs_n>=2`) | Andrieu–Doucet–Holenstein conditional SMC: immortal reference + mid-path resample, draw from the genealogy | Yes — cSMC *is* the MCMC kernel | No |
| **Paper FKC** (SI particle filter) | Unweighted / self-normalized cloud; no immortal reference | Consistent as $N_p\to\infty$, biased at finite $N_p$ | N/A (estimator, not a TPS move) |

`N_p=1` is the identity kernel (always keep the reference). Leave the key unset or `0` to keep today's steer+MH path. Requires `stochastic_heun` and stored `path.step_eps`. Incremental weight is

\[
\log G_j=\Delta\log w_j^{\mathrm{Girsanov}}-\beta\bigl(V(s(x_{j+1}))-V(s(x_j))\bigr),
\]

$V$ is the live steer kernel (composite `.kernel`). Tube and reshuffle stay on their current MH paths. Cross-replica shoot expands the Heun batch to $(R\cdot N_p)$ with reference rows at $r N_p$, chunked so `chunk * N_p <= TPS_CROSS_REPLICA_SHOOT_BATCH`.

Do **not** add cSMC genealogy weights to FES logits. The committed draw already targets $\pi_V$; SNIS stays $a_i V/k_BT+\log W_{\gamma,c}$.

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

The production kernel is the stochastic-Heun predictor–corrector
(`rollout.integrator: stochastic_heun`). There the rung's tilt is part of the
innovation, and the same innovation passes through the predictor and the
corrector:

\[
\varepsilon_k\sim\mathcal N(s\,d_k,\,c^2q_kI),\qquad
x_{\mathrm{pred}}=x_k+h_kv_0+\varepsilon_k,\qquad
x_{k+1}=x_k+\tfrac{h_k}{2}\bigl(v_0+v_1(x_{\mathrm{pred}})\bigr)+\varepsilon_k ,
\]

with \(h_k=\sigma_{k+1}-\sigma_k\), \(q_k=\sigma_k^2-\sigma_{k+1}^2\),
\(v_0=2(x_k-D_\theta(x_k,\sigma_k))/\sigma_k\) and \(d_k\) a function of the
prefix. The map \(\varepsilon\mapsto x_{k+1}\) is then the same on every rung,
so the ratio of two rungs' path laws is a product of Gaussian ratios in
\(\varepsilon\) and no Jacobian of the Heun map enters any acceptance. This is
`adjoint_sde.tilt_placement: innovation`. Before it was configurable the tilt
was added after the predictor (`legacy_corrector`), which the \((L,Q)\) weights
do not describe exactly; that placement is kept only to resume old runs.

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
Both existing presets are corners of this square:

| Preset | \((\gamma,c)\) | \(s=c^2\gamma-1\) | What moves | \(T/T_0\) |
|--------|----------------|-------------------|------------|-----------|
| `score` (`score_tempering`) | \((\gamma,1)\) | \(\gamma-1\) | drift only | \(1/(2\gamma-1)\) |
| `noise` (`noise_tempering_edm`) | \((1/c^2,c)\) | \(0\) | variance only | \(c^2\) |
| `joint` (`joint_tempering`) | \((\gamma,c)\) | \(c^2\gamma-1\) | both, independently | \(c^2/(2c^2\gamma-1)\) |
| `thermal` | \(\bigl((1+c^2\beta)/(2c^2),\,c\bigr)\) | \((c^2\beta-1)/2\) | the thermostat half of the drift | \(1/\beta\) |

`thermal` is not a fourth law: its rungs are `score` or `joint` rungs written
by their temperature factor `beta_scale` and converted when the campaign is
parsed. (Along the band-pass direction the same preset sets
\(s=-\theta(\beta)\); see `docs/thermal_tempering.md` §3.)

There is no third tempering theory. Former `fdt_tempering` is `preset: noise`
with `noise_scale = sqrt(tau)`. Walker count `n_i` and `bias_sharing` are
layout on \(B_i\), not seed-law modes. Flatten family is `bias.method`
(`opes_explore` / `opes_metad` / `opes_expanded_score_pt` / `opes_composite`).

### The temperature of a rung

In the variance clock \(\tau=\sigma^2\) the reverse SDE is
\(dx=s_\theta\,d\tau^-+dW\). Half of that drift is transport, the
probability-flow ODE \(\tfrac12s_\theta\), which moves the noised law from one
noise level to the next; the other half, paired with the unit noise, is a
Langevin thermostat that holds the law at each level. For a harmonic mode of
data variance \(a\), \(s_\theta=-x/(a+\tau)\), and a sampler with drift
multiplier \(\kappa=1+s\) and noise scale \(c\) obeys

\[
\frac{dV}{d\tau}=\frac{2\kappa V}{a+\tau}-c^2
\quad\Longrightarrow\quad
V=T\,(a+\tau),\qquad \boxed{T=\frac{c^2}{2\kappa-1}}
\]

for every \(a\): each rung of the family has a fluctuation temperature, the
last column of the table.

- `noise` is the Einstein-relation ladder: variance \(\times\,\tau\), drift
  unchanged, \(T=\tau T_0\). It was the only corner this note used to call a
  temperature.
- `score` moves the drift at fixed variance and is at \(T=T_0/(2\gamma-1)\),
  not \(T_0/\gamma\): the multiplier acts on the transport half too, which has
  nothing to do with temperature. The scale diverges at \(\gamma=\tfrac12\).
  Measured on existing cells with the virial thermometer it holds for
  \(\sigma\) between 3 and 300 Å (mek1: 1.35, 1.73, 2.41 against 1.42, 1.80,
  2.50 at \(\gamma=0.852,\,0.779,\,0.700\)).
- `thermal` scales the thermostat half only: \(\kappa=(1+c^2\beta)/2\), so
  \(2\kappa-1=c^2\beta\) and \(T=T_0/\beta\) for every \(c\). A legacy rung
  \(\gamma\) is the thermal rung \(\beta=2\gamma-1\).

"Temperature" names that harmonic law. It is not the claim that a rung samples
\(p^{\beta}\): for an anharmonic model law no scaling of the score gives
marginals consistent with the forward diffusion (§2). The Radon–Nikodym weight
below is exact regardless, because it only compares two Gaussians in the
innovation.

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

### The gate: a ramp or a band

Where along the noise schedule a rung applies its tilt is a function
\(g(\sigma)\in[0,1]\) inside the direction, \(d_k=g(\sigma_k)\,h_kv_0\). It
depends on \(\sigma\) alone, so it never affects exactness; it sets the cost
\(Q=\sum_kg_k^2G_k\) and which modes the rung's temperature applies to.

`adjoint_sde.tempering_gate: {kind: band, sigma_off_below, sigma_off_above,
taper_log_width}` is 1 inside \([\sigma_{\mathrm{lo}},\sigma_{\mathrm{hi}}]\)
and exactly 0 outside, with an optional smoothstep of that width in
\(\ln\sigma\) at each edge. A mode's temperature is decided while \(\sigma^2\)
is comparable to its variance \(a\), so a floor heats the modes softer than it
and leaves the stiffer ones at \(T_0\):

\[
T(a)/T_0=1+\Bigl(\frac1\beta-1\Bigr)\frac{a}{a+\sigma_{\mathrm{lo}}^2} .
\]

At \(\beta=0.7\) and a floor of 0.3 Å that is 1.00 for a mode of rms 0.03 Å,
1.21 at 0.3 Å and 1.43 at 3 Å. `tempering_ramp.BandGateProfile` prices a band
from the same single \(\gamma=1\) rollout as below.

The legacy ramp (no `tempering_gate` key) is the opposite shape, strongest at
the lowest noise. A band gate refuses `schedule_power` and
`tempering_sigma_min` beside it, the latter because it means full tilt *below*
itself.

### The ramp is a per-campaign profile, not a constant

The drift a legacy rung applies is gated by
\(c(\sigma)=\left(\frac{\log\sigma_{\max}-\log\sigma}{\log\sigma_{\max}-\log\sigma_{\min}}\right)^{p}\),
and it enters the rung cost only through

\[
Q=\sum_k c_k^2\,G_k , \qquad G_k = h_k\lVert s_k\rVert^2 ,
\]

since \(Q_k=(d_k\cdot d_k)/h_k\) with \(d_k=c_kh_ks_k\). The geometry \(G_k\)
carries no ramp dependence, and at \(\gamma=1\) the drift shift
\((\gamma-1)c\,h\,s\) vanishes identically, so **one \(\gamma=1\) rollout under
\(p=0\) records every \(G_k\) and prices every candidate profile** with no
further sampling. That is what `evaluation.tps.tempering_ramp` does;
`scripts/measure_of3p_tempering_ramp.py` drives it.

Neighbour-swap acceptance then follows in closed form. For two fixed-variance
rungs sharing a \(Q\), the swap term of `_tempering_swap_log_path` collapses to
\(\delta=\Delta\gamma\,(L_j-L_i)\), and under rung \(g\) the linear statistic is
exactly \(L\sim\mathcal N((g-1)Q,\,Q)\). Hence
\(\delta\sim\mathcal N(-2\mathrm{KL},\,4\mathrm{KL})\) and

\[
\langle\min(1,e^{\delta})\rangle=\operatorname{erfc}\!\sqrt{\mathrm{KL}/2},
\]

which is 0.317 at one nat. `swap_acceptance_from_kl` implements this and the test
derives it by Monte Carlo on the real swap expression rather than asserting it.

**\(p=2\) does not transfer from Boltz to OF3p.** The exponent was tuned where
the schedule spans 3.44 log-\(\sigma\) units. OF3p spans 12.72 (2560 down to
0.00769), and stretching the same ramp over that range leaves \(c<0.1\) until
step 104 of 200. Measured on PF0708 with the step-20 ConforNet adapter
(3460 atoms, 200 steps, \(\sum_k G_k=2.65\times10^5\)):

| \(p\) | floor | mean \(c\) | steps with \(c\ge0.1\) | first such step | \(Q\) | \(n_{\mathrm{eff}}\) | KL/rung | acceptance |
|---|---|---|---|---|---|---|---|---|
| 2 | native (0.0077) | 0.200 | 48% | 104 | \(4.8\times10^4\) | 31 | 0.201 | 0.654 |
| 2 | 16 | 0.553 | 76% | 49 | \(1.8\times10^5\) | 90 | 0.750 | 0.387 |
| 2 | 160 | 0.726 | 86% | 28 | \(2.2\times10^5\) | 119 | 0.919 | 0.338 |

against the ConforNet ablation ladder (139 rungs, \(\gamma\in[0.60,1]\),
\(\Delta\gamma=0.002899\), 148 walkers). Note this is *not* the Boltz composite
ladder, which stops at \(\gamma=0.70\); rung cost goes as \(\Delta\gamma^2\), so
pricing an OF3p ramp against the Boltz ladder understates every KL by \(1.8\times\).

Two levers shape the ramp and they move \(c\) in **opposite** directions, which
is easy to get backwards. The ceiling `adjoint_sde.sigma_max` sets \(c=0\)
*above* itself, so lowering it deletes tempering from the head and *lowers*
average \(c\). The floor `adjoint_sde.tempering_sigma_min` sets \(c=1\) *below*
itself, so raising it lifts \(c\) over the bulk — and unlike a shallower \(p\) it
does so without flattening the high-\(\sigma\) roll-off the ramp exists to
provide. The floor takes its own key because `adjoint_sde.schedule_sigma_min`
already means the schedule truncation (`sigma_min_stop`) and changes which
sigmas are visited at all.

\(n_{\mathrm{eff}}=(\sum q_k)^2/\sum q_k^2\) over \(q_k=c_k^2G_k\) is reported
because the acceptance result above needs \(L\) to be a sum of many comparable
terms. It is *the suppressed ramp* that concentrates the statistic (31 of 200
steps), so this check reinforces the coverage requirement instead of trading
against it.

The adopted ConforNet profile is \(p=2\) (unchanged) with
`tempering_sigma_min: 160.0`, which lands at 0.919 nats per rung — the one-nat
target, and close to the ceiling \(Q\le\sum_kG_k\) puts at 1.115 nats for this
\(\Delta\gamma\). Live PF0708 rollouts at both ends of the ladder give
acceptance 0.338 at \(\gamma=1\) and 0.261 at \(\gamma=0.60\), both inside the
band, with \(n_{\mathrm{eff}}=119\) of 200 steps.

Those two ends differ because \(Q_{\mathrm{hot}}/Q_{\mathrm{cold}}=1.38\): the
score grows as the rung weakens it, so **uniform \(\Delta\gamma\) does not give
uniform KL**. Uniform spacing is still the right default — the alternative is
tuning 139 gaps against a geometry that has to be re-measured per target — but
it means the hot end is always the expensive end, and it is the end to check
when a ladder stops exchanging.

Uniformity in \(\gamma\) is the part worth being deliberate about. A ladder
densified by resampling a coarse survey on *row index* inherits that survey's
spacing, and the ConforNet source ladder ends on a \(0.70\to0.60\) step twice
the width of the rest. Densifying through it leaves rung pairs at
\(\Delta\gamma=0.005072\), which is \(4\times\) the cost of their neighbours:
2.81 nats, acceptance 0.094. One such pair is enough to cut the ladder in two.
`interpolate_score_ladder` therefore resamples against `score_scale` itself.

### Example ladder

```yaml
replicas:
  preset: noise
  exchange_interval: 1
  configs:
    - {kbt: 2.4943398, noise_scale: 1.000}
    - {kbt: 2.4943398, noise_scale: 1.002}
    - {kbt: 2.4943398, noise_scale: 1.004}
```

## 9. Multi-state pooling with MBAR

Sections 4 and 8 give each sample a weight against the base law, but they do
not say how to combine samples from rungs that overlap. The pooled FES writer used to normalize every rung to unit total mass before
pooling (`equal_rung_legacy` / `normalize_per_replica`). That gives a rung
that contributed almost nothing the same influence as one that carried the
run: a prior on the rungs, not an estimator. The statistically valid direct
readings are `opes_global` (shared Explore) and `opes_r0` (per-group MW);
equal-rung pooling is retained only as a labeled diagnostic. This section
states the multi-state estimator that is the rigorous reference, the
conditions under which it is valid, and what the run has to record for it
to be available at all.

### Reduced potentials are analytic here

Take the untempered unbiased path law \(P_1\) as the reference measure. Rung
\(i\) running under bias epoch \(b\) samples \(P_i e^{-\beta V_{i,b}}\), so its
density against the reference is

\[
\frac{\mathrm d\left(P_i e^{-\beta V_{i,b}}\right)}{\mathrm dP_1}
= e^{-\tilde u_{i,b}},
\qquad
\boxed{\tilde u_{i,b}(\mathbf X)=\log W_i(\mathbf X)+\beta V_{i,b}(\mathbf X)},
\qquad \tilde u_0\equiv 0,
\]

with \(\log W_i=\log(\mathrm dP_1/\mathrm dP_i)\) the §8 path weight. Reading
\(\tilde u\) as an MBAR reduced potential makes the base state vanish by
construction, and the shared \(-\log P_1(\mathbf X)\) never appears because
MBAR is invariant under a per-sample offset applied to every state. The
base-state weights are then

\[
w_n^{(0)}\;\propto\;\frac{1}{\sum_{i,b}N_{i,b}\,e^{\,f_{i,b}-\tilde u_{i,b}(\mathbf X_n)}},
\]

with \(\{f_{i,b}\}\) the solution of the Tan (2004) / Shirts and Chodera (2008)
convex problem
\(\Phi(f)=\sum_n\log\sum_k N_k e^{f_k-u_{kn}}-\sum_k N_k f_k\).

What makes this cheap rather than merely correct is §8. Evaluating
\(\tilde u_{i,b}\) at a sample drawn by rung \(j\neq i\) needs
\(\log W_i(\mathbf X_n)\), which is a rescoring of frozen noise: the four sums
\((E,L,Q,D)\) determine it at every \((\gamma,c)\). No trajectory is re-run,
re-scored through the network, or even retained. The full \(K\times N\)
cross-evaluation matrix comes from four floats per sample plus the bias.

Setting \(K=1\) recovers §4 exactly rather than approximately:
\(w_n\propto e^{\tilde u_i}=e^{\log W_i+\beta V_i}\), which is
`reweight_log_weights_for_samples`. That reduction is asserted in
`tests/test_mbar_states.py` and is the regression test that pins the sign
convention.

### `bias_scale` is applied by the estimator, not by the recorded sample

A rung with `bias_scale` \(=a\) runs under \(aV\) (the letter \(s\) is already
the drift shift of §8): `ScaledExploreBias` raises the OPES acceptance factor
to the power \(a\), so its stationary law carries
\(e^{-\beta aV}\). What the sample records is \(\beta V\) unscaled, because
`evaluate_bias_kbt` reads through the wrapper to the shared inner bias. Storing
the unscaled potential is the right choice, since the scale belongs to the rung
and one shared kernel set then serves every rung, and \(\tilde u_{i,b}\) above
multiplies it back in per state.

The per-replica estimator does not, and spends `explore_bias_kbt` as if it were
the whole log weight. On a rung with \(a\neq1\) it is therefore short by
\((a-1)\beta V\) per sample. Per-rung normalization cannot absorb that, because
the deficit depends on the configuration rather than being a constant offset:
the rung's reweighted ensemble is reshaped, not merely rescaled. Production
score-tempering ladders for chignolin, cryptic and 1a9u run \(a\) up to 1.6,
and OPES-Explore biases of several \(k_BT\) put the deficit in the same range
as the barriers being measured. `tests/test_bias_scale_reweighting.py` pins
both conventions and demonstrates the resulting bias on a Gaussian rung where
the answer is known in closed form. The per-replica estimator is left as it
is; MBAR is the fix.

### Direct OPES pooling policies

The sample log-factor is

\[
\log w_n=\log W_n+a_{r(n)}\,\beta V_{r(n)}(s_n),
\]

with \(\log W_n\) the §8 path weight and \(a_r\) the rung's `bias_scale`. How
those factors are pooled is a separate choice, exposed as
`resolve_pooling_policy` / `reweight_log_weights_pooled`:

| Policy | When it is valid | What it does |
|--------|------------------|--------------|
| `opes_global` | One shared Explore bank (global MW, or any path-tempering mode that deposits into one kernel set) | One self-normalization over every finite post-burn-in weight. The relative Girsanov scale across rungs is kept. |
| `opes_r0` | `n_walkers` / `bias_sharing: per_group` | Textbook single-state OPES SNIS on the untempered group's own samples. Other rungs get \(-\infty\). |
| `equal_rung_legacy` | Never the headline estimate | Per-rung `logsumexp` so every rung has unit total mass. A diagnostic of the old default; it promotes a low-ESS hot rung to the same influence as r0. |
| `mbar` | Path statistics present and overlap adequate | Multi-state mixture estimator of §9. The rigorous reference across tempered rungs. |

Burn-in for the SNIS policies is by each rung's own `mc_step` order, not by
position in the pooled dump. ESS is reported from the weights that actually
enter the histogram. The production resolver inspects `mw_bias_sharing` and
never silently substitutes equal-rung pooling.

Tube MW production cells default to `replicas.bias_sharing: per_group`: the
ten γ=1 walkers share one Explore bank, and each tempered rung deposits into
its own bank. `bias_sharing: global` is kept only so an MW run can be A/B'd
against a dense score-tempering ladder that uses one kernel set. A global
bank does not flatten r0: occupancy is the fraction of CV bins *visited by
γ=1 samples*, and kernels deposited at a distant CV (hot-rung pocket
distance of a few nm, σ ≈ 0.15 nm) do not contribute at the r0 well.

### ITRE (time-dependent Explore)

ITRE (Giberti, Cheng, Tribello & Ceriotti, *JCTC* **16**, 100 (2020)) is a
**sample unbiasing** method for a **time-dependent** CV bias. It is not a
tempering method and it does not touch OPES STATE kernels.

While \(V(s,t)\) is still depositing, the umbrella weight \(e^{\beta V(s)}\)
is missing a scalar offset \(c(t)\):

\[
w(t)\propto\exp\bigl(\beta[V(s(t),t)-c(t)]\bigr).
\]

ITRE solves \(c(t)\) from the trajectory (no CV grid). The implementation
(`tps_cofolding.evaluation.tps.itre`) discretizes time onto archived bias
snapshots and solves Eq. 13 of the paper in log space, one \(c(t)\) per
Explore-sharing group. Shared Explore / global MW is the cooperative-walker
case: one \(c_\Sigma(t)\) from every walker that sees the same kernel bank.
Per-group MW is independent ITRE on each bank.

ITRE supplies only the first factor below. Path tempering is still MBAR /
`log W`:

\[
w_{r,w}(t)
\propto
\exp\bigl(\beta[V_r(s,t)-c_r(t)]\bigr)
\times
W_r(\gamma_r,c_r).
\]

After `update_until` freezes deposition there is one epoch and ITRE reduces
to ordinary SNIS. On the MEK1 / 1a9u shmw cells, `fes.bias_epoch_stride` was
never set, so the only history is the surviving generation checkpoints
(typically 4–5 knots). Report those surfaces as a **first-pass, coarse-epoch**
ITRE estimate. Validity diagnostics written into the FES JSON:

- `itre_converged` / `itre_residual_max` — inner fixed-point residual
- `itre_stride_max_abs_df` — max \(|\Delta F|\) vs a stride-2 coarsening
- `mbar_overlap_min` — do not trust a pooled surface when this is \(\approx 0\)

STATE kernels answer “what FES does the **bias** currently believe?”
(r0 / group-0 bank on per-group runs). REWEIGHT + ITRE answers “what FES do
the **samples** imply after undoing \(V(t)\)?” MBAR answers “how should those
samples be pooled across **tempered rungs**?” Equal-rung pooling is appendix
only.

### Estimator hierarchy

Freeze then sample is the preferred production setup. Once deposition stops
(`update_until`), the bias is genuinely static, the run has one epoch, and the
epoch approximation below is not an approximation at all. `frozen_bias_kbt` is
recorded precisely so this case is identifiable after the fact.

Epoch MBAR is the fallback for runs that adapted throughout, and it buys back
the samples that a freeze would have discarded. Every path-tempering mode
deposits into one shared kernel set (`_build_shared_explore_stacks` for
`joint` and `noise` (including old `fdt_tempering` dumps), and
`_build_score_tempering_stacks` for `score_tempering`), so the
epoch dimension holds one kernel set per epoch rather than one per
\((i,b)\) pair, and rungs differ within an epoch only by their `bias_scale`.
States are the product \((\text{rung},\text{epoch})\).

Per-MC-step states were considered and rejected. One observation per state
leaves every \(N_k=1\), which is ill-conditioned, and it does not address the
underlying problem: the samples are not equilibrium samples of any of those
Hamiltonians, so refining the state grid does not make the estimator exact.

### When epochs are allowed

Treating an adaptive run as a sequence of fixed biases is wrong in principle.
The error is controlled by a tracking argument rather than by any property of
the bias alone. Writing \(\epsilon_t\) for the distance between the sampler's
law and the stationary law of the instantaneous bias, one sweep contracts the
old lag by the relaxation factor \(\rho\) and adds whatever the bias moved
meanwhile,

\[
\epsilon_{t+1}\le\rho\,\epsilon_t+\dot\delta_t
\quad\Longrightarrow\quad
\epsilon\lesssim\frac{\dot\delta}{1-\rho}\approx\dot\delta\,\tau_{\rm int}.
\]

The criterion is a ratio of timescales. A bias that lurches is acceptable if
the sampler relaxes faster still, and a bias that barely moves is not
acceptable if the sampler never decorrelates. Per epoch boundary,

\[
\hat\epsilon_b=\delta_b\,\frac{\tau_{\rm int}}{\Delta t_b},
\qquad
\delta_b=\beta\sup_{\mathrm{CV}}\left\lvert V_{b+1}-V_b\right\rvert ,
\]

with the supremum taken over occupied CVs (unvisited regions cannot contribute
lag), \(\Delta t_b\) the epoch length in MC steps, and \(\tau_{\rm int}\) the
slowest per-replica CV autocorrelation time by Sokal windowing. Worst case
across rungs is used rather than typical, since one stuck rung invalidates the
pooled estimate. `adiabaticity_report` emits \(\delta_b\), \(\hat\epsilon_b\),
their maxima, \(\tau_{\rm int}\) and an `adiabatic_ok` flag against a default
threshold of \(0.5\,k_BT\), and the report is written into the FES JSON so an
epoch-MBAR surface always carries its own validity check.

### Using it

MBAR is opt-in and the per-replica default is unchanged, so runs in flight keep
their outputs byte for byte.

```yaml
study:
  fes:
    estimator: mbar        # default: per_replica
    bias_epoch_stride: 200 # MC steps between archived kernel snapshots
```

Snapshots land in `bias_epochs/` in the run root rather than in a generation
directory, because `keep_last` prunes generations and an epoch's bias is needed
long after its generation is gone. They hold kernels only, so they are small.

The FES JSON gains `estimator`, `mbar_free_energies_kbt`, `mbar_ess_over_n`,
`mbar_overlap_min`, `mbar_n_states`, `mbar_n_samples_per_state`,
`mbar_converged`, `mbar_gradient_norm` and `adiabaticity`. When MBAR cannot be
honoured, because no resolved ladder reached the writer or the samples predate
the persisted statistics, the writer falls back to the per-replica estimator
and records `estimator_fallback_reason` rather than failing the run or quietly
producing a different surface. Read `mbar_overlap_min` before trusting the
result: a zero there means the ladder is broken and no estimator can repair it.

`scripts/mbar_fes_from_checkpoints.py` re-solves everything after the fact from
a finished run's CV dumps and `bias_epochs/`, with `--epoch-group` setting how
many archived snapshots collapse into one state. Epoch length is therefore an
analysis choice rather than a sampling choice.

### Showcase prod: Phase A → Phase B workflow

Publication-quality score-tempering FES for the showcase prod track uses a
**two-phase** design in the **same** cell directory
(`outputs/showcase_prod/{model}/{target}/opes_pt/`):

| Phase | YAML | Budget | Bias | FES |
|-------|------|--------|------|-----|
| **A (explore)** | `oneopes_*_score_tempering_prod.yaml` | 50k MC rounds | `update_until: null` — continuous deposition | Kernel-STATE 4-panel (diagnostic only) |
| **B (produce)** | `oneopes_*_score_tempering_prod_phase_b.yaml` | 100k total | Freeze at 50k (`update_until: 50000`) | MBAR on post-resume samples |

Phase B **resumes in place** (`checkpoint.resume: auto`) with the same seed,
integrator, barrier, pace, and replica ladder as Phase A. On resume, the driver
patches YAML `update_until` onto the restored OPES bias graph (checkpoint bias
state otherwise overrides YAML).

Submit Phase B only after Phase A reaches 50k:

```bash
bash scripts/slurm/submit_showcase_prod_phase_b.sh
```

Watchdog (`scripts/showcase_watchdog_status.py`) flags cells with
`ready_for_phase_b` when `step >= 50000` and no `spb_*` job is queued, and
gates Phase B on `path_eps_quadratic`, `replica_ladder`, `mbar_overlap_min > 0`,
and `adiabatic_ok`.

**Do not** use `scripts/slurm/submit_showcase_stage_b.sh` for prod continuation:
that script starts fresh directories under `outputs/showcase_stage_b/` with
different seeds and is not compatible with Phase A checkpoints.

### What cannot be retrofitted

The sufficient statistics are properties of the realized noise, and they are
gone once the path is. `ReplicaCVSample` stored only the collapsed
`log_path_weight` before this landed, so runs started earlier cannot be
upgraded by any amount of post-processing. MBAR applies to runs started or
resumed after the fields existed; everything else stays on per-replica pooling.

### Shared OPES deposit modes (optional)

Shared explore (path-tempering shared stacks, or MW with
`bias_sharing: global`) deposits kernels into one bank. MW
`bias_sharing: per_group` does not: each rung has its own bank, and only
the γ=1 walkers share the group-0 bank. By default
(`bias.params.deposit_weight_mode: vanilla`) every walker that hits a
given bank deposits with unit height; path weights enter only at
checkpoint reweighting (`estimator: per_replica`).

| Mode | Kernel height at deposit | When to use |
|------|--------------------------|-------------|
| `vanilla` (default) | 1 | PLUMED parity, existing runs, A/B baseline |
| `path_weight` | \(\exp(\log W_r)\) from generating rung | Encode path importance in the bias |
| `mbar_live` | \(\exp(w_{\mathrm{MBAR}}(\Omega))\) from rolling \(f_j,N_j\) | Closer kernel FES to sample MBAR |

`mbar_live` refreshes an on-the-fly MBAR solve every
`study.fes.mbar_live_refresh_interval` MC rounds (default: checkpoint interval).
Until `mbar_live_ready` (converged solve, overlap, ESS/n gate), deposition falls
back to `path_weight`. **Weighted and vanilla deposition require separate runs**
— one shared bank cannot be both.

Checkpoints can write **both** sample FES estimators when configured:

```yaml
study:
  fes:
    estimators: [per_replica, mbar]   # default: [per_replica] only
```

That yields `all_replicas_score_reweight_fes.json` and
`all_replicas_score_reweight_fes_mbar.json` without re-running. Compare kernel
`FES_from_State` (diagnostic) to the MBAR sample surface from a single vanilla
run, or compare banks across paired YAMLs from
`scripts/generate_stochastic_heun_dense_yamls.py --deposit-weight-modes vanilla,mbar_live`.

Limits: while bias is still updating, \(f_j\) drifts — MBAR-live heights are
non-stationary. Kernel merge loses per-path identity; weights are correct at
deposit time only, not retroactively updatable.

## 10. OPES-Expanded score-PT (one global bias, every rung and walker)

Sections 8 and 9 treat the score/noise ladder as a *sampling* device: each rung
runs its own tempered path law, and the tempered samples are pooled after the
fact (MBAR, or the `opes_global` SNIS of §4/§9). OPES-Expanded score-PT
(`bias.method: opes_expanded_score_pt`, `TorchOPESExpandedScorePT`) instead
treats the ladder as the **expansion** of an OPES-Expanded bias (Invernizzi,
Piaggi & Parrinello, *JCTC* 2020, arXiv:2007.03055): one analytic, adaptive
\(v(\mathbf X)\), shared by every rung and every walker
(`replicas.bias_sharing: global`), that biases the *union* of the ladder's
target laws toward equal visitation rather than merely reweighting samples
drawn under fixed, unbiased tempered laws.

### Expansion CV: the rung's own path weight

The expansion parameter \(\lambda\) is the ladder rung \(r\), i.e. the pair
\((\gamma_r,c_r)\) already resolved by `replica_config.resolve_tempering_params`.
The expansion CV at rung \(r\) is the §8 path weight, negated:

\[
\Delta u_r(\mathbf X) = -\log W_r(\mathbf X),
\qquad
\log W_r(\mathbf X) = \log W_{\gamma_r,c_r}(\mathbf X)
\]

computed from the same rescorable \((E,L,Q,D)\) sums every rung already
stores (`TPSPath.stat_sums`, `PathStatSums`). Rung 0 is the reference
\((\gamma_0,c_0)=(1,1)\), so \(\Delta u_0\equiv0\) identically. Because
\(W_r\) is an honest Girsanov density ratio between two Gaussian *proposal*
kernels, \(E_{P_1}[e^{-\Delta u_r}]=E_{P_1}[W_r]=1\) — there is no free energy
to learn at that expectation. Flipping the sign the other way,
\(E_{P_1}[e^{\Delta u_r}]=E_{P_r}[W_r]\), the (generally \(>1\), generally
unknown) second moment of the likelihood ratio: a genuine \(\Delta F_r\),
exactly analogous to the free-energy term OPES-Expanded estimates for
multicanonical or multi-umbrella targets, except here the target family is
the score/noise-tempering ladder rather than a temperature or window grid.

### The shared bias and its DeltaF update

With \(R\) rungs sharing one bias,

\[
\boxed{
v(\mathbf X) = -k_BT\,\log\!\left(\frac1R\sum_{r=1}^{R}
\exp\!\bigl(-\Delta u_r(\mathbf X)+\Delta F_r/k_BT\bigr)\right)
}
\]

which — writing \(\Delta u_r=-\log W_r\) — is
\(-k_BT\log\bigl(\frac1R\sum_r W_r(\mathbf X)\,e^{\Delta F_r/k_BT}\bigr)\): the
bias favors configurations that *any* rung's tempered law would find likely,
weighted by how poorly-explored (large \(\Delta F_r\)) that rung still is.
\(\Delta F_r\) is estimated online from committed TPS observations by the same
stochastic-approximation recursion as `TorchOPESExpanded`
(`opes_expanded_gpu.py`, PLUMED's `OPES_EXPANDED`), generalized here to path
observations rather than instantaneous CVs:

\[
\Delta F_r^{(n)} = -k_BT\,\log\!\left(
\frac{\sum_{k\le n} W_r(\mathbf X_k)\,e^{v_{n-1}(\mathbf X_k)/k_BT}}
     {\sum_{k\le n} e^{v_{n-1}(\mathbf X_k)/k_BT}}
\right).
\]

Each accepted-or-rejected TPS MC proposal contributes exactly one observation
\(\mathbf X_k\) — the *committed* path at that kMC tick, same semantics as
every other bias's `update()` call (§4) — regardless of which rung's walker
produced it: under `bias_sharing: global` every walker's proposal moves the
same shared \(\Delta F\) vector. Before the online estimator has seen its
first `observation_steps` proposals, \(v\equiv0\) and the Metropolis
acceptance factor is exactly 1, matching `TorchOPESExpanded`'s pre-init
behavior.

### MH acceptance and deposit use path stats, not a CV

Because \(v\) is a function of the path's \((E,L,Q,D)\) sums, not of a
terminal CV, `loop.tps_step` branches on
`as_expanded_score_pt_bias(opes_bias)`: when present, the Metropolis factor is
`expanded.compute_acceptance_factor_from_path_sums(sums_old, sums_new)` and the
per-tick deposit is `expanded.update_from_path_sums(sums_committed, mc_step)`
— `cv_fn` is not required (`bias.cvs: []` is the expected campaign shape) and,
if still supplied for FES dump columns, is not consulted for acceptance.
`replica_exchange.can_batch_cross_replica_shoots` returns `False` whenever any
replica's bias resolves to `TorchOPESExpandedScorePT`, since the cross-replica
batched shoot path only implements the CV-kernel batched-acceptance protocol;
v1 also requires `n_walkers: 1` per rung for the same reason (`run_tps_walkers`
does not yet propagate per-walker path sums). Under `bias_sharing: global`
every rung's slot resolves to the identical bias object
(`replica_exchange.deposit_bias_buckets` groups them into one bucket), so the
actual deposit happens once per MC round via
`_deposit_one_bucket → expanded.update_batch_from_path_sums`, not through each
replica's own `tps_step` call (which is passed `deposit_bias=False` for a
slot already covered by the shared bucket).

### Observation journal and reference-FES reweighting

Every bucket deposit also appends one `ExpandedObservationRecord` per walker
(`deposit_journal.append_expanded_observation_records`) — the path's
\((E,L,Q,D)\), rung \((\gamma_r,c_r)\), committed CV (if any), and
\(v(\mathbf X_k)/k_BT\) evaluated **before** that tick's \(\Delta F\) update —
parallel to but separate from the Gaussian `DepositRecord` (§ above), since
there is no kernel bank, height, or \(\sigma\) to record. `OneOPESRunState`
persists it in `expanded_journal` and checkpoints it the same way as
`deposit_journal` (`state.pt` payload plus an `expanded_journal.jsonl`
sidecar).

This journal is what makes the reference-FES estimator possible: exactly as
§4/§9's `opes_global` SNIS reduces to `explore_bias_kbt + log_path_weight` for
a fixed kernel bank, the expanded analogue is

\[
\boxed{\log w_k = v(\mathbf X_k)/k_BT + \log W_{r_k}(\mathbf X_k)}
\]

implemented as `deposit_journal.expanded_pt_reference_log_weights`, replaying
each journaled observation's \((E,L,Q,D)\) against the bias's **final**
(checkpointed) \(\Delta F\) — not the live, per-tick `v_kbt` the journal
stored, which is a moving target and only a deposit-time diagnostic. Replaying
against one fixed, converged \(\Delta F\) is what makes the SNIS weight
statistically valid, the same reason §9 insists on freezing an adaptive bias
before its samples are trusted. `deposit_journal.write_expanded_pt_reweight_fes`
bins those log-weights against each observation's terminal CV onto a 1-D grid
(reusing `oneopes_fes.compute_replica0_reweight_fes`'s KDE reweighting core)
and writes the `opes_expanded_pt`-labeled FES JSON — the expanded-bias
counterpart of `write_pooled_reweight_fes(..., estimator="opes")`.

### Composite flatten (local explore + path-weight expanded)

Rizzi OneOPES is this stack, not a third sampler. When
`bias.method: opes_composite` (alias `opes_composite_score_pt`), each
replica/group owns a **local** OPES-Explore kernel bank. Hot rungs
(`replica_idx >= multithermal_start_replica`, default 4) also attach a local
`TorchOPESExpanded` whose expansion coordinate is the path-weight surrogate
\(u_r = -\log W_r\) at that rung's \((\gamma_r, c_r)\), not physical energy.
Walkers on the same group share one `CompositeOneOPESBias` object
(`replicas.preset: score`, `replicas.mode: mw`,
`replicas.bias_sharing: per_group`). Cold rungs have `multithermal is None`.

Paper-primary analysis remains replica-0 reweight on the **leading explore**
term only. The full pooled composite weight, from every rung and walker, is

\[
\boxed{
\log w_n =
a_{r(n)}\,\beta V_{\mathrm{kernel},r}(s_n)
+ \beta V_{\mathrm{mt},r}(u_n)
+ \log W_{r(n)}(\mathbf X_n)
}
\]

with \(V_{\mathrm{mt}}\equiv 0\) on cold rungs. Replay uses
`deposit_journal.jsonl` plus `multithermal_journal.jsonl` via
`deposit_journal.composite_reference_log_weights` /
`write_composite_reweight_fes`. Sample-stream SNIS adds
`multithermal_bias_kbt` in `reweight_log_weights_for_samples`. MBAR
cross-eval uses `per_replica_composite_bias_kbt_fn` (per-group kernels).
Post-hoc menu: `scripts/replay_composite_fes_from_checkpoint.py`
(`--estimator state_replay|opes|mbar|composite|r0`).

Do not resume old **global** score-PT composite checkpoints into these roots.
`opes_steer_lambda > 0` is allowed on composite via the local CV kernel
(`evaluate_with_grad` delegates to `.kernel`); standalone
`opes_expanded_score_pt` stays path-level only. Physical OpenMM \(U\) as the
multithermal coordinate remains out of scope while `energy_backend: none`.

### Checkpoint and non-goals

`TorchOPESExpandedScorePT.state_dict()` / `from_state_dict()` round-trip
\(\Delta F\), the observation-window buffer, and `rct`, and are wired into
`physics/bias/checkpoint.py` alongside `TorchOPESBias` and `TorchOPESExpanded`.
Standalone `opes_expanded_score_pt` still requires `bias_sharing: global`.
The paper-faithful composite uses **per-group** local expanded objects
instead. Coordinate FKC steer on a path-stat-only expanded object (no CV
kernel sidecar) is out of scope. CV multi-umbrella augmentation (adding
\((s-s_{\mathrm{umb}})^2/2\sigma^2\) on a grid, PLUMED's `ECV_UMBRELLAS_LINE`
analogue) is designed but deferred. `deposition_mode=opescom` /
`batch_update` FKC deposition is a separate combined-target path and is
not wired into the TPS loop.

## 6. Code map

| Piece | Location |
|-------|----------|
| Drift shift \(s=c^2\gamma-1\) | `physics/tilt.drift_shift_scale` |
| Joint weight from stats | `physics/tilt.joint_tempering_log_weight_from_stats` |
| Churn noise scaling + per-step \(\log W_k\) | `backends/boltz/gpu_core.py` |
| Weight helper | `backends/boltz/edm_sampler.noise_tempering_log_increment` |
| Path accumulation | `evaluation/tps/kernel.TPSPath.step_logw` |
| Rescorable statistics | `TPSPath.step_score_linear/_quadratic`, `step_eps_quadratic`, `step_noise_dof` |
| Path sums \((E,L,Q,D)\) | `TPSPath.stat_sums`, `physics/tilt.PathStatSums` |
| Weight from path sums | `physics/tilt.joint_tempering_log_weight_from_sums` |
| MBAR solver | `physics/mbar.py` |
| Reduced potentials \(\tilde u_{i,b}\) | `evaluation/tps/mbar_states.py` |
| Bias epochs + adiabaticity | `evaluation/tps/bias_epochs.py` |
| Resolved ladder \((\gamma,c,\text{bias\_scale})\) | `evaluation/tps/replica_config.resolved_replica_ladder` |
| Post-hoc MBAR rebuild | `scripts/mbar_fes_from_checkpoints.py` |
| Shared explore deposit modes | `physics/bias/opes_gpu.py` (`deposit_weight_mode`) |
| MBAR-live deposit refresh | `evaluation/tps/mbar_live.py` |
| Dual checkpoint FES estimators | `study.fes.estimators` in OneOPES driver |
| TPS splice | `evaluation/tps/loop._splice_path` |
| \((\gamma,c)\) resolution | `evaluation/tps/replica_config.resolve_tempering_params` |
| Ladder cost + planning | `evaluation/tps/tempering_ladder.py` |
| Sample + FES | `evaluation/tps/oneopes_fes.py` |
| Config | `replicas.preset`: `score` / `noise` / `joint` (old mode names still parse) |
| OPES-Expanded score-PT bias | `physics/bias/opes_expanded_score_pt.TorchOPESExpandedScorePT` |
| Expanded MH + deposit wiring | `evaluation/tps/loop.tps_step`, `evaluation/tps/replica_exchange._deposit_one_bucket` |
| Expanded observation journal | `evaluation/tps/deposit_journal.ExpandedObservationRecord` |
| Expanded reference-FES reweight | `evaluation/tps/deposit_journal.expanded_pt_reference_log_weights` |
| Expanded reference-FES writer | `evaluation/tps/deposit_journal.write_expanded_pt_reweight_fes` |
| Expanded bias checkpoint node | `physics/bias/checkpoint.py` (`TorchOPESExpandedScorePT` node type) |
| Config | `bias.method: opes_expanded_score_pt` with `replicas.bias_sharing: global` |
| FKC steer resolution | `evaluation/tps/fkc_steer.resolve_steer_bias` |
| FKC steer RN / guide | `evaluation/tps/opes_steer_rn`, `evaluation/tps/opes_steer` |

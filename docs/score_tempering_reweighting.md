# Score-tempering with path-space reweighting

Derivations for the `replicas.mode: score_tempering` OneOPES mode: a per-replica
scaling of the Boltz diffusion **score** during path generation, combined with a
per-path **Girsanov importance weight** that maps the tempered samples back to
the base generative model $p_\theta$ for the free-energy surface (FES).

This is the score-space analogue of `thermal_tempering` (documented in
[boltzmann_sampling.md](boltzmann_sampling.md) and
`notes/pathwise_boltzmann_tps_mh.tex`). Where thermal tempering ladders a
*physical energy* $U$ and reweights with $e^{\beta_i V + (\beta_i-\beta_0)U}$,
score tempering ladders the *generative process* and reweights with a path
likelihood ratio.

> A formal LaTeX version with PDF output
> (`notes/score_tempering_reweighting.tex`) mirrors this note for parity with the
> other `notes/` derivations.

---

## 1. Setup and notation

A single reactive path is the full reverse-diffusion trajectory

$$
\mathbf{X} = (X_0, X_1, \dots, X_N), \qquad x_N \equiv \text{terminal structure},
$$

produced by ancestral reverse-diffusion transitions. In EDM/DDPM ancestral form
each stochastic reverse step is Gaussian:

$$
X_{k+1} \mid X_k \;\sim\; \mathcal{N}\!\big(\mu_k(X_k),\, \sigma_k^2 I\big),
\qquad
X_{k+1} = \mu_k(X_k) + \sigma_k\, z_k,\quad z_k\sim\mathcal N(0,I).
$$

The **base** path law factorizes as

$$
P_{\text{base}}(\mathbf X) = p(X_0)\prod_{k=0}^{N-1} K_k(X_{k+1}\mid X_k),
\qquad
K_k(x'\mid x) = \mathcal N\!\big(x';\, \mu_k(x),\, \sigma_k^2 I\big).
$$

A **score-scaled** process with factor $\gamma$ modifies the drift/mean
$\mu_k \to \mu_k^{\gamma}$ while keeping the same per-step covariance
$\sigma_k^2 I$; its kernels are $K_k^{\gamma}$ and its law $P^{\gamma}$.

Symbols used below map to the Boltz sampler (`gpu_core.py`):

- $D = D(x)$: denoiser output (the $\hat x_1$ / score-related prediction).
- $t_{\hat{}}$ (`t_hat`), $\sigma_t$ (`sigma_t`): pre/post noise levels of a step.
- $a \equiv \sigma_t / t_{\hat{}}$ (the EDM blend coefficient).
- churn noise variance `noise_var` $=\eta^2(t_{\hat{}}^2-\sigma_{t-1}^2)$.

---

## 2. Why endpoint energy weights are not enough (idealized power tempering)

If score scaling produced *exactly* the power-tempered distribution

$$
q_\gamma(x) \propto p(x)^{\gamma},
$$

then the endpoint density ratio would be closed-form,

$$
\frac{p(x)}{q_\gamma(x)} \propto p(x)^{\,1-\gamma},
$$

and for a Boltzmann model $p_\beta(x)\propto e^{-\beta U(x)}$ with
$\beta' = \gamma\beta$ the self-normalized weights would be

$$
\boxed{\,w_i = \exp\!\big[-(\beta-\beta')\,U(x_i)\big]\,},
\qquad
\bar w_i = \operatorname{softmax}_i(\ell_i),\quad \ell_i = -(\beta-\beta')U(x_i).
$$

**But this is exact only if the scaled-score sampler truly samples $p_{\beta'}$**,
which score scaling of a finite-step diffusion generally does **not**. The score
of $p^\gamma$ is $\gamma\nabla\log p$, so scaling the score by $\gamma$ *targets*
$p^\gamma$ only in the continuous-time, exact-score limit. For a real
discretized sampler the endpoint law is some $r_\gamma \neq p^\gamma$, so exact
reweighting must use the likelihood ratio of the **actual sampling process**, not
an assumed endpoint power law.

(Direction: $\gamma<1$ flattens/heats — more endpoint spread; $\gamma>1$ sharpens/cools.
Heating is preferred; cooling then reweighting to a warmer target is
statistically hard because the cold sampler rarely visits high-energy regions.)

---

## 3. Exact path-space reweighting (Radon–Nikodym / Girsanov)

Reweight the **process**, not the endpoint. For a trajectory drawn from the
scaled sampler, the exact importance weight back to the base process is the
product of per-step transition ratios:

$$
W[\mathbf X] \;=\; \prod_{k=0}^{N-1}
\frac{K_k(X_{k+1}\mid X_k)}{K_k^{\gamma}(X_{k+1}\mid X_k)} .
$$

Because base and scaled steps share the **same covariance** $\sigma_k^2 I$, the
Gaussian normalization constants cancel and

$$
\boxed{\;
\log W = -\tfrac12 \sum_{k=0}^{N-1} \frac{1}{\sigma_k^2}
\Big(\big\|X_{k+1}-\mu_k\big\|^2 - \big\|X_{k+1}-\mu_k^{\gamma}\big\|^2\Big)
\;}
$$

Then endpoint observables satisfy the change of measure

$$
\mathbb{E}_{\text{base}}[A(X_N)]
= \mathbb{E}_{\gamma}\!\big[\,W[\mathbf X]\,A(X_N)\,\big]
\;\approx\;
\frac{\sum_i W_i\, A(X_N^{(i)})}{\sum_i W_i}.
$$

This restores the **base model distribution** $p_\theta$ (the law of the original
diffusion), even though the scaled endpoint law is not $p^\gamma$. Requirements:

- Retain trajectories, or accumulate $\log W$ online during generation (endpoints
  alone are insufficient unless both endpoint densities are evaluable).
- Every reweighted step must have $\sigma_k^2 > 0$. A deterministic step with
  differing base/scaled maps makes the path measures singular — stop at $t=\epsilon$,
  use a noise floor, or use the **same** map on that step (see §4).
- Monitor effective sample size
  $\mathrm{ESS} = (\sum_i W_i)^2 / \sum_i W_i^2$; weight degeneracy can be severe.
- Reweighting returns $p_\theta$, **not** the physical Boltzmann distribution
  (that would require a separate energy reweight / energy backend, orthogonal here).

---

## 4. Application to Boltz Path A (EDM churn step)

The production Boltz reverse step (`_single_forward_step_core`) is a
churn + ODE-step EDM update, **not** a bare ancestral Gaussian. We must recast it
carefully so that §3's same-covariance property holds.

### 4.1 The churn step and the entanglement problem

With churn noise $\epsilon$ and $x_{\text{noisy}} = x_k + \epsilon$,

$$
v = \frac{x_{\text{noisy}} - D}{t_{\hat{}}},\qquad
x_{\text{next}} = x_{\text{noisy}} + \text{step\_scale}\,(\sigma_t - t_{\hat{}})\,v .
$$

Using $a=\sigma_t/t_{\hat{}}$ and step\_scale $=1$ this simplifies to

$$
x_{\text{next}} = a\,x_{\text{noisy}} + (1-a)\,D
= a\,x_k + (1-a)\,D + a\,\epsilon .
$$

**Naively scaling the velocity** $v\to\gamma v$ gives coefficient
$[1+\gamma(a-1)]$ on $x_{\text{noisy}}$, so the effective noise term becomes
$[1+\gamma(a-1)]\,\epsilon$ — i.e. **scaling $\gamma$ changes the covariance too**.
The normalizers would no longer cancel and the clean $\log W$ of §3 would not apply.

### 4.2 Fix: ancestral form, scale only the denoise correction

Write the step in explicit ancestral $(\text{mean}, \text{noise})$ form, treating
the denoiser output $D$ as the mean function and separating the injected noise:

$$
\mu_k = x_k + (1-a)\,(D - x_k),
\qquad
\sigma_k^2 = a^2\,\texttt{noise\_var},
\qquad
X_{k+1} = \mu_k + \sigma_k z_k .
$$

Apply the score scaling to the **denoise-correction of the mean only**, leaving
$\sigma_k$ fixed:

$$
\boxed{\;\mu_k^{\gamma} = x_k + \gamma\,(1-a)\,(D - x_k)\;}
\qquad\Longrightarrow\qquad
\Delta\mu_k \equiv \mu_k^{\gamma}-\mu_k = (\gamma-1)(1-a)(D-x_k).
$$

Now base and scaled share $\sigma_k$, so §3 applies exactly.

### 4.3 The per-step increment

The realized frame is generated by the **scaled** process,
$X_{k+1} = \mu_k^{\gamma} + \sigma_k z_k$, hence
$X_{k+1}-\mu_k^{\gamma} = \sigma_k z_k$ and
$X_{k+1}-\mu_k = \sigma_k z_k + \Delta\mu_k$. Substituting into §3:

$$
\log W_k
= -\frac{1}{2\sigma_k^2}\Big(\|\sigma_k z_k + \Delta\mu_k\|^2 - \|\sigma_k z_k\|^2\Big)
= -\frac{z_k\cdot \Delta\mu_k}{\sigma_k} - \frac{\|\Delta\mu_k\|^2}{2\sigma_k^2}.
$$

$$
\boxed{\;
\log W_k = -\frac{z_k\cdot\Delta\mu_k}{\sigma_k} - \frac{\|\Delta\mu_k\|^2}{2\sigma_k^2},
\qquad \Delta\mu_k = (\gamma-1)(1-a)(D-x_k)
\;}
$$

Properties:

- **Girsanov structure**: a linear-in-noise term (mean zero, either sign — this
  is what makes it a genuine reweight, not a monotone penalty) minus a quadratic
  drift term. $\mathbb E[\log W_k] = -\|\Delta\mu_k\|^2/(2\sigma_k^2)\le 0$ is a
  per-step KL. This is the EDM analogue of `girsanov_log_increment_kappa`
  (`edm_sampler.py`).
- **$\gamma=1 \Rightarrow \Delta\mu_k=0 \Rightarrow \log W_k=0$** and identical
  trajectories (exact-parity regression guard).
- **Deterministic final step** ($\sigma_k=0$, `sigma_t=0`): set $\gamma=1$ there so
  $\Delta\mu=0$ and the step contributes $0$, avoiding the singular measure.
- **SE(3) augmentation** (Haar rotation $R$, translation $t$) is $\gamma$-independent
  and identically distributed under base/scaled, so it cancels and never enters $\log W$.
- Computable at generation time from $(z_k,\,\Delta\mu_k,\,\sigma_k)$ with **no extra
  denoiser call** ($D$ is already computed for the step).

---

## 5. Combining with TPS shooting (detailed balance)

Samples are not i.i.d. draws from the sampler; they come from a TPS Markov chain
over path space. We show the tempered target is well defined.

**Shooting move.** Pick shoot index $k\sim\text{Unif}\{1,\dots,L-1\}$; keep the
prefix $X_{0:k}$; regenerate the suffix from $x_k$ with the scaled kernel $K^\gamma$.
The proposal density is

$$
Q(\mathbf X' \mid \mathbf X) = \frac1L\; P_{K^\gamma}(\text{suffix}' \mid x_k),
\qquad
Q(\mathbf X \mid \mathbf X') = \frac1L\; P_{K^\gamma}(\text{suffix} \mid x_k).
$$

For a target $\pi(\mathbf X)\propto P_{K^\gamma}(\mathbf X)\,B(\mathbf X)$ where
$B = (\text{OPES bias})\times(\text{reactivity indicator})$ and the path law
factorizes over prefix/suffix, the Metropolis ratio collapses:

$$
\frac{\pi(\mathbf X')\,Q(\mathbf X\mid\mathbf X')}{\pi(\mathbf X)\,Q(\mathbf X'\mid\mathbf X)}
= \frac{P_{K^\gamma}(\text{pre})P_{K^\gamma}(\text{suf}')\,B(\mathbf X')\;P_{K^\gamma}(\text{suf})}
       {P_{K^\gamma}(\text{pre})P_{K^\gamma}(\text{suf})\,B(\mathbf X)\;P_{K^\gamma}(\text{suf}')}
= \frac{B(\mathbf X')}{B(\mathbf X)} .
$$

So with suffix proposals from $K^\gamma$ and the **pure OPES/reactivity
acceptance** $B(\mathbf X')/B(\mathbf X)$ (no proposal correction), replica $i$'s
stationary distribution is

$$
\boxed{\;\pi_i(\mathbf X) \;\propto\; P^{\gamma_i}(\mathbf X)\,\cdot\,(\text{OPES bias})\,\cdot\,\mathbb 1_{\text{reactive}}\;}
$$

This is the intended **tempered target**. (Contrast: adding the Girsanov ratio
*into* the acceptance instead would cancel $P^{\gamma}$ and preserve the base
target — the alternative "proposal-only" regime, not used here.)

**Cumulative weight under splicing.** The path weight is over the whole
trajectory, $\log W[\mathbf X]=\sum_k \log W_k$, but shooting only regenerates a
suffix. Store the per-step $\log W_k$ on the path; maintain the running total, and
on an accepted shoot at $k$ replace the suffix contribution
($\sum_{j\ge k}$ old $\to$ new). At $\gamma=1$ steps this is identically zero, so
prefixes generated at base cost nothing.

---

## 6. Pooled reweighting back to base

Replica $i$ endpoints are distributed as
$\pi_i \propto P^{\gamma_i}\cdot e^{-V/k_BT_0}\cdot \mathbb 1_{\text{reactive}}$
(OPES-explore biases *down* by $V$; stored `explore_bias_kbt` $= V/k_BT_0$). The
target for the FES is the **base reactive ensemble**
$\pi_\star \propto P_{\text{base}}\cdot \mathbb 1_{\text{reactive}}$. The reactivity
indicator is common to both and drops out; the per-sample log-weight is

$$
\boxed{\;
\log w^{(i)}
= \underbrace{\texttt{explore\_bias\_kbt}}_{\text{undo OPES bias, }+V/k_BT_0}
\;+\; \underbrace{\log W_i}_{\text{path: scaled}\to\text{base}}
\;}
$$

which slots directly into the existing FES pipeline
(`reweight_log_weights_for_samples` $\to$ `fes_reweight_grid_kbt`):

$$
F(g)/k_BT = -\log\sum_i \exp\!\Big(\log w^{(i)} - \tfrac12\|(g-s_i)/\sigma\|^2\Big),
\qquad \text{then } F \mathrel{-}= \min_g F.
$$

**Pooling caveat (same as thermal mode).** Concatenating all replicas and doing
one `logsumexp` ignores the per-replica free-energy offsets $Z_i$
(each $\log W_i$ is defined up to the replica's own normalizer). This is the
standard single-ensemble reweighting approximation already used by
`thermal_tempering`; it is exact per replica and a good approximation when
neighboring $\gamma_i$ overlap well. The rigorous multi-ensemble combination is
**MBAR/WHAM** (future work). For an unbiased-by-construction fallback, use only
the $\gamma=1$ replica (needs no path weight) and rely on the hotter replicas via
exchange.

**ESS / diagnostics.** Report per-replica and pooled
$\mathrm{ESS}=(\sum_i w_i)^2/\sum_i w_i^2$ (`effective_sample_size_np`). A collapsing
ESS signals too-aggressive $\gamma$ spacing.

---

## 7. Summary of the estimator

For each replica $i$ with score scale $\gamma_i$:

1. Generate suffixes with $\mu^{\gamma_i}$ (scale the denoise correction; keep $\sigma_k$).
2. Accumulate $\log W_i = \sum_k \big[-z_k\cdot\Delta\mu_k/\sigma_k - \|\Delta\mu_k\|^2/(2\sigma_k^2)\big]$.
3. Accept shoots with the pure OPES/reactivity factor (tempered target).
4. Store `log_path_weight` $=\log W_i$ on each collected endpoint sample.
5. FES weight $\log w^{(i)} = \texttt{explore\_bias\_kbt} + \log W_i$; pool all replicas.

Result: a base-model $p_\theta$ FES that borrows exploration from the score-heated
replicas, with $\gamma=1$ giving exactly the current behavior.

---

## 8. Code map

| Object | Location |
|--------|----------|
| Reverse step / ancestral recast + $\mu^\gamma$ | `src/tps_cofolding/backends/boltz/gpu_core.py` `_single_forward_step_core`, `generate_segment` |
| Per-step $\log W_k$ helper | new `girsanov_log_increment_edm` (mirror `girsanov_log_increment_kappa`, `core/inference/edm_sampler.py`) |
| Path weight state / splice | `evaluation/tps/kernel.py` (`TPSPath`), `backends/base.py`, `evaluation/tps/loop.py` `_splice_path` |
| Per-replica $\gamma$, mode | `evaluation/tps/replica_config.py`, `evaluation/tps/studies/oneopes.py`, `evaluation/tps/replica_exchange.py` |
| Sample field `log_path_weight` | `evaluation/tps/oneopes_fes.py`, `evaluation/tps/oneopes_checkpoint.py` |
| Reweight consumption | `evaluation/tps/oneopes_fes.py` `reweight_log_weights_for_samples`, `physics/bias/opes_postprocess/fes_reweight.py` |

# Controlled latent-noise Heun MH

## Contract

Probability remains on the stored TPS latents

\[
\xi=(x_0,\{\Delta W_m\}),\qquad x_{m+1}=F_0(x_m,\Delta W_m),
\]

where `F0` is the single stochastic-Heun predictor/corrector map.  A guide is
**not** an `extra_shift` of the coordinates.  It changes only the proposal law
of the Brownian increment,

\[
p_m(\Delta W)=\mathcal N(0,Q_m),\qquad
q_m^u(\Delta W\mid\mathcal F_m)=\mathcal N(u_m,Q_m).
\]

The realised increment is

\[
\Delta W_m=u_m+\varepsilon_m,\qquad \varepsilon_m\sim\mathcal N(0,Q_m),
\]

and that same `Delta W` is passed through the ordinary Heun predictor and
corrector.  The exact finite-step proposal correction is therefore evaluated
on the sampled latent itself,

\[
\Lambda_m=\log\frac{p_m(\Delta W_m)}{q_m^u(\Delta W_m)}
=-u_m^TQ_m^{-1}\Delta W_m+\frac12u_m^TQ_m^{-1}u_m.
\]

No inverse Heun map and no coordinate-space Heun determinant are required.
The previous `extra_shift`/Euler-Girsanov interpretation is not a valid
coordinate transition density for Heun because the corrector velocity depends
on the same `Delta W` used in the predictor.

The common target for unguided and guided kernels is

\[
\Pi(\xi)\propto p(x_0)\prod_m p_m(\Delta W_m)
\exp[-\beta V(\zeta(x_L(F_0(\xi))))]\,\chi_{\rm reactive}(\xi).
\]

Unguided shooting has `u=0` and `Lambda=0`.  Guided shooting, FKC/OPES steer,
CV-BE and guided regrow use `u != 0` and retain the exact latent ratio.  Thus a
mixture can target the same `Pi` rather than assigning a different latent
target to every guided coordinate map.

## Tempering statistics

Existing score/noise-tempering sufficient statistics are evaluated on the
centered fluctuation

\[
\varepsilon_m=\Delta W_m-u_m,
\]

not on the guided mean.  Guidance and score/noise tempering are distinct
proposal channels.

## Terminal CV-BE

The terminal proposal remains

\[
s^\star\sim q_{\rm BE}(\cdot\mid s),
\]

with the live OPES state-FES drift.  The suffix controller supplies the latent
noise mean

\[
u_m=\lambda_m J_m^T(J_mJ_m^T+\epsilon I)^{-1}
[s^\star-\zeta(\hat x_m)].
\]

Because the endpoint is a soft hit, `s_actual != s_star` in general.  The
look-ahead is therefore retained as auxiliary state `s_dagger`.  For the joint
proposal used by the current implementation,

\[
\log A=
-\beta[V(s_{\rm actual})-V(s)]
+\log q_{\rm BE}(s^\dagger_{\rm old}\mid s_{\rm actual})
-\log q_{\rm BE}(s^\star\mid s)
+\Lambda(\xi^\star;s^\star)-\Lambda(\xi;s^\dagger_{\rm old}).
\]

There is one forward suffix generation and no ghost reverse suffix.
`path_mh_log_ratio_fn` is not an additional term for this move.

## Integration rules

- `guide_fn(x, step)` means the Brownian-increment mean `u`, never a coordinate
  `extra_shift`, for production stochastic-Heun TPS.
- `step_eps` stores the realised `Delta W`, including `u`.
- `step_tilt_logw` stores exact `log p(Delta W)/q_u(Delta W)`.
- FKC/OPES steering keeps the existing `Lambda_new - Lambda_old` acceptance
  structure; only the meaning of `Lambda` changes to the exact latent ratio.
- cSMC keeps `log G = Lambda - Delta V/kBT`; this is the standard guided-SMC
  `G dM/dQ` construction.
- A Brownian tube around a guided path must refresh centered
  `epsilon=Delta W-u`, then reconstruct `Delta W'=u'+epsilon'` before replay.
  Refreshing raw guided `step_eps` as though it were mean-zero is invalid.
- Guided regrow must likewise score stored realised increments with the exact
  latent Gaussian ratio.

## Tests

At minimum lock:

1. `log_rn_increment(u, Delta W, q)` equals the closed-form Gaussian
   `log p/q_u`.
2. Guided and unguided Heun use the same deterministic map for a fixed realised
   `Delta W`.
3. Joint CV-BE log acceptance is antisymmetric under swapping old/new state and
   proposal roles.
4. A mixture of unguided and guided proposals with the latent RN targets the
   same toy `Pi`; omitting the RN fails the same test.
5. The old Heun omitted-logdet diagnostic remains as a guard against
   reintroducing coordinate-space Euler Girsanov.

## Current branch caveats

The first implementation stores `s_dagger` as runtime path metadata.  It must
be promoted to checkpoint-persistent `TPSPath` or `ReplicaState` state before
restart-exact production use.  Guided Brownian-tube centering and the manual
regrow RN implementation must also be audited before the draft PR is merged.

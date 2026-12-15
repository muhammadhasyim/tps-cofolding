# Concepts

This page explains what the sampler does: what a path is, how the shooting move changes it, what the five methods
add, and how the stored samples are weighted back to the model. The formulas are those of the code; the module
that implements each part is named in brackets.

## Paths and sampler inputs

Boltz-2 generates a structure with Algorithm 18 of AlphaFold 3, a stochastic sampler over a decreasing schedule
of noise levels `sigma_0 > sigma_1 > ... > sigma_S` (`tps_cofolding.diffusion`). Step `k` takes the coordinates
`x_k` to `x_{k+1}`: it centres the atoms and applies a random rotation `R_k` and translation `t_k`, adds noise
`eps_k = tau_k z_k` with `z_k ~ N(0, I)` (zero on the last, deterministic steps), calls the denoiser `D` at the
raised noise level and takes an Euler step towards its output:

    x_hat = (x_k - centre) R_k + t_k + eps_k,      x_{k+1} = x_hat + eta (sigma_{k+1} - t_hat_k) (x_hat - D(x_hat, t_hat_k)) / t_hat_k

The **sampler inputs** of one structure are the initial noise `x_0`, the injected noise `z_k` and the frames
`(R_k, t_k)` of every step. Given the model input (sequence, ligands, alignment) and the trunk features, the final
structure is a deterministic function of the sampler inputs. A **path** is one integration: the sampler inputs
together with every intermediate `x_k` (`tps_cofolding.tps.path`). The distribution of the sampler inputs is a
product of standard Gaussians and random rigid motions, and pushing it through the sampler gives the distribution of
structures the model has learned, `p(x)`.

The analytic double well (`tps_cofolding.backends.toy`) has the same sampler with a denoiser known in closed form;
every method runs on it in seconds and its exact distribution is known.

## The shooting move

Transition path sampling runs a Markov chain whose states are paths (`tps_cofolding.tps.shooting`,
`tps_cofolding.tps.shoot_index`). One shooting move:

1. draws a shooting index `j` from the noise levels (independently for each walker when `study.independent_shoot_index` is true): with `study.shoot_index_mode: edm`, `j = 0` is drawn with point mass `study.shoot_p_zero` (default 0.02) and otherwise `ln(sigma_j / sigma_data) ~ N(-1.2, 1.5^2)` (`sigma_data` is 16 for a molecule);
2. keeps the path up to step `j` (or refreshes the initial noise `x_0` with correlation `rho` when `j = 0`);
3. refreshes the suffix sampler inputs from `j` on with one correlation `rho` (`study.pcn.rho`, 0.8 in the paper): under `study.pcn.augmentation: pcn` (default), the 4D quaternion Gaussian `g_k ~ N(0, I_4)` generating `R_k` and the translation `t_k` are refreshed by pCN (`g' = rho g + sqrt(1 - rho^2) xi_g`, `t' = rho t + sqrt(1 - rho^2) xi_t`), and each noisy step's base draw is co-rotated into the new step frame before mixing (`z' = rho (z R_old^T R_new) + sqrt(1 - rho^2) xi`);
4. regenerates the steps from `j` on (using active-walker ragged batching when walkers draw independent indices `j_r`).

The refresh leaves the Gaussian distribution of the sampler inputs unchanged and is reversible with respect to it.
Without a bias every proposal is therefore accepted, and the chain samples `p(x)` with correlated successive
structures (a small `j` regenerates almost the whole path, a late `j` only polishes it). With a bias `V(s)` on
collective variables `s(x)` of the final structure, the move is accepted with probability `min(1, exp(-Delta V /
kT))` (`tps_cofolding.tps.metropolis`); the chain then samples `p(x) exp(-V(s(x)) / kT)`.

A full regeneration (`study.reshuffle_prob`) draws new sampler inputs for the whole path; independent generation
consists of full regenerations only. A **walker** is one chain; a **replica** is a group of walkers that share a
sampling target. A **round** moves every walker once (`tps_cofolding.tps.round`), deposits into the biases and,
in a ladder, attempts exchanges between replicas.

## The five methods

| Method | Campaign | What it does |
|---|---|---|
| Independent generation | `bias.method: none`, `study.reshuffle_prob: 1.0` | every round draws every path afresh: independent samples of `p(x)`, the reference the other methods are measured against |
| OPES MetaD | `bias.method: opes_metad` | shooting moves under an OPES bias on one or two collective variables that converges to a chosen target distribution, flattening the landscape up to a barrier (`bias.params.barrier`) |
| OPES Explore | `bias.method: opes_explore` | the same with the exploratory variant of OPES, which builds its bias from the distribution of the biased samples and spreads faster |
| Composite MetaD | `bias.method: opes_composite`, `bias.params.kernel_method: opes_metad` | a score-tempered ladder of replicas with replica exchange, an OPES MetaD bias on the collective variables of every replica, and a multithermal bias on the path weight of the higher replicas |
| Composite Explore | `bias.method: opes_composite`, `bias.params.kernel_method: opes_explore` | the same with OPES Explore |

**OPES** (on-the-fly probability enhanced sampling; Invernizzi and Parrinello) estimates the distribution of the
collective variables with a bank of Gaussian kernels deposited along the run and sets the bias from it
(`tps_cofolding.enhanced.opes`). The implementation gives the numbers of PLUMED's `OPES_METAD` and
`OPES_METAD_EXPLORE` and reads and writes PLUMED's state files. Each walker deposits a kernel every
`bias.pace` rounds, weighted by its path weight (`bias.params.deposit_weight_mode: path_weight`). Two optional
rules stop the deposits: the occupancy freeze (`study.occupancy_freeze`, once the samples of replica 0 have visited
enough of the range of the first collective variable) and the convergence freeze (`study.opes_convergence_freeze`).

**Score tempering** (`tps_cofolding.enhanced.tempering`, `tps_cofolding.diffusion.step`) gives every replica `k` a
score scale `gamma_k` (and a noise scale `c_k`). A tempered replica changes only the distribution of the injected
noise, `eps_k -> c eps_k + (c^2 gamma - 1) d_k`, along a direction `d_k` that depends on the path before step `k`
(`adjoint_sde.tempering_direction`; `prefix_velocity` in the paper). With `gamma < 1` the replica samples a
broader distribution than the model. Because every replica pushes its noise through the same map, the ratio of
the path densities of two replicas is a product of Gaussian ratios; the path stores four sums per path from which
the log path weight `ln W(gamma, c)` of any replica follows in closed form (`enhanced.tempering.path_weight`).

**Replica exchange** (`tps_cofolding.enhanced.replica_exchange`) swaps the paths of neighbouring replicas in
even-odd sweeps every `replicas.exchange_interval` rounds, accepted with the ratio of their path weights and
biases. The **multithermal bias** (`tps_cofolding.enhanced.composite.multithermal`) is OPES Expanded over a
temperature ladder applied to the surrogate energy `-ln W` of the higher replicas (from
`bias.params.multithermal_start_replica` on, up to `replicas.configs[].multithermal_temp_max`); it widens what
those replicas visit. Only replica 0 (`gamma = c = 1`) samples the model, and the landscape is read from it.

## Weighting the samples back to the model

Every stored sample `n` carries what is needed to weight it towards the unbiased, untempered model: the bias it
was drawn under, its replica and its path sums (`tps_cofolding.analysis.weights`, `tps_cofolding.reweighting`). An
average under the model is `<A> = sum_n w_n A_n / sum_n w_n`, and three estimators of `w_n` are used:

| Estimator | Used for | Weight |
|---|---|---|
| `uniform` | independent generation | `ln w_n = 0` |
| `epoch_mbar` | a run under one OPES bias that still moved after burn-in | the deposit journal is replayed to rebuild the bias at ten epochs evenly spaced in rounds; each epoch (and the frozen bias) is one thermodynamic state, and MBAR gives `w_n = 1 / sum_k N_k exp(f_k - u_kn)` with `u_kn = beta V_k(s_n)` |
| `snis` | the untempered replica of a composite run | self-normalised importance sampling with the bias in force before each sample's round, `ln w_n = beta V(s_n) + beta V_mt,n + ln W_n` (the last two are zero on replica 0) |

`tps-cofolding analyze --estimator paper` picks the estimator the paper uses for the kind of run. Burn-in drops the
first part of every replica's samples by round (`study.fes.burnin_fraction`, 0.4 in the paper) before the weights
are normalised. `tps_cofolding.analysis.ladder` also gives MBAR over all replicas of a composite run with their
final biases.

## From weighted samples to landscapes, states and strings

On a plane of two collective variables the weighted samples give the density `p(x, y)` of the model and its
**landscape** `F = -ln(p / p_max)`, in units of kT of the model's own distribution (`tps_cofolding.analysis.surfaces`).
The cells of one target (one run per method) are pooled into one surface with a bootstrap error and a support
mask (`analysis.pooling`). **States** are true minima of the pooled surface, refined on a spline, merged when the
barrier between them is small, kept when they persist over bootstrap surfaces, with watershed basins
(`analysis.states`). **Strings** are zero-temperature strings between neighbouring states; the highest point of a
string is its transition state (`analysis.strings`). The **chance** of a region is the probability that one
generated structure falls in it, `p(R) = int_R exp(-F) / int exp(-F)`, estimated directly from the weighted
samples with a block-bootstrap error (`analysis.populations`). [analysis.md](analysis.md) lists the entry points.

**Adiabatic mapping** (`tps_cofolding.adiabatic_mapping`) carries one physical system along a string of the model:
at each point of the string the collective variables are held at the point's values while a physical energy
(ff14SB/OL3/GAFF 2.11 in implicit solvent through OpenMM, or AMARO) is minimized over everything else.
[adiabatic_mapping.md](adiabatic_mapping.md) describes it.

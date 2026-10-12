# Thermal tempering: rungs written as temperatures

A tempered rung is written by its temperature factor `beta_scale` \(=\beta\):

\[
\boxed{T = T_0/\beta}
\]

where \(T_0\) is the model's own temperature (the law the untempered sampler
draws from) and \(T\) is the *fluctuation temperature* of the rung: the
variance of every harmonic mode that is heated is \(1/\beta\) times its
untempered variance. \(\beta<1\) heats, \(\beta>1\) cools. Every rung stays
exactly reweightable to \(\beta=1\).

| `beta_scale` | \(T/T_0\) | drift multiplier (drift direction) | amplitude \(\theta\) (band-pass direction) |
|---|---|---|---|
| 1.25 | 0.80 | 1.125 | \(-0.232\) |
| 1.00 | 1.00 | 1.000 | 0 |
| 0.90 | 1.11 | 0.950 | 0.104 |
| 0.80 | 1.25 | 0.900 | 0.215 |
| 0.70 | 1.43 | 0.850 | 0.338 |
| 0.60 | 1.67 | 0.800 | 0.474 |
| 0.50 | 2.00 | 0.750 | 0.628 |

What follows is why that law holds, which modes are heated, what it costs,
how to measure it on a run, and how to pick a ladder. Formulas are in
`evaluation/tps/tempering_theory.py`; every number in a table below is that
module evaluated on the 200-step Boltz-2 schedule unless it says *measured*.

**Sections 1–10 describe tempering on the reverse-SDE (stochastic-Heun)
kernel.** Since 30 Sep 2026 every arm of the study samples with the native
AF3 Algorithm 18 sampler instead (`rollout.integrator: af3`, the default), on
which the same rung keys mean something else: section 12 is the chapter to
read for the runs that matter now. The reverse-SDE chapters stay for the
runs that were made with it.

## 1. Where the law comes from

In the variance clock \(\tau=\sigma^2\) the reverse SDE the samplers integrate
is \(dx = s\,d\tau^- + dW\), with \(s=\nabla\log p_\tau\). Half of that drift is
**transport**: the probability-flow ODE, \(\tfrac12 s\), which carries the
noised law from one noise level to the next. The other half, \(\tfrac12 s\)
paired with unit noise, is a **Langevin thermostat** that holds the law at
each level. Only the thermostat knows about temperature.

Take a harmonic mode of data variance \(a\), so \(s=-x/(a+\tau)\), and run the
sampler with drift multiplier \(\kappa\) and noise scale \(c\). Its variance
obeys

\[
\frac{dV}{d\tau}=\frac{2\kappa V}{a+\tau}-c^2
\quad\Longrightarrow\quad
V=T\,(a+\tau),\qquad T=\frac{c^2}{2\kappa-1},
\]

for every \(a\). So:

| parametrization | drift shift \(s=\kappa-1\) | \(T/T_0\) |
|---|---|---|
| legacy `score` (`score_scale` \(=\gamma\)) | \(c^2\gamma-1\) | \(c^2/(2c^2\gamma-1)\); at \(c=1\): \(1/(2\gamma-1)\) |
| `noise` (\(c^2=1/\gamma\)) | 0 | \(c^2\) |
| **`thermal`** (`beta_scale` \(=\beta\)) | \((c^2\beta-1)/2\) | \(1/\beta\) for any \(c\) |

The legacy knob multiplies the whole drift, transport included, which is why
its temperature is \(1/(2\gamma-1)\) and diverges at \(\gamma=\tfrac12\). The
thermal knob multiplies the thermostat half only.

- **Migration is a relabel.** A legacy rung \(\gamma\) is the thermal rung
  \(\beta=2\gamma-1\): 0.85 is \(\beta=0.70\) (\(T=1.43\,T_0\)); the 139-rung
  Boltz ladder that ends at \(\gamma=0.70\) ends at \(\beta=0.40\)
  (\(T=2.5\,T_0\)).
- The `noise` preset is the other end of the same line: it heats by the noise
  alone and pays for it on every degree of freedom (§6).
- \(T_0\) is whatever temperature the model learned. AMARO's configurational
  temperature puts the Boltz base rungs at roughly 350–450 K, which gives an
  approximate Kelvin scale \(T\approx T_{\mathrm{conf}}(\beta=1)/\beta\). That is
  a reading from outside, by a physical potential; §5 has the model's own.

### What "temperature" does and does not mean

It is exact for harmonic modes. It is not the statement that the terminal law
is the escort \(p^\beta\): for an anharmonic model law, scaling a score does
not give a family of marginals consistent with the forward diffusion, and no
choice of knob changes that. What holds in general is the Stein identity that
the thermometers of §5 are built on, and the path weight of §4, which maps
any rung back to \(\beta=1\) whatever its law is.

## 2. Which modes are heated

A mode's temperature is decided while \(\sigma^2\) is comparable to its
variance \(a\): above that it is noise, below it is frozen in. Switching the
tilt off below a noise floor \(\sigma_{\mathrm{lo}}\) is therefore a high-pass
filter in softness. With \(w=a/(a+\sigma_{\mathrm{lo}}^2)\),

\[
T(a)/T_0 = 1+\Bigl(\frac1\beta-1\Bigr)\,w \qquad\text{(drift direction)} .
\]

*Derivation.* Above the floor the mode sits on the hot profile
\(V=(a+\tau)/\beta\). Below it the untempered equation has solutions
\(V=(a+\tau)+C\,(a+\tau)^2\); continuity at \(\tau_f=\sigma_{\mathrm{lo}}^2\)
fixes \(C\) and gives \(V(0)=a\,[1+(1/\beta-1)\,a/(a+\tau_f)]\).

**Option A, all modes (\(\sigma_{\mathrm{lo}}=0\)).** At every noise level the
state is \(\mathcal N(0,(a+\tau)/\beta)\): the data and the noise shell are
both hot. Bond lengths and angles end at \(1/\beta\) like everything else, and
the network is asked to denoise inputs whose noise norm is inflated by
\(1/\sqrt\beta\) at every level, including the lowest.

**Option B, soft modes only (\(\sigma_{\mathrm{lo}}>0\)).** Modes softer than
the floor get \(1/\beta\); stiffer ones stay at \(T_0\). Covalent geometry
stays cold, as in solute tempering.

\(T/T_0\) at \(\beta=0.7\) (target 1.429):

| mode rms (Å) | 0.01 | 0.03 | 0.1 | 0.3 | 1 | 3 | 10 |
|---|---|---|---|---|---|---|---|
| A: all modes, drift | 1.44 | 1.43 | 1.43 | 1.43 | 1.43 | 1.43 | 1.43 |
| A: all modes, band-pass | 1.40 | 1.42 | 1.43 | 1.43 | 1.43 | 1.43 | 1.43 |
| B: floor 0.3 Å, drift | 1.00 | 1.00 | 1.04 | 1.21 | 1.39 | 1.43 | 1.43 |
| B: floor 0.3 Å, band-pass | 1.00 | 1.00 | 1.00 | 1.10 | 1.35 | 1.42 | 1.43 |
| B: floor 1.0 Å, drift | 1.00 | 1.00 | 1.01 | 1.04 | 1.23 | 1.39 | 1.43 |

The gate is `adjoint_sde.tempering_gate` (§8). It is a function of \(\sigma\)
alone, so it never touches exactness; it only changes which modes the
temperature means something for, and what the ladder costs.

Which option to run is decided by the pilot (§7), not here. What is already
*measured*, on existing all-modes cells: on mek1, cryptic and kinase the shell
ratio of hot rungs, which should read the rung's temperature, follows the
theory down to \(\sigma\approx0.3\) Å, falls below 1 under that and reaches
0.2–0.5 at the lowest noise levels; 47% of the ladder cost \(Q\) of the mek1
base rung sits below \(\sigma=1\) Å. Those cells are OPES-biased, so size and
bias are not yet told apart.

## 3. Tilt direction

The rung's innovation is shifted along a direction \(d_k\) that depends on the
path so far. Two are implemented (`adjoint_sde.tempering_direction`).

**`drift`**: \(d_k = g_k\,h_k\,v_0\), the sampler's own drift step, with gate
\(g_k\). It heats every mode it acts on, the noise-dominated ones included,
so while the tilt is on the noise shell itself is at \(1/\beta\).

**`bandpass`**: \(d_k = g_k\,[D(x_k,\sigma_k)-D(x_k,\sigma_{k+1})]\), the change
of the denoised structure across the step's two noise levels at fixed input.
For a Gaussian it equals \([a/(a+\tau)]\,q_k\,s\): the score filtered by the
signal fraction, so it vanishes on modes that are still noise. The shift is
\(-\theta\) with

\[
\frac{e^{2\theta}-1}{2\theta}=\frac1\beta ,
\]

which makes resolved modes read \(1/\beta\) and leaves the noise shell at
\(T_0\) at every level. With a floor,
\(T(a)/T_0=1+w\,(F(w)-1)\), \(F(w)=(e^{2\theta w}-1)/(2\theta w)\).

*Derivation.* The tilt adds \(+\theta a x/(a+\tau)^2\) to the drift, so
\(dV/d\tau=2V[1/(a+\tau)-\theta a/(a+\tau)^2]-1\), solved by
\(V=(a+\tau)\,F(a/(a+\tau))\). At high noise \(V\approx\tau+a(1+\theta)\):
nominal noise carrying hot data.

| | drift | band-pass |
|---|---|---|
| denoiser calls per step | 2 | 3 (one more, on every rung, where the gate is on) |
| noise shell while the tilt is on | \(1/\beta\) | \(T_0\) |
| base-rung cost \(Q\) per mode | \(\approx\ln(\tau_{\max}/a)\): 11–25 | \(\approx\tfrac12\) per resolved mode, 0 per stiff one |
| cost with a floor of 0.3 Å | 11–18, *every* mode (stiff ones are heated, then cooled) | 0 for modes stiffer than the floor |
| noise scale | any \(c\) | \(c=1\) only |
| kernels | stochastic Heun, generic Euler | stochastic Heun, generic Euler |

The last step, to \(\sigma=0\), is never tilted along the band-pass direction
(no network evaluates \(D(x,0)\)); in the harmonic recursion that costs 2% of
temperature at mode rms 0.01 Å with no floor and nothing above.

One thing the theory cannot price: the band-pass direction is a small
difference of two network outputs, and Boltz runs in bfloat16. Rounding in
that difference is a legitimate part of \(d_k\) (it is a function of the
prefix, and the weights use the \(d_k\) that was applied), so exactness is
unaffected, but it adds to \(Q\). The pilot measures the \(Q\) that results.

## 4. Exactness

All rung dependence enters through the Gaussian law of the innovation, and the
**same** innovation passes through the predictor and the corrector:

\[
\varepsilon_k\sim\mathcal N\!\bigl(s_i\,d_k+u_k,\;c_i^2q_kI\bigr),\qquad
x_{\mathrm{pred}}=x_k+h_kv_0+\varepsilon_k,\qquad
x_{k+1}=x_k+\tfrac{h_k}{2}\bigl(v_0+v_1(x_{\mathrm{pred}})\bigr)+\varepsilon_k ,
\]

with \(d_k\) and the guide mean \(u_k\) functions of the prefix only. The map
\(\varepsilon\mapsto x_{k+1}\) is then the same on every rung, so
\(dP_i/dP_j\) is a product of Gaussian ratios in \(\varepsilon\) and the Heun
Jacobian cancels identically, in shooting acceptance and in swaps alike. With
\(E=\lVert\varepsilon-u\rVert^2/q\), \(L=(\varepsilon-u)\cdot d/q\),
\(Q=d\cdot d/q\), \(D=3n_{\mathrm{real}}\),

\[
\log W=D\log c+\tfrac12\bigl(c^{-2}-1\bigr)E-\frac{s}{c^2}L+\frac{s^2}{2c^2}Q .
\]

This is `adjoint_sde.tilt_placement: innovation`, the default. Runs made
before it existed applied the tilt after the predictor
(`legacy_corrector`); their recorded weights describe the innovation law while
the sampler drew from a slightly different one. In a 200-step harmonic mode at
\(\beta=0.7\) that sampler reads 1.45–1.48 where the weights assume 1.43. A
checkpoint whose manifest has no `tilt_placement` is taken to be
`legacy_corrector`, so it refuses to resume under the new dynamics instead of
silently changing them.

**Stored noise belongs to the rung that drew it.** Swaps exchange whole
paths. A step drawn on rung \(g\) realised \(s_g d+c_g\,\varepsilon^0\); seen
from the rung \(j\) that now holds the path, the same innovation has base draw

\[
\varepsilon^0_j=\frac{c_g\,\varepsilon^0+(s_g-s_j)\,d}{c_j} .
\]

pCN refreshes that, not the stored draw (`pcn.rung_base_draws`). A path
therefore carries, per step, the direction `step_tilt_dir` and the
`(shift, noise_scale)` it was drawn with. Steps from checkpoints written
before these fields are tagged unknown and used as stored until a move
regenerates them.

## 5. Thermometers

For \(\pi\propto p^\beta\) and any vector field \(B\) that decays at infinity,
\(\mathbb E_\pi[B\cdot s]=-\tfrac1\beta\,\mathbb E_\pi[\nabla\!\cdot B]\). Each
model-side thermometer is a choice of \(B\), measured against the model's own
score; that is what makes it the model's temperature.

| thermometer | reads | cost |
|---|---|---|
| virial \(-\langle(x-\bar x)\cdot s\rangle/(3n-3)\) | mean temperature of all modes at each noise level, absolute | free: recorded at every step |
| shell ratio \(\langle G_k\rangle_\beta/\langle G_k\rangle_1\), \(G_k=\lVert h v_0\rVert^2/q_k\) | noise-shell temperature at each level | free: recorded at every step |
| Stein ratio \(-\langle D\cdot s\rangle/\langle\nabla\!\cdot D\rangle\) on probe-noised terminals | \(1+\sum w^2(T-1)/\sum w\): modes softer than the probe | denoiser calls, offline, float32 |
| mode variance, hot over base, along the base rung's principal modes | each mode against its softness | none |
| bond and 1–3 distance variance, hot over base | the stiffest modes | none |
| lDDT to the base rung's medoid | whether the fold is kept; picks the ladder top | none |
| AMARO \(T_{\mathrm{conf}}\), \(T_{\mathrm{vir}}\) ratios | strain against a physical potential | post-hoc GPU |

```bash
# no model: virial and shell maps, shift audit, ladder cost
pixi run python scripts/tempering_thermometer.py shell <cell>
# no model: mode variances, lDDT to the base medoid, bond and angle variances
pixi run python scripts/tempering_thermometer.py structure <cell>
# loads the model: Stein ratio at probe noise levels
pixi run python scripts/tempering_thermometer.py model <cell> --yaml <campaign.yaml>
```

Reports go to `<cell>/thermometry/`. The `shell` report compares every rung
with the harmonic theory evaluated on the cell's own schedule, gate, direction
and placement, because a finite schedule warms up from the nominal start more
slowly than the continuum does.

*Measured* on a mek1 cell sampled before this work (all modes, legacy
placement), virial thermometer, \(\sigma\) between 3 and 300 Å:

| legacy \(\gamma\) | \(\beta=2\gamma-1\) | target \(1/\beta\) | virial \(T/T_0\) |
|---|---|---|---|
| 1.000 | 1.000 | 1.00 | 0.99 |
| 0.852 | 0.704 | 1.42 | 1.35 |
| 0.779 | 0.557 | 1.80 | 1.73 |
| 0.700 | 0.400 | 2.50 | 2.41 |

AMARO's \(T_{\mathrm{conf}}\) on the same cell rises far faster than
\(1/\beta\) (1.6 times the base rung at \(\beta=0.88\), over 1000 times at
\(\beta=0.43\)): it is weighted by stiffness, and all-modes heating strains the
stiffest geometry. LDDT-PLI is an order parameter. Neither is a thermometer
of the model; both are useful for what they are.

## 6. What a ladder costs

Neighbours whose shifts differ by \(\Delta s\) differ in KL by
\(\tfrac12(\Delta s)^2Q\), and swap with mean acceptance
\(\operatorname{erfc}\sqrt{\mathrm{KL}/2}\) (0.317 at one nat). \(Q\) grows as
rungs heat, so rungs of equal cost are equally spaced in

\[
L(\beta)=\int_\beta^1\sqrt{Q(\beta')/2}\;\Bigl|\frac{ds}{d\beta'}\Bigr|\,d\beta' ,
\qquad \mathrm{KL}_{\text{adjacent}}=(\Delta L)^2 .
\]

- Drift direction: \(ds=c^2d\beta/2\), so with a flat \(Q\) the adjacent KL is
  \((\Delta\beta)^2Q/8\). The direction is the noised state itself, hotter by
  \(1/\beta\), so \(Q(\beta)=Q_1/\beta\) and the ladder is uniform in
  \(\sqrt\beta\).
- Band-pass direction: \(ds=-d\theta\), and
  \(Q(\beta)=Q_1\,(1/\beta-1)/\theta(\beta)\).

`tempering_ladder.plan_temperature_ladder` integrates \(L\) from the base-rung
\(Q_1\) and these laws, or from a table of \(Q(\beta)\) measured on a pilot
ladder. A drift ladder to \(T=1.43\,T_0\) at one nat per rung takes 12 rungs at
\(Q_1=8\times10^3\) and 60 at \(Q_1=2.6\times10^5\).

Heating by the noise instead (`preset: noise`, or \(c\ne1\) on a thermal rung)
costs \(\tfrac12D(c^2-1-2\log c)\) per step on top, which is extensive in the
atom count; usable spacings are parts in a thousand. That is why the thermal
preset is run at \(c=1\).

## 7. Pilot: choosing the floor and the direction

Pilot cells are unbiased ladders with no exchange, so every rung draws
independent paths from its own law and the thermometers read it directly.
One cell per (target, direction, floor), floors 0, 0.1, 0.3 and 1 Å, plus a
chignolin control written the legacy way (`preset: score`, legacy ramp) that
has to read the same temperatures as its thermal twin. The control checks the
parametrization, not the old sampler: it runs the innovation placement, and
it differs from its twin in the first step, where the legacy ramp is off.
Cells hold the walker budget of their target (chignolin 4292, mek1 148) in
equal shares per rung. Each cell has its own
\(\beta=1\) group, since a campaign whose rungs are all untempered is routed to
the churn kernel and would not be a base rung for these ladders.

```bash
# stage 1: chignolin, drift direction, four floors and the control
bash scripts/slurm/submit_tempering_pilot.sh
# stage 2: mek1; add the band-pass direction at the floors worth it
STAGE=2 DIRECTIONS="drift bandpass" FLOORS="0 0p3 1" bash scripts/slurm/submit_tempering_pilot.sh
# DRY_RUN=1 prints the sbatch lines and submits nothing
```

Each call submits one GPU job per cell and an analysis job that waits for
them, runs the three thermometers and AMARO on every cell, and writes the gate
table `outputs/tempering_pilot/pilot_report.json`
(`scripts/tempering_pilot_report.py`).

| gate | quantity | passes when |
|---|---|---|
| G0 | applied shift \(\sum L/\sum Q\) against the configured one | within 3 standard errors |
| G1 | base-rung virial and Stein ratio | within 5% of 1 |
| P1 | shell ratio per noise band against the theory on the cell's schedule; the virial too inside the band, drift direction | within 10%, inside the band and well below the floor |
| P2 | temperature of modes softer than the floor (mode variance, Stein ratio) | within 10% of the floor law |
| P3 | stiff geometry of the hottest rung over the base rung (AMARO \(T_{\mathrm{conf}}\); bond and 1–3 variance if no AMARO report) | below 1.2; judged only with a floor on |
| P4 | lDDT to the base medoid, drop from the base rung | at most 0.05 |
| P5 | measured \(Q\) and the rungs it implies | reported |

The gates judge rungs with \(\beta\) in \([0.6,1.25]\) (`--beta-min`). A gate
whose report is missing is *not measured*, which leaves the cell incomplete;
a cell counts as passed only when every judged gate is measured and passes.
G1 and P2 ask for the model's own thermometer: without `model.json` they can
fail on what was measured and cannot pass. P3 is the one gate with a
fallback, and says which evidence it used.

Three things the gates do on purpose:

- Below the floor P1 reads the shell ratio only. Modes softer than the floor
  keep their heat there, and the virial averages every mode.
- P3 does not count at floor 0. With every mode heated, bonds and angles are
  at \(1/\beta\) by design; the value is reported.
- G0 checks that a rung was drawn with its shift. That is bookkeeping: a
  sampler whose weights do not describe it passes G0 too. Evidence that the
  weights are exact comes from the reweighting identity and from the base
  rung of a ladder with exchange (§8).

**Decision:** the smallest floor that passes every judged gate on both
targets; the band-pass direction replaces the drift direction if it passes
too and needs at most half the rungs on both targets, since it costs a third
denoiser call per step.

A cell whose hottest judged rung melts fails P4 at any floor. The table shows
`T keep`, the hottest temperature that still holds the fold; rerun the report
with `--beta-min` set to it to judge the ladder that is of use.

## 8. From the pilot to a ladder

```bash
# one validation cell per target, planned from the pilot's Q(beta) and melting curve
pixi run python scripts/generate_thermal_ladder_campaigns.py --pilot-root outputs/tempering_pilot
# after running it: swap acceptance against erfc(sqrt(KL/2)), base rung against a cell with no ladder
pixi run python scripts/thermal_ladder_validation_report.py <validation cell> --reference <pilot cell>
```

The validation cell is unbiased, redraws every walker each round and spreads
its walkers evenly over the rungs. It passes when every pair of neighbours
swaps at a rate inside \([0.15,0.85]\) and within 0.1 of its prediction, and
the base rung's collective variables are distributed as those of a cell with
no ladder (Kolmogorov–Smirnov for shape, Brown–Forsythe for spread).
Of the two, the base rung carries the evidence of exactness. Swap acceptance
is computed from the same recorded statistics as its prediction, so it agrees
even for a sampler whose weights are biased; it shows that the ladder is
spaced as planned. Use a pilot cell as the reference, not the ablation iid
arm, which ran the churn kernel.
Round trips are not counted there: nothing persists between rounds to follow.

## 9. YAML

```yaml
adjoint_sde:
  tilt_placement: innovation        # default; legacy_corrector only to resume old runs
  tempering_direction: drift        # or bandpass (needs preset: thermal, c = 1)
  tempering_gate:
    kind: band
    sigma_off_below: 0.3            # noise floor, coordinate units; 0 heats every mode
    # sigma_off_above: 300.0        # optional ceiling
    # taper_log_width: 0.5          # smoothstep over this many units of ln sigma
replicas:
  preset: thermal
  mode: mw
  exchange_interval: 1
  configs:
    - {kbt: 2.4943398, beta_scale: 1.0, n_walkers: 10}
    - {kbt: 2.4943398, beta_scale: 0.97}
    - {kbt: 2.4943398, beta_scale: 0.94}
```

- `beta_scale` is read only under `preset: thermal`, and `score_scale` is
  refused there. The parser converts each rung to the internal drift
  multiplier, \((1+c^2\beta)/(2c^2)\) for the drift direction and
  \(1-\theta(\beta)\) for the band-pass, so samplers, weights, swaps, MBAR and
  OPES-expanded see the quantities they always did. Journals keep
  `replica_score_scale` as that internal multiplier; checkpoints, the resolved
  ladder and structure snapshots carry `beta_scale` as well.
- A band gate replaces the legacy ramp: `schedule_power` and
  `tempering_sigma_min` are refused beside it (the latter means the opposite
  of a floor: full tilt *below* it).
- `study.pcn.noise_frame: holder | stored` sets the frame pCN refreshes
  stored noise in (§4). `holder`, the default, records the direction of every
  step. `stored` does what ladders did before the setting existed, and is the
  only frame the legacy placement accepts.
- `tilt_placement`, `tempering_gate`, `tempering_direction` and the noise
  frame are part of the checkpoint fingerprint. A manifest without them reads
  as `legacy_corrector` (stochastic Heun) and `stored`, and a refused resume
  names the keys that resume the run as it was sampled.
- The deprecated Boltz reverse-SDE Euler kernel applies the gate and the drift
  direction only. DeCAF applies neither key and refuses both.
- `study.structure_dump.mmcif_walkers: 1` writes one mmCIF per snapshot in
  place of one per walker; the npz holds every walker either way.

## 10. What has been checked, and what has not

Checked without a GPU (`tests/`):

- \(T=1/\beta\) within 0.6% on the 200-step schedule for mode variances from
  \(10^{-3}\) to \(10^{2}\) Å\(^2\) at \(c=1\) (within 1% for the band-pass
  direction), and at \(c=1.1\) and \(1.195\) for one mode and one \(\beta\);
  the floor laws of both directions.
- The reweighting identity \(\mathbb E_\beta[fW]=\mathbb E_1[f]\) through the
  real stochastic-Heun kernel on a Gaussian mock, and that it fails for the
  legacy placement.
- A two-rung chain with swaps and pCN is stationary at the exact second
  moments once stored noise is re-standardized, and is not without.
- A pilot cell and a ladder with exchange run through the study's own kernel
  builder and round loop on the mock; the thermometers read the planned
  temperatures and swaps are accepted as predicted in both directions (drift:
  0.60–0.65 measured against 0.61–0.62; band-pass: 0.73–0.74 against 0.74).

Not yet measured: anything on the real network under the new placement, gate
or direction. That is the pilot. In particular the size of the placement bias
and of the stale-noise effect in production, whether the low-noise collapse of
large systems is a matter of size or of bias, and the cost of the band-pass
direction in bfloat16.

## 11. Code map

| what | where |
|---|---|
| harmonic theory, growth laws | `src/tps_cofolding/evaluation/tps/tempering_theory.py` |
| Algorithm 18 step, schedule, augmentation, prefix velocity | `src/tps_cofolding/backends/af3/` (`params.py`, `augmentation.py`, `step.py`, `segment.py`), `src/tps_cofolding/evaluation/tps/af3_kernel.py`, `af3_replay.py`, `integrators.py` |
| innovation-space Heun step, tilt direction | `src/tps_cofolding/backends/boltz/stochastic_heun.py`, `gpu_core.py` |
| gate | `src/tps_cofolding/backends/boltz/reverse_sde_sampler.py` (`TemperingGate`) |
| thermal preset | `src/tps_cofolding/evaluation/tps/replica_config.py` |
| holder-rung noise | `src/tps_cofolding/evaluation/tps/pcn.py` (`rung_base_draws`) |
| thermometers | `src/tps_cofolding/evaluation/tps/thermometry.py`, `scripts/tempering_thermometer.py` |
| pilot campaigns, launcher, gates | `scripts/generate_tempering_pilot_campaigns.py`, `scripts/slurm/submit_tempering_pilot.sh`, `src/tps_cofolding/evaluation/tps/tempering_pilot.py`, `scripts/tempering_pilot_report.py` |
| ladder planner and emitter | `src/tps_cofolding/evaluation/tps/tempering_ladder.py`, `stochastic_heun_ladder.py` |
| validation | `scripts/generate_thermal_ladder_campaigns.py`, `scripts/thermal_ladder_validation_report.py`, `src/tps_cofolding/evaluation/tps/thermal_ladder_validation.py` |

## 12. Algorithm 18: the same knobs on the native sampler

Boltz-2 and OpenFold3 both sample with AF3 Algorithm 18. One step from
\(\sigma_k\) to \(\sigma_{k+1}\): a random rigid motion, a noise injection up
to \(\hat t_k = \sigma_k(1+\gamma_0)\) while \(\sigma_{k+1} > \gamma_{\min}=1\) Å
(none below), one denoiser call at \(\hat t_k\), and a single Euler step with
\(\eta = 1.5\):

\[
\hat x = x + \varepsilon,\quad \varepsilon\sim\mathcal N(0,\tau_k^2 I),\quad
\tau_k^2 = \lambda^2(\hat t_k^2-\sigma_k^2),\qquad
x_{k+1} = \hat x + \eta\,\frac{\sigma_{k+1}-\hat t_k}{\hat t_k}\big(\hat x - D(\hat x,\hat t_k)\big).
\]

\(\gamma_0 = 0.8\), \(\lambda = 1.003\), \(\eta = 1.5\), \(\rho = 7\), 200
steps on both models; Boltz-2 additionally aligns \(\hat x\) rigidly onto
\(D(\hat x)\) before the Euler step and uses \(\sigma_{\min} = 10^{-4}\cdot 16\)
Å, OpenFold3 does not align and uses \(4\times10^{-4}\cdot 16\) Å. Those two
details stay native per model and are part of the checkpoint fingerprint
(`sampler_params`). One implementation serves both backends:
`src/tps_cofolding/backends/af3/`.

### 12.1 What can be tempered

\(\eta\) sits *inside* the update map, so two values of \(\eta\) are two
different maps and no path weight relates them; the last ~46 steps inject no
noise at all, so two step scales produce mutually singular path measures.
Tempering by `step_scale` is out.

What is exact is a rung that changes only the *law of the injected noise* on
the noisy steps, with \(\eta,\gamma_0,\lambda\) and the schedule shared:

\[
\varepsilon_k \sim \mathcal N\!\big(s\,d_k,\; c^2\tau_k^2 I\big),
\qquad d_k \text{ a function of the path prefix only.}
\]

Every rung then pushes its noise through the same map, the Jacobians cancel,
and the path density ratio is the product of Gaussian ratios of section 4,
\(\log W = D\log c + \tfrac12(c^{-2}-1)E - (s/c^2)L + \tfrac12(s^2/c^2)Q\),
from the statistics the step records. The deterministic tail is identical on
every rung: it is the noise floor, built in, at 1 Å.

Two prefix-only directions are implemented (`adjoint_sde.tempering_direction`):

| direction | \(d_k\) | extra denoiser calls |
|---|---|---|
| `prefix_velocity` (default) | \(\tau_k^2\,u_{k-1}R_k\), \(u_{k-1} = (D_{k-1}-\hat x_{k-1})/\hat t_{k-1}^2\) carried into this step's frame; \(d_0 = 0\) | none |
| `pre_noise_score` | \(\tau_k^2\,(D(x_k,\sigma_k)-x_k)/\sigma_k^2\) | one per noisy step |

A suffix regenerated from step \(k\) (a shooting or pCN move) replays the
stored rigid motions (`study.pcn.augmentation: keep`, the default) and
rebuilds \(u_{k-1}\) with one denoiser call, checking that the replayed step
lands on the stored coordinates.

**Shoot index and the tail.** A shoot index past the last noisy step
(\(\sigma_{k+1}\le\gamma_{\min}\), \(k\ge154\) of 200 on Boltz-2, \(k\ge160\)
on OF3) regenerates the current path: no noise, same rigid motions,
\(\Delta V=0\). The EDM law (`study.shoot_index_mode: edm`,
\(\sigma=\sigma_{\rm data}e^{P_{\rm mean}+P_{\rm std}Z}\) snapped to the nearest
\(\log\sigma_k\)) puts 15.7% of its mass there on both 200-step ladders.
Such a round cost a suffix, deposited an OPES kernel at the unchanged point
and showed the pCN controller a free acceptance. Since 11 Oct 2026 the law is
conditioned on a noisy suffix: a draw that snaps into the tail is discarded
and \(Z\) is redrawn (`_sample_shoot_index(..., noise_var=path.step_noise_var)`;
`uniform` stops at the last noisy index). Every noisy index has its old
probability divided by \(1-0.157\), and a first draw that lands on a noisy
index returns the same \(k\) as before. The index is still drawn independently
of the path, so each fixed-\(k\) move keeps detailed balance and so does the
mixture. The kernel per round changes from \(p I + (1-p)K\) to \(K\), where
\(p = 0.157\) and \(K\) is the noisy-index move, and the stationary law does
not change.

### 12.2 The two knobs and their temperature law

For a harmonic mode of variance \(a\) the exact denoiser is
\(D = a x/(a+\sigma^2)\) and a step is a rescaling
\(x_{k+1} = m_k(x_k+\varepsilon_k)\) with
\(m_k = 1-\eta(\hat t_k-\sigma_{k+1})\hat t_k/(a+\hat t_k^2)\). The variance
recursion (`harmonic_mode_temperature(..., integrator="af3")`) is

\[
\hat V_k = (1+s\,\delta_k)^2 V_k + c^2\tau_k^2,\qquad V_{k+1} = m_k^2 \hat V_k,
\]

with \(\delta_k = -\tau_k^2/(a+\sigma_k^2)\) for `pre_noise_score` and
\(\delta_k = -\tau_k^2/\big((a+\hat t_{k-1}^2)m_{k-1}\big)\) for
`prefix_velocity`. The native sampler is not at any one temperature: at
\(\eta=1.5\) a 10 Å mode ends near \(T\approx0.4\) of the data variance, a
0.1 Å mode near \(0.015\). So every reading on this sampler is **relative**,
\(T_{\rm rel} = V_n(\text{rung})/V_n(\text{base})\).

| key | rung | \((\gamma, c)\) handed to the sampler | shift \(s = c^2\gamma-1\) | temperature |
|---|---|---|---|---|
| `preset: thermal`, `beta_scale: β` | noise knob | \((\beta, 1/\sqrt\beta)\) | 0 | \(T_{\rm rel} = 1/\beta\) for *every* mode, tail included (checked to \(10^{-6}\)) |
| `preset: score`, `score_scale: γ` | tilt knob | \((\gamma, 1)\) | \(\gamma-1\) | mode-dependent; read it with the thermometers |

The noise knob is the clean thermal law the user asked for, relative to the
sampler everybody runs. Its cost is the variance channel of the KL,
\(\tfrac12 D(\rho-1-\ln\rho)\) per path with \(\rho = c_i^2/c_j^2\) and
\(D\) the noisy degrees of freedom of a path (\(3n\) per noisy step): at
\(d\approx10^4\) and 150 noisy steps, one nat per rung allows
\(\Delta\ln c\approx 7\times10^{-4}\), several hundred rungs to reach
\(T_{\rm rel} = 1.44\). The tilt knob costs \(\tfrac12\Delta s^2 Q\) with
\(Q\) the measured path quadratic, independent of \(d\), but it is not one
temperature. The pilot measures both (`scripts/generate_tempering_pilot_campaigns.py`).

Ladder blocks: `af3_noise_ladder_replica_block` (geometric in \(c\), each
pair at the target KL) and `af3_tilt_ladder_replica_block` (shifts spaced by
\(\sqrt{2\,\mathrm{KL}/Q}\)) in `stochastic_heun_ladder.py`;
`af3_adjoint_block` writes the direction and an optional band gate. The
swap-acceptance prediction of the validation report counts the variance
channel.

### 12.3 Thermometers and gates on this sampler

Free, from the recorded statistics: the injected noise scale
\(\hat c = \sqrt{(E - s^2Q)/D}\) per step and band (the bookkeeping check of a
noise rung; the base rung must read 1 within \(\sqrt{2/D}\)); the shell ratio
\(|d_k|^2/\tau_k^2\) and the virial \((\hat x-\bar x)\cdot(\hat x - D)/\hat t^2\),
both rung over base per band, against the recursion above. From structures:
mode variances and the Stein ratio against the per-mode \(T_{\rm rel}(a)\);
lDDT to the base medoid and bond/angle variances as before. On this sampler
there is no floor to exempt stiff modes: the noise knob heats bonds by the
same \(1/\beta\), so the stiff-geometry gate is judged in every cell.

### 12.4 YAML

```yaml
rollout:
  integrator: af3                 # default; heun_churn / stochastic_heun / reverse_sde_euler name the old kernels
adjoint_sde:
  tempering_direction: prefix_velocity   # or pre_noise_score
  schedule_power: 0.0             # no ramp; the tail is the floor
  tempering_gate: {kind: band, sigma_off_below: 3.0}   # optional
study:
  pcn: {rho: 0.8, noise_frame: holder, augmentation: keep}
replicas:
  preset: thermal                 # noise knob: T_rel = 1/beta_scale
  mode: mw
  configs:
    - {kbt: 2.5, beta_scale: 1.0, n_walkers: 138}
    - {kbt: 2.5, beta_scale: 0.9}
```

Fingerprinted: `kernel_integrator`, `sampler_params`, `tempering_direction`,
`tempering_gate`, `pcn_noise_frame`, `pcn_augmentation`. A checkpoint made by
another kernel loads for analysis and refuses to resume under `af3`, naming
`rollout.integrator` and the value to set. `drift`/`bandpass` are refused on
`af3`, and the `af3` direction names on the reverse-SDE kernels.

### 12.5 What has been checked

On the Gaussian mock, without a GPU: the shared step reproduces the churn
branch bitwise (the sampler the Boltz-2 iid/OPES arms ran) and the OF3p core
gives the same path as the Boltz core for the same draws; stored draws and
rigid motions replay a path, and the holder-rung conversion replays it on
another rung; the recorded statistics give the exact Gaussian ratio between
rungs; the recursion matches the kernel to 0.03% in \(T_{\rm rel}\) and 0.06%
in \(Q\); a three-rung chain through the production batched pCN and swap
moves keeps every rung's second moment within 4% for the noise ladder and
the tilt ladder, both directions, with kept and redrawn rigid motions.

Not yet measured on the real network: the size of \(Q\) for either direction,
whether the noise knob's bond heating is acceptable (P3), and the number of
rungs either knob needs. That is the af3 pilot.

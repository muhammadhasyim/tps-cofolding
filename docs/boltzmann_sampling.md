# Boltzmann sampling across cofolding backends

TPS+OPES enhanced sampling tilts the terminal ensemble with a bias potential
`V(s(x))`. **Boltzmann sampling mode** adds a physical energy `U(x)` to the
Metropolis acceptance so proposals respect both the learned cofolding model and
a classical or neural potential:

```
log_ratio = -(ΔU)/kBT + log(exp(-(ΔV)/kBT))
```

**Approximate MH** (`study.pathwise_mh: false`): terminal acceptance
`α = min(1, exp(-β(ΔU+ΔV)))` with Case-A reactive reject and no proposal
ratio — physics-weighted generative MCMC, not exact `π_U`.

**Exact pathwise MH** (`study.pathwise_mh: true`, default on the AMARO alanine
study): extended-state acceptance
`α = A(X') min(1, exp(-β(ΔU+ΔV) + Δlog q_fwd + Δlog K_rev))` where
`K_rev` scores Boltz churn ε and SE(3) translation t (Haar rotation cancels;
centering / Heun / `alignment_reverse_diff` are deterministic `F`). See
`notes/pathwise_boltzmann_tps_mh.tex` and
`tps_cofolding.evaluation.tps.pathwise_mh`.

Under exact pathwise MH at a single temperature, terminal frames target
`∝ exp(-β (U + V))`. Importance weights `w = exp(+β V)` recover expectations
under `∝ exp(-β U)`.

### Full-Hamiltonian thermal tempering (`replicas.mode: thermal_tempering`)

The AMARO alanine campaign ladders **both** `U` and `V` with
`λ_i = bias_scale = T_i/T_0`:

```
β_i = β_0 / λ_i
π_i(x) ∝ exp(-β_i (U(x) + V(s(x))))
```

- **Shoot:** `α ∝ exp(-β_i (ΔU+ΔV) + pathwise log-ratios)` (pathwise terms are
  dimensionless; only `U+V` uses `β_i`).
- **Swap:** temperature RE on `H=U+V`:
  `log α = (β_i − β_j)(H(x_i) − H(x_j))` — bare `U` does **not** cancel.
- **Reweight (all replicas)** to base Boltzmann `∝ exp(-β_0 U)`:
  `w ∝ exp(β_i V + (β_i − β_0) U)`.

Legacy `cv_tempering` scales only `V` at fixed `β_0` (`π_i ∝ exp(-β_0(U+λ_i V))`);
isothermal Eq. 3 then cancels bare `U`. Prefer `thermal_tempering` when energy
should follow the same temperature ladder as the bias. Details:
`notes/pathwise_boltzmann_tps_mh.tex`.

### Score tempering (`replicas.mode: score_tempering`)

Each replica scales the Boltz diffusion **score** by `score_scale = γ_i` during
path generation (Boltz EDM ancestral update; see
`docs/score_tempering_reweighting.md` and `notes/score_tempering_reweighting.tex`).

- **Shoot:** pure OPES/reactivity acceptance (tempered target
  `π_i(path) ∝ P^{γ_i}(path) · bias · reactive`).
- **Reweight (pool all replicas)** back to the base generative model `p_θ`:
  `log w = V/k_BT + log W[path]` where `log W` is the cumulative per-step
  Girsanov log-weight (`girsanov_log_increment_edm` in `backends/boltz/edm_sampler.py`).
- **Exchange:** v1 uses `exchange_interval: 0` (independent replicas); cross-γ
  swaps are a follow-up.

Campaign example: `data/campaigns/studies/oneopes_trypsin_score_tempering.yaml`.

## Architecture

| Layer | Module | Role |
|-------|--------|------|
| Outer boundary | `TPSForwardKernel` | `generate_path` / `generate_suffix` → `TPSPath` |
| Backend core | `SamplerCore` | Resumable `generate_segment(x_k, start, end)` |
| Capability | `CofoldBackendCapability` | `has_explicit_hydrogens` (AMARO still scores heavy atoms only) |
| Energy | `build_energy_fn` | Amber/GB99dms or AMARO dispatch |
| MC loop | `run_tps` / `tps_step` | Optional `energy_fn` + `kbt` |

Backends:

| Backend | Hydrogens | Energy (auto) | Kernel |
|---------|-----------|---------------|--------|
| `boltz2` | heavy-atom only (default) | AMARO NNP (auto) or `--energy-backend amaro` | `BoltzHeunKernel` |
| `decaf_boltz1` | heavy-atom only | AMARO NNP | `DeCAFKernel` |
| `protenix` | heavy-atom only | AMARO NNP | `ProtenixKernel` |

Boltz-2 defaults to **heavy-atom-only** diffusion in this repo. Joint all-atom
(H templated via OpenMM inventory) is available later via ``boltz_all_atom: true``
in campaign YAML. AMARO scores the heavy-atom subset in either mode.

## AMARO calling convention

The wrapper calls torchmd-net as ``model(z, pos, batch)`` with flat PyG-style
tensors: ``z`` = AMARO bead types (1..12), ``pos`` = ``(total_heavy, 3)`` Å,
``batch`` = structure index per atom. Energies are returned in kJ/mol.

## Energy tracks

### Boltz-2 → Amber + GB99dms (requires ``boltz_all_atom: true``)

Pure-PyTorch force field in `tps_cofolding.physics.torchmd_amber` with wrappers
in `physics/forcefield/amber_gb.py`. Parameters are **pre-baked offline** to
`.pt` artifacts under `data/energy_artifacts/` (no OpenMM at runtime).

```bash
python scripts/bake_energy_artifacts.py copy-torchmd-amber
python scripts/bake_energy_artifacts.py gb99dms-instructions --target ubiquitin
```

### DeCAF / Protenix → AMARO

Heavy-atom-only backends use the pretrained [AMARO](https://huggingface.co/compsciencelab/AMARO)
TensorNet model (`torchmd-net` optional extra). Bead types (12 embeddings) come
from `physics/forcefield/bead_types.py`.

**Caveat:** AMARO absolute energies are uncalibrated (force-trained). Only
`U_new - U_old` is meaningful within one MC run.

## CLI

Eval drivers accept:

```bash
--backend {boltz2,decaf_boltz1,protenix}   # default boltz2 (--kernel boltz alias)
--energy-backend {auto,none,amber_gb,gb99dms,amaro}
--energy-artifact PATH                      # Amber/GB99dms baked .pt
--amaro-checkpoint PATH                     # optional local AMARO ckpt
```

Example (GB99dms benchmark, Boltz-2 + GB99dms energy):

```bash
python scripts/eval_gb99dms_tps_fes.py \\
  --yaml data/campaigns/eval/gb99dms_tps_boltz_eval.yaml \\
  --target chignolin \\
  --backend boltz2 \\
  --energy-backend amber_gb \\
  --energy-artifact data/energy_artifacts/torchmd_amber/chignolin.pt \\
  --n-mc-steps 200 \\
  --output outputs/tps_fes/chignolin_boltzmann
```

Disable physical energy (OPES-only, legacy behaviour):

```bash
  --energy-backend none
```

### Smoke tests (AMARO + TPS loop)

Short local validation without full FES pipeline:

```bash
# Boltz-2 + AMARO (requires Boltz-2 session + GPU; uses data/boltz_yamls/torchmd/<target>.yaml)
python scripts/smoke_boltz2_amaro_tps.py \\
  --yaml data/campaigns/eval/gb99dms_tps_boltz_eval.yaml \\
  --target chignolin --n-mc-steps 5

# DeCAF-Boltz1 + AMARO (downloads decaf_ckpt.ckpt + AMARO on first run)
python scripts/smoke_decaf_amaro_tps.py \\
  --target chignolin --n-mc-steps 5 --n-sde-steps 4 \\
  --boltz-yaml data/boltz_yamls/torchmd/chignolin.yaml
```

DeCAF checkpoint: Hugging Face `genesisml/decaf` → `.cache/decaf/decaf_ckpt.ckpt`.
Install AMARO deps: ``pixi install`` (includes ``torchmd-net``, ``huggingface_hub``).
AMARO scoring uses the study/eval ``device`` by default (or ``system.amaro_device`` /
``amaro_device=``). Pass ``amaro_device=cpu`` if torchmd-net GPU kernels fail on a
node; the cofolding kernel may still run on GPU.

### Chignolin Hill-CV FES (Asp3N–Gly7O × Asp3N–Thr8O)

Reference TorchMD FES on the paper CV axes (0–20 Å), then Boltz-2 + AMARO TPS+OPES:

```bash
# 1) Reference trajectories + FES
tps-cofolding prep torchmd --target chignolin --components reference_md
python scripts/estimate_chignolin_hill_fes.py --target chignolin \\
  --output outputs/torchmd_fes/chignolin

# 2) Boltz-2 + AMARO TPS+OPES (~500 MC steps, fixed 0–20 Å grid)
python scripts/eval_chignolin_hill_fes.py \\
  --yaml data/campaigns/eval/chignolin_hill_boltz_amaro.yaml \\
  --reference-fes outputs/torchmd_fes/chignolin/fes_d_asp3n_gly7o_d_asp3n_thr8o.npz \\
  --energy-backend amaro \\
  --n-mc-steps 500 \\
  --output outputs/chignolin_hill_fes/boltz2_amaro
```

CV definitions (chain A, 1-based): Asp3 backbone N, Gly7 backbone O, Thr8 backbone O.
Units are ångströms throughout (OPES bias and compare plots use the same 0–20 Å grid).

## Diagnostics

After a run, `tps_terminal_ensemble.npz` includes:

- `terminal_energies_kj_mol` — per-accepted-frame `U(x_i)` when energy enabled
- `n_eff` — effective sample size of bias-undo weights
- `weights` — OPES unbiased reweights

`summarize_reweight_diagnostics` and a summary line in `tps_mc.jsonl` report
`n_eff` and (when AMARO is active) the uncalibrated-energy flag.

## Tests

```bash
pytest tests/test_amaro_energy.py tests/test_decaf_session_loader.py \\
       tests/test_backend_abstraction.py tests/test_decaf_protenix_kernel.py \\
       tests/test_boltzmann_energy.py tests/test_tps_loop_energy.py \\
       tests/test_chignolin_hill_cvs.py -q
```

Integration (real AMARO checkpoint + finite-difference forces on ``cln_noh.pdb``):

```bash
pytest tests/test_amaro_energy.py -m integration -q
```

## Risks

- **Forward-shooting validity** for DeCAF flow-map and Protenix AF3 integrators
  is not identical to Boltz Heun; validate per backend before production use.
- **AMARO** energies are not comparable across systems or to Amber+GB99dms totals.
- Physical energy is evaluated on the **terminal frame only** (same scope as OPES).

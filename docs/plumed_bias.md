# PLUMED bias configuration

Enhanced sampling is configured via a single **`bias:`** YAML block in the eval campaign. The TPS loop treats the cofolding generator as an MD engine: CV values computed on GPU are injected into PLUMED through **`EXTRACV`**, and PLUMED is stepped once per proposal move (kMC time).

Build the OPES plugin once: [`scripts/build_plumed_opes.sh`](../scripts/build_plumed_opes.sh) (`pixi run -e plumed-build bash scripts/build_plumed_opes.sh`).

## Schema

| Key | Values | Notes |
|-----|--------|-------|
| `engine` | `plumed`, `torch` | `plumed` = live PLUMED kernel; `torch` = `TorchOPESBias` fallback / parity oracle |
| `method` | `opes_metad`, `opes_explore`, `opes_multithermal`, `metad`, `restraint` | `metad` requires `engine: plumed` |
| `cvs` | CV name list | Order = PLUMED `ARG=` order |
| `kbt` | float | kJ/mol at 300 K ≈ `2.4943398` |
| `pace` | int | Kernel deposit interval in MC steps (eval: `1`) |
| `params` | dict | Method-specific; passed as PLUMED keywords (upper-cased) |

Legacy campaign keys (`opes.kbt`, `opes.barrier`, `opes.biasfactor`, `opes.pace`, `opes.bias_cv`) and eval CLI flags (`--barrier`, `--biasfactor`, `--opes-pace`, `--opes-cv`) map to this block — prefer `bias:` in new configs.

## GB99dms (Rg × RMSD)

```yaml
bias:
  engine: plumed
  method: opes_metad
  kbt: 2.4943398
  pace: 1
  cvs: [rg, rmsd]
  params:
    barrier: 50.0
    biasfactor: 10.0
```

## MDD (ligand RMSD × contacts)

```yaml
bias:
  engine: plumed
  method: opes_metad
  kbt: 2.4943398
  pace: 1
  cvs: [ligand_rmsd, ligand_contacts]
  params:
    barrier: 50.0
    biasfactor: 10.0
```

## Swapping OPES → umbrella (restraint)

Change `method` and `params` only (single-CV restraint when using `engine: torch`):

```yaml
bias:
  engine: plumed
  method: restraint
  kbt: 2.4943398
  pace: 1
  cvs: [rg]
  params:
    at: 0.0
    kappa: 500.0
```

Standard metadynamics: `method: metad` with e.g. `params: {height: 1.0, sigma: 0.1, biasfactor: 6.0}` (PLUMED only). A default `FILE=HILLS` is injected under the run work directory unless overridden in `params`.

Well-tempered metadynamics uses the same `method: metad` with a finite `biasfactor` in `params`. Rigorous unbiased weights for the evaluation suite require this keyword (Tiwary–Parrinello correction).

## Reweighting and terminal ensemble artifacts

During TPS collection the runner records `(time, cv, bias_kbt)` at each accepted terminal frame for **any** bias engine (`torch` or `plumed`). These are written to `tps_terminal_ensemble.npz` together with:

- `coords`, `weights` (unbiased importance weights)
- `sample_cvs`, `cv_names`, `sample_times`
- `reweight_method`, optional `bias_method` / `bias_engine`

Method-specific reweighting (`src/tps_cofolding/physics/bias/reweighting.py`):

| Method | Reweight tag | Notes |
|--------|--------------|-------|
| OPES (`opes_*`) | `opes_on_the_fly` | `w_i ∝ exp(V(s_i)/kBT)` from online bias |
| Well-tempered `metad` | `metad_tiwary_parrinello` | Requires `HILLS` + finite `biasfactor` |
| Non-WT `metad` | `metad_final_bias_approx` | Fallback with warning |
| `restraint` / umbrella | `restraint_static` | Exact static bias |
| Missing data | `uniform_fallback` | Uniform weights |

Optional full-trajectory COLVAR files (for FES reweighting plots) are enabled with `fes_reweight: true` and a `colvar_path` in the eval campaign — now supported for PLUMED as well as torch OPES.

**Non-goals:** multi-window WHAM/MBAR umbrella ladders and pooled multi-replica reweighting across full OneOPES replica-exchange ladders (suite scores `replica0` terminals only).

## Torch fallback

For CI, GPU-only runs, or parity checks against PLUMED:

```yaml
bias:
  engine: torch
  method: opes_metad
  kbt: 2.4943398
  pace: 1
  cvs: [rg, rmsd]
  params:
    barrier: 50.0
    biasfactor: 10.0
```

## EXTRACV passthrough

CVs are **not** read from atomic coordinates inside PLUMED. The TPS loop evaluates each registered CV on device, then passes scalar values into PLUMED via **`EXTRACV`** (and registers matching force buffers). This is the documented PLUMED path for “CV computed in the MD engine” and avoids dummy-atom hacks. CV names in `cvs:` must match the benchmark registry (`rg`, `rmsd`, `ligand_rmsd`, `ligand_contacts`, …).

## Postprocessing

Kernel STATE / FES export differs by engine — see [`opes_postprocessing.md`](opes_postprocessing.md).

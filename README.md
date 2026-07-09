# tps-cofolding

Standalone library and CLI for **TPS + OPES** free energy landscape (FES) evaluation with **pretrained Boltz-2**, compared against MD reference FES on three benchmarks:

| Benchmark | Demo target | CVs |
|-----------|-------------|-----|
| **TorchMD** | `chignolin` | Cα Rg × RMSD |
| **GB99dms** | `ubiquitin` | Cα Rg × RMSD |
| **MDD** | `1a9u` | ligand RMSD × contacts |

Primary model FES metric: **OPES kernel STATE** (PLUMED `FES_from_State` parity). See [`docs/opes_postprocessing.md`](docs/opes_postprocessing.md).

**Boltzmann sampling** (physical `U(x)` in TPS Metropolis + bias undo) is documented in [`docs/boltzmann_sampling.md`](docs/boltzmann_sampling.md).

## OpenMM-style API (recommended)

Script TPS+OPES MCMC with an OpenMM-shaped surface (`Model` → `System.addPotential` → `Simulation.step`). See [`docs/openmm_style_api.md`](docs/openmm_style_api.md).

```python
from tps_cofolding import Model, TPSIntegrator, TorchOPESPotential
from tps_cofolding.app import Simulation, Topology, StateDataReporter

topology = Topology.from_yaml("data/boltz_yamls/torchmd/chignolin.yaml")
model = Model("boltz-2")
system = model.createSystem(topology, device="cuda:0")
system.setCollectiveVariables(["rg", "rmsd"], reference_coords=native, ca_indices=ca)
system.addPotential(TorchOPESPotential(cvs=("rg", "rmsd"), barrier=50.0, biasfactor=10.0))
sim = Simulation(topology, system, TPSIntegrator(temperature=300.0))
sim.step(1000)
```

Dry-run without GPU: `python examples/openmm_style_tps.py --dry-run`.

The campaign YAML / `run_tps_fes` path remains available for benchmark suite automation (advanced/internal).

### Backend / Boltzmann capability matrix

| Backend | Explicit H | Boltzmann energy (auto) | Status |
|---------|------------|-------------------------|--------|
| `boltz2` | yes | GB99dms (Amber+GBNeck2) | production eval |
| `decaf_boltz1` | no (heavy-atom) | AMARO NNP | adapter + tests |
| `protenix` | no (heavy-atom) | AMARO NNP | adapter + tests |

## Setup

Recommended (self-contained pixi workspace):

```bash
cd tps-cofolding
bash scripts/pixi/install_project.sh          # installs pixi, submodule, GPU env
source scripts/pixi/env.sh
pixi shell
```

Or step-by-step:

```bash
source scripts/pixi/env.sh
git submodule update --init third_party/boltz third_party/plumed2
pixi install -e default
pixi run install-extras
```

Alternative (pip only):

```bash
git submodule update --init third_party/boltz third_party/plumed2
pip install -e ".[boltz,dev,cli,allatom,analysis]"
pip install -e third_party/boltz
export BOLTZ_CACHE="${BOLTZ_CACHE:-$PWD/.cache/boltz}"
```

## Enhanced sampling (PLUMED2)

TPS proposal moves drive a live PLUMED kernel: **one accepted/rejected MC step = one PLUMED tick** (kMC time). GPU-computed CVs are passed through PLUMED's **`EXTRACV`** interface — no dummy atoms. See [`docs/plumed_bias.md`](docs/plumed_bias.md) for full bias YAML examples.

Configure enhanced sampling in the campaign YAML under a unified **`bias:`** block (replaces scattered `opes:` keys and CLI flags such as `--barrier`, `--biasfactor`, `--opes-pace`):

```yaml
bias:
  engine: plumed          # plumed (default) | torch
  method: opes_metad      # opes_metad | opes_explore | metad | restraint
  kbt: 2.4943398
  pace: 1                 # deposit every N MC steps (use 1 for eval)
  cvs: [rg, rmsd]
  params:
    barrier: 50.0
    biasfactor: 10.0
```

- **`engine: plumed`** — delegates bias math to PLUMED (any supported method). OPES actions require the compiled plugin (below).
- **`engine: torch`** — GPU-native **`TorchOPESBias`** / harmonic umbrella; dependency-free **fallback and numerical-parity oracle** when PLUMED is unavailable or for regression checks.
- **Method swap** — e.g. OPES → umbrella: change `method: restraint` and `params: {at: 0.0, kappa: 500.0}` (one-line config change; see [`docs/plumed_bias.md`](docs/plumed_bias.md)).

**OPES plugin** (once per environment; conda-forge `plumed` does not ship the upstream `opes` module):

```bash
pixi run -e plumed-build bash scripts/build_plumed_opes.sh
# -> .cache/plumed_modules/Opes.so (or $TPS_COFOLDING_PLUMED_OPES_LIB)
```

**Environment check:**

```bash
pixi run doctor          # required: package, submodules, boltz; optional: PLUMED kernel, CUDA
pixi run doctor --strict # fail if PLUMED or CUDA missing
```

## Quickstart (TorchMD — smallest demo)

```bash
# 1) Download reference MD + build native X1 cache
tps-cofolding prep torchmd --target chignolin

# 2) MD reference FES
tps-cofolding ref-fes torchmd --target chignolin -o outputs/ref_fes/chignolin

# 3) TPS+OPES model FES (Boltz-2 only)
tps-cofolding eval torchmd --target chignolin \
  --yaml data/campaigns/eval/torchmd_tps_boltz_eval.yaml \
  --reference-fes outputs/ref_fes/chignolin/fes_rg_rmsd.npz \
  -o outputs/tps_fes/chignolin
```

## GB99dms (ubiquitin)

```bash
# Download Zenodo trajectories (see scripts/download_gb99dms_zenodo.sh)
tps-cofolding prep gb99dms --target ubiquitin --skip-msa
tps-cofolding ref-fes gb99dms --target ubiquitin -o outputs/ref_fes/ubiquitin
tps-cofolding eval gb99dms --target ubiquitin \
  --yaml data/campaigns/eval/gb99dms_tps_boltz_eval.yaml \
  --reference-fes outputs/ref_fes/ubiquitin/fes_rg_rmsd.npz \
  -o outputs/tps_fes/ubiquitin
```

## MDD (1a9u)

```bash
tps-cofolding prep mdd --target 1a9u
tps-cofolding ref-fes mdd --target 1a9u -o outputs/ref_fes/1a9u
tps-cofolding eval mdd --target 1a9u \
  --yaml data/campaigns/eval/mdd_tps_boltz_eval.yaml \
  --boltz-yaml data/boltz_yamls/mdd/tps_panel/1a9u.yaml \
  --reference-fes outputs/ref_fes/1a9u/fes_ligand_rmsd_ligand_contacts.npz \
  -o outputs/tps_fes/1a9u
```

Legacy thin wrappers remain under `scripts/` (e.g. `eval_gb99dms_tps_fes.py`).

## Tests

CPU/mock tests (no Zenodo data required):

```bash
source scripts/pixi/env.sh
pixi run test
# or: pytest tests/ -m "not integration and not cuda"
```

GPU tests (skipped automatically when CUDA is unavailable):

```bash
pixi run test-cuda
```

Integration tests gated on `TPS_COFOLDING_ZENODO_DATA=1`.

## Scope (v1)

- Pretrained **Boltz-2 only** — no adjoint/BM checkpoint loading
- Forward kernel: `BoltzHeunKernel` only (no fine-tuned controller)
- Benchmarks: GB99dms, MDD, TorchMD

Extracted from [cofolding-boltzmann](https://github.com/) via `scripts/extract_from_monorepo.sh`.

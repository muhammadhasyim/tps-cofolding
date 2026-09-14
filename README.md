# tps-cofolding

Standalone library and CLI for **TPS + OPES** sampling of a **pretrained co-folding model distribution** along collective variables, producing an empirical **model FES**. MD reference FES is expected as **external precomputed data** (not generated in-repo).

Primary model FES metric: **OPES kernel STATE** (PLUMED `FES_from_State` parity). See [`docs/opes_postprocessing.md`](docs/opes_postprocessing.md).
The manuscript is the [`third_party/boltz-tps-paper`](third_party/boltz-tps-paper) submodule ([`docs/manuscript.md`](docs/manuscript.md)). Derived natives, Boltz prep, and MSA live in gitignored `cache/`; campaign trees are grouped as in [`docs/outputs_layout.md`](docs/outputs_layout.md).

## Mission (main branch)

- Efficient **model-distribution** sampler along important CVs (perturbed or unperturbed Boltz-family checkpoints).
- **MDD panel** prep/eval CLI (`tps-cofolding prep|ref-fes|eval|plot mdd …`).
- OPES/PLUMED bias stack and TPS kernel under `evaluation/tps/`.

Removed from main: in-repo Amber/TorchMD/GB99dms force fields, fine-tuning (`training/`), and toy benchmarks (alanine, trypsin, GB99dms catalog, TorchMD thermodynamics ingest).

## OpenMM-style API (recommended)

Script TPS+OPES MCMC with an OpenMM-shaped surface (`Model` → `System.addPotential` → `Simulation.step`). See [`docs/openmm_style_api.md`](docs/openmm_style_api.md).

```python
from tps_cofolding import Model, TPSIntegrator, TorchOPESPotential
from tps_cofolding.app import Simulation, Topology, StateDataReporter

topology = Topology.from_yaml("data/boltz_yamls/pilot/chignolin.yaml")
model = Model("boltz-2")
system = model.createSystem(topology, device="cuda:0")
system.setCollectiveVariables(["rg", "rmsd"], reference_coords=native, ca_indices=ca)
system.addPotential(TorchOPESPotential(cvs=("rg", "rmsd"), barrier=50.0, biasfactor=10.0))
sim = Simulation(topology, system, TPSIntegrator(temperature=300.0))
sim.step(1000)
```

Dry-run without GPU: `python examples/openmm_style_tps.py --dry-run`.

Campaign YAML / `run_tps_fes` remains available for FES collection. Retired
studies, suite scoring, and paper batch scripts are listed in
[`docs/deprecated.md`](docs/deprecated.md).

## Setup

Recommended (pixi workspace):

```bash
cd tps-cofolding
bash scripts/pixi/install_project.sh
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
pip install -e ".[boltz,dev,cli,allatom,analysis,plumed]"
pip install -e third_party/boltz
export BOLTZ_CACHE="${BOLTZ_CACHE:-$PWD/.cache/boltz}"
```

## Enhanced sampling (PLUMED2)

Configure bias in campaign YAML under **`bias:`** (see [`docs/plumed_bias.md`](docs/plumed_bias.md)).

**OPES plugin** (once per environment; serial parity / default `pixi run`):

```bash
pixi run build-plumed-opes-serial
```

For MPI walkers, build the MPI kernel with opes baked in (no separate `.so`):

```bash
pixi run -e mpi build-plumed-mpi
```

Legacy/manual build against an explicit runtime prefix:

```bash
pixi run -e plumed-build bash scripts/build_plumed_opes.sh
```

```bash
pixi run doctor
pixi run doctor --strict
```

## Quickstart (MDD — 1a9u)

```bash
tps-cofolding prep mdd --target 1a9u
tps-cofolding ref-fes mdd --target 1a9u -o outputs/ref_fes/1a9u
tps-cofolding eval mdd --target 1a9u \
  --yaml data/campaigns/eval/mdd_tps_boltz_eval.yaml \
  --reference-fes outputs/ref_fes/1a9u/fes_ligand_rmsd_ligand_contacts.npz \
  -o outputs/tps_fes/1a9u
```

Replica-exchange studies: `tps-cofolding study replica-exchange --yaml data/campaigns/studies/…`.

## Tests

```bash
source scripts/pixi/env.sh
pixi run test
# or: pytest tests/ -m "not integration and not cuda"
```

GPU tests:

```bash
pixi run test-cuda
```

Integration tests gated on `TPS_COFOLDING_ZENODO_DATA=1`.

## Scope (main)

- Pretrained **Boltz-family** checkpoints — no adjoint/BM training loop in-repo
- Forward kernel: `BoltzHeunKernel` + EDM Heun rollouts (`edm_sampler`)
- MD reference FES: external `.npz` or user-provided trajectories

Extracted from [cofolding-boltzmann](https://github.com/) via `scripts/extract_from_monorepo.sh`.

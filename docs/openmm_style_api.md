# OpenMM-Style MCMC API

This document describes the recommended public Python API for running TPS+OPES MCMC over cofolding models. The API mirrors [OpenMM](http://openmm.org) and [openmm-plumed](https://github.com/openmm/openmm-plumed) so MD practitioners can script enhanced sampling without learning a bespoke TPS stack.

## OpenMM mapping

| OpenMM | tps-cofolding | Notes |
|--------|---------------|-------|
| `ForceField` | **`Model`** | Cofolding backend (`"boltz-2"`, `"decaf"`, `"protenix"`) — not a physical force field |
| `System` | **`System`** | Kernel + `Potential` list + CV wiring |
| `Force` | **`Potential`** | Bias or Boltzmann energy (MCMC, not MD forces) |
| `Integrator` | **`TPSIntegrator`** | MCMC move policy (shoot/reshuffle, temperature) |
| `Simulation` | **`Simulation`** | `step(n)` = `n` Metropolis MC moves |
| `Context` | **`Context`** | Current path, step count, positions |
| `openmmplumed.PlumedForce` | **`PlumedPotential(script)`** | Raw multiline PLUMED input string |

## Quick start

```python
from tps_cofolding import Model, TPSIntegrator, TorchOPESPotential
from tps_cofolding.app import Simulation, Topology, StateDataReporter

topology = Topology.from_yaml("data/boltz_yamls/torchmd/chignolin.yaml", name="chignolin")
model = Model("boltz-2")
system = model.createSystem(topology, device="cuda:0", n_sde_steps=32)
system.setCollectiveVariables(["rg", "rmsd"], reference_coords=native, ca_indices=ca_indices)
system.addPotential(TorchOPESPotential(cvs=("rg", "rmsd"), barrier=50.0, biasfactor=10.0))

integrator = TPSIntegrator(temperature=300.0, reshuffle_prob=0.2, seed=7)
sim = Simulation(topology, system, integrator)
sim.reporters.append(StateDataReporter("mc.jsonl", 1))
sim.step(1000)
fes = sim.free_energy(cv_x="rg", cv_y="rmsd")
```

Run without GPU:

```bash
python examples/openmm_style_tps.py --dry-run --n-steps 20
```

## Potentials

### Sampling bias (choose one)

- **`TorchOPESPotential`** — GPU-native OPES (`engine=torch` parity oracle)
- **`PlumedPotential(script)`** — full PLUMED script (like `openmmplumed.PlumedForce`)

```python
from tps_cofolding.plumed import PlumedPotential

system.addPotential(PlumedPotential("""
opes: OPES_METAD ARG=rg,rmsd PACE=1 BARRIER=50 SIGMA=0.05,0.05 BIASFACTOR=10
"""))
```

### Physical energy (optional, at most one)

- **`AmberGBPotential(artifact_path=...)`** — GB99dms / Amber+GB (requires explicit H)
- **`AMAROPotential(...)`** — AMARO NNP (heavy-atom backends)

### Walls (any number)

- **`WallPotential(cv=..., at=..., kappa=..., kind="upper"|"lower")`**

Walls are folded into a `CompositeBias` with the primary sampling bias.

## Composition rules (v1)

1. At most **one** sampling bias (`TorchOPESPotential` or `PlumedPotential`).
2. At most **one** energy potential.
3. Any number of `WallPotential`s (require a sampling bias).
4. `kbt` is derived from `TPSIntegrator.temperature` unless a potential sets its own `kbt=`.

## Collective variables

String names (`"rg"`, `"rmsd"`) or dict specs for parameterized CVs:

```python
system.setCollectiveVariables(
    [{"name": "phi", "type": "torsion", "atoms": [4, 6, 8, 14]},
     {"name": "psi", "type": "torsion", "atoms": [6, 8, 14, 16]}],
    scale_distance_to_nm=False,
)
```

See `src/tps_cofolding/evaluation/alanine_dipeptide_cvs.py` for alanine Ramachandran helpers.

## Advanced / internal API

The underlying engine remains:

- `tps_cofolding.evaluation.tps.run_tps` / `run_tps_fes`
- Campaign YAML (`bias:`, `system:`, `rollout:`)
- CLI `tps-cofolding eval ...`

Use these for benchmark suite automation; prefer the OpenMM-style API for interactive scripts and new workflows.

## Out of scope (v1 follow-ups)

- **Multi-walker OPES** (`run_tps_walkers`) — future `TPSIntegrator(n_walkers=R)`
- **OneOPES composite PLUMED** (`PlumedCompositeBias`) — multithermal + explore bundles

## Package layout

```
tps_cofolding          # Model, System, TPSIntegrator, *Potential
tps_cofolding.app      # Simulation, Topology, StateDataReporter
tps_cofolding.plumed   # PlumedPotential
```

Design spec: [`docs/superpowers/specs/2026-07-08-openmm-style-mcmc-api-design.md`](superpowers/specs/2026-07-08-openmm-style-mcmc-api-design.md)

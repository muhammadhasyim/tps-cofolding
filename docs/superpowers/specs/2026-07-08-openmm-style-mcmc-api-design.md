# OpenMM-Style MCMC API Design Spec

**Date:** 2026-07-08  
**Status:** Approved

## Goal

Give users an OpenMM-shaped Python API that "pretends" to be Molecular Dynamics but drives the existing TPS+OPES MCMC engine over cofolding models, with PLUMED and native Torch OPES exposed as interchangeable `Potential`s.

## Architecture

A thin facade layered on the existing `run_tps` engine (`src/tps_cofolding/evaluation/tps/loop.py`). New classes translate OpenMM's object graph into today's `TPSForwardKernel` + `EnhancedSamplingBias` + `EnergyFunction` primitives. No engine rewrite; the facade composes existing pieces.

## Design Decisions

- Mirror OpenMM's lifecycle and split, with MCMC-honest names:
  - `openmm` → `tps_cofolding` (core: `Model`, `System`, `TPSIntegrator`, `*Potential`)
  - `openmm.app` → `tps_cofolding.app` (`Simulation`, `Topology`, reporters)
  - `openmmplumed` → `tps_cofolding.plumed` (`PlumedPotential`)
- Cofolding model is NOT a "ForceField": it is `Model` (the thing you pick like Amber vs CHARMM).
- Bias/energy contributions are `Potential`s (NOT "Force" — this is MCMC). Added via `system.addPotential(...)`.
- PLUMED and native Torch OPES are peer `Potential` subclasses: `PlumedPotential(script)` and `TorchOPESPotential(...)`.
- `simulation.step(n)` = `n` Metropolis MC moves (each move = one TPS proposal: shoot/reshuffle + accept/reject).
- Physical Boltzmann energy (Amber/GB/AMARO) is also a `Potential` on the `System`; Metropolis uses the sum.
- New API is the primary public surface; old `run_tps`/`run_tps_fes` remain as the internal engine and are documented as advanced/internal.

## Class Table (OpenMM mapping)

| OpenMM concept | Our analogue | Role |
|---|---|---|
| `ForceField` | `Model` | Load cofolding backend (`"boltz-2"`, `"decaf"`, `"protenix"`) |
| `System` | `System` | Holds generative kernel wiring + list of `Potential`s |
| `Force` | `Potential` | Bias or physical energy contributing to Metropolis |
| `Integrator` | `TPSIntegrator` | MCMC move policy (shooting/reshuffle, temperature, SDE steps) |
| `Simulation` | `Simulation` | High-level driver: `step(n)`, reporters, context |
| `Context` | `Context` | Current path/positions, step count, evaluate potentials |
| `Platform` | deferred / thin | Device selection (`cuda:0`); not a full OpenMM Platform matrix in v1 |

## Canonical Usage

```python
from tps_cofolding import Model, TPSIntegrator, TorchOPESPotential, AmberGBPotential
from tps_cofolding.app import Simulation, Topology, StateDataReporter
from tps_cofolding.plumed import PlumedPotential

topology = Topology.from_yaml("data/boltz_yamls/torchmd/chignolin.yaml")
model = Model("boltz-2")
system = model.createSystem(topology, device="cuda:0", n_sde_steps=32)
system.setCollectiveVariables(["rg", "rmsd"], reference_coords=native, ca_indices=ca)

system.addPotential(TorchOPESPotential(cvs=("rg", "rmsd"), barrier=50.0, biasfactor=10.0, pace=1))
system.addPotential(AmberGBPotential(artifact_path="data/energy_artifacts/gb99dms/chignolin.pt"))
# or full PLUMED script instead of TorchOPESPotential:
# system.addPotential(PlumedPotential("opes: OPES_METAD ARG=rg,rmsd PACE=1 BARRIER=50 SIGMA=0.05,0.05"))

integrator = TPSIntegrator(temperature=300.0, reshuffle_prob=0.2, seed=7)
sim = Simulation(topology, system, integrator)
sim.reporters.append(StateDataReporter("mc.jsonl", 1))
sim.context.setPositions(native)
sim.step(1000)
fes = sim.free_energy(cv_x="rg", cv_y="rmsd")
```

## Internal Mapping

- `Model.createSystem` → `build_boltz_eval_session` + `build_tps_kernel_from_session` + `capability_for_session`
- `TorchOPESPotential` / `WallPotential` → `build_bias(...)`
- `PlumedPotential(script)` → `PlumedScriptBias` over `PlumedMDSession`
- `AmberGBPotential` / `AMAROPotential` → `build_energy_fn` / `build_boltzmann_energy_fn`
- `System.setCollectiveVariables` → `make_gpu_cv_fn_from_specs`
- `Simulation.step` → `run_tps(...)`
- `Simulation.free_energy` → `estimate_opes_kernel_fes`

## Composition Rules (v1)

- At most one "sampling" bias potential (`TorchOPESPotential` or `PlumedPotential`). More → `ValueError`.
- Any number of `WallPotential`s → folded into `CompositeBias`. Walls require a sampling bias present.
- At most one energy potential (`AmberGBPotential` or `AMAROPotential`). More → `ValueError`.
- `kbt` derived from `integrator.temperature`: `kbt = 0.00831446261815324 * T_kelvin`. Potentials inherit it (their own `kbt` defaults to `None` = inherit).

## Scope / Non-Goals (v1)

- **Multi-walker OPES** (`run_tps_walkers`): v1 `Simulation.step` wraps single-chain `run_tps`. Future `TPSIntegrator(n_walkers=R)`.
- **OneOPES composite PLUMED bias** (`PlumedCompositeBias`): not a drop-in for the 2-arg `EnhancedSamplingBias` protocol. v1 `PlumedPotential(script)` covers single-action explore/metad/opes.

## Collective Variables

`make_gpu_cv_fn_from_specs` accepts `CVSpec = str | dict`. Simple named CVs are strings; parameterized CVs are dicts (e.g. torsion for alanine dipeptide).

```python
system.setCollectiveVariables(
    [{"name": "phi", "type": "torsion", "atoms": [4, 6, 8, 14]},
     {"name": "psi", "type": "torsion", "atoms": [6, 8, 14, 16]}],
    scale_distance_to_nm=False,
)
```

## File Structure

- Core facade: `src/tps_cofolding/api/{topology,model,system,potential,integrator,simulation,reporters,units}.py`
- App namespace: `src/tps_cofolding/app.py`
- Plumed namespace: `src/tps_cofolding/plumed.py`
- New bias: `src/tps_cofolding/physics/bias/plumed_script.py`
- Tests: `tests/api/test_*.py`

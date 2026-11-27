#!/usr/bin/env python
"""Transition path sampling through the OpenMM-style interface ``tps_cofolding.api``.

    python examples/openmm_style_tps.py                        the analytic double well, on the CPU, in seconds
    python examples/openmm_style_tps.py --boltz INPUT.yaml     a Boltz-2 input (needs the boltz2 extra, a GPU and
                                                               the Boltz-2 weights)

The interface mirrors OpenMM: a ``Model`` turns a ``Topology`` into a ``System`` (the model's forward kernel, its
collective variables and the potentials that enter the acceptance), a ``TPSIntegrator`` holds the move settings,
and a ``Simulation`` runs shooting moves on the sampler inputs of one path and calls its reporters every round.
Here an OPES MetaD bias acts on the collective variables; ``StateDataReporter`` writes one JSON line per round.

The interface drives one path. The replica ladders, the many walkers and the checkpoints of the paper's runs are
in the campaign driver (``tps-cofolding run``).
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

from tps_cofolding.api import Model, System, TorchOPESPotential, Topology, TPSIntegrator
from tps_cofolding.api.reporters import StateDataReporter
from tps_cofolding.api.simulation import Simulation


def double_well_system() -> System:
    """The analytic double well of ``tps_cofolding.backends.toy`` as a System, with its two coordinates as CVs."""
    from tps_cofolding.backends.base import CofoldBackendCapability
    from tps_cofolding.backends.toy import build_double_well

    toy = build_double_well(n_steps=64)
    system = System(
        kernel=toy.kernel,
        capability=CofoldBackendCapability(name="toy_double_well", n_atoms=toy.model.n_atoms, has_explicit_hydrogens=False),
        device="cpu",
    )
    system.cv_fn, system.cv_names = toy.cv_fn, ("well", "spectator")
    return system


def boltz_system(boltz_yaml: Path, work_dir: Path) -> System:
    """A Boltz-2 input as a System, with the radius of gyration of its atoms as CV (in nm)."""
    system = Model("boltz-2").createSystem(Topology.from_yaml(boltz_yaml), device="cuda:0", work_dir=work_dir)
    system.setCollectiveVariables(["rg"])
    return system


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--boltz", type=Path, help="a Boltz-2 input file; without it, the analytic double well")
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0, help="random-number seed of the moves")
    parser.add_argument("--out", type=Path, default=None, help="folder of the report (default: a temporary one)")
    args = parser.parse_args()

    out = args.out or Path(tempfile.mkdtemp(prefix="openmm_style_tps_"))
    out.mkdir(parents=True, exist_ok=True)
    if args.boltz is None:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
        system, topology = double_well_system(), Topology(boltz_yaml="double_well")
        bias = TorchOPESPotential(cvs=("well", "spectator"), barrier=12.0 * 2.49434, biasfactor=10.0,
                                  sigma_min=[0.05, 0.05])
    else:
        system, topology = boltz_system(args.boltz, out / "boltz"), Topology.from_yaml(args.boltz)
        bias = TorchOPESPotential(cvs=("rg",), barrier=30.0, biasfactor=10.0)
    system.addPotential(bias)

    integrator = TPSIntegrator(temperature=300.0, reshuffle_prob=0.0, seed=args.seed)
    simulation = Simulation(topology, system, integrator)
    report = out / "rounds.jsonl"
    simulation.reporters.append(StateDataReporter(str(report), report_interval=10))
    simulation.step(args.rounds)

    state = simulation.context.getState(getCollectiveVariables=True)
    rows = [json.loads(line) for line in report.read_text().splitlines()]
    accepted = sum(bool(r.get("accepted")) for r in rows)
    print(f"{state.getStepCount()} rounds; CVs of the last path {state.getCollectiveVariables().tolist()}")
    print(f"{len(rows)} reported rounds in {report} ({accepted} of them accepted); keys: {sorted(rows[-1])}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""OpenMM-style TPS+OPES example (Model → System → Simulation.step).

Dry-run mode uses a fake kernel so the script completes without GPU/Boltz::

    python examples/openmm_style_tps.py --dry-run --n-steps 20
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from tps_cofolding import Model, TPSIntegrator, TorchOPESPotential
from tps_cofolding.app import Simulation, StateDataReporter, Topology
from tps_cofolding.api.system import System
from tps_cofolding.backends.base import CofoldBackendCapability
from tps_cofolding.evaluation.tps.kernel import TPSPath


def _always_reactive(_sigmas: list[float]) -> bool:
    return True


class _DryRunKernel:
    n_steps: int = 8

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    def generate_path(self, *, batch_size: int = 1) -> TPSPath:
        L = self.n_steps
        base = torch.linspace(10.0, 0.1, L + 1).view(L + 1, 1, 1, 1)
        traj = base.expand(L + 1, batch_size, 4, 3).clone()
        sigmas = torch.linspace(10.0, 0.1, L + 1)
        return TPSPath(trajectory=traj, sigmas=sigmas)

    def generate_suffix(
        self,
        x_k: torch.Tensor,
        start_step: int,
        *,
        batch_size: int | None = None,
    ) -> TPSPath:
        del batch_size
        L = self.n_steps
        n_suffix = L - start_step
        frames = [x_k.unsqueeze(0)]
        for j in range(n_suffix):
            frame = x_k.clone()
            frame[..., 0, 0] = float(start_step + j + 1)
            frames.append(frame.unsqueeze(0))
        traj = torch.cat(frames, dim=0)
        sigmas = torch.linspace(5.0, 0.1, n_suffix + 1)
        return TPSPath(trajectory=traj, sigmas=sigmas)


def _dry_run_system(n_atoms: int = 4) -> System:
    cap = CofoldBackendCapability(name="dry_run", n_atoms=n_atoms, has_explicit_hydrogens=False)
    system = System(kernel=_DryRunKernel(), capability=cap, device="cpu")
    ref = np.zeros((n_atoms, 3))
    ca = np.arange(n_atoms)
    system.setCollectiveVariables(["rg", "rmsd"], reference_coords=ref, ca_indices=ca)
    system.addPotential(
        TorchOPESPotential(cvs=("rg", "rmsd"), barrier=5.0, biasfactor=10.0, pace=1),
    )
    return system


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Use a fake kernel (no GPU/Boltz required)",
    )
    parser.add_argument("--n-steps", type=int, default=20, help="Metropolis MC moves")
    parser.add_argument(
        "--yaml",
        type=Path,
        default=Path("data/boltz_yamls/torchmd/chignolin.yaml"),
        help="Boltz YAML for production runs",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("-o", "--output-dir", type=Path, default=Path("outputs/openmm_style_tps"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "mc.jsonl"

    if args.dry_run:
        topology = Topology(boltz_yaml=args.yaml, name="dry_run")
        system = _dry_run_system()
        reactivity_fn = _always_reactive
    else:
        topology = Topology.from_yaml(args.yaml, name=topology_stem(args.yaml))
        model = Model("boltz-2")
        system = model.createSystem(
            topology,
            device=args.device,
            n_sde_steps=32,
            work_dir=args.output_dir / "session",
        )
        # User must set CVs with native reference for production; placeholder zeros:
        n_atoms = system.capability.n_atoms
        ref = np.zeros((n_atoms, 3))
        ca = np.arange(min(n_atoms, 10))
        system.setCollectiveVariables(["rg", "rmsd"], reference_coords=ref, ca_indices=ca)
        system.addPotential(
            TorchOPESPotential(cvs=("rg", "rmsd"), barrier=50.0, biasfactor=10.0, pace=1),
        )
        reactivity_fn = None

    integrator = TPSIntegrator(temperature=300.0, reshuffle_prob=0.1, seed=42)
    sim = Simulation(topology, system, integrator, reactivity_fn=reactivity_fn)
    sim.reporters.append(StateDataReporter(str(log_path), 1))
    sim.step(args.n_steps)

    n_kernels = int(getattr(sim._bias, "n_kernels", 0))
    print(f"Completed {args.n_steps} MC steps; n_kernels={n_kernels}; log={log_path}")

    if n_kernels >= 1:
        try:
            fes = sim.free_energy(cv_x="rg", cv_y="rmsd", min_kernels=1)
            print(
                f"FES grid shape: {fes.fes_2d_kbt.shape}, "
                f"min(F/kBT)={float(np.min(fes.fes_2d_kbt)):.3f}",
            )
        except RuntimeError as exc:
            print(f"FES estimate skipped: {exc}")


def topology_stem(yaml_path: Path) -> str:
    return yaml_path.stem


if __name__ == "__main__":
    main()

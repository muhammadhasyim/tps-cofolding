"""Smoke tests for AMARO brute-force MD (ASE + torchmd-net)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tps_cofolding.paths import repo_root
from tps_cofolding.physics.amaro_md import (
    AmaroCalculator,
    AmaroMdConfig,
    load_alanine_dipeptide_noh,
    run_amaro_langevin_md,
)
from tps_cofolding.physics.amaro_md.topology import load_noh_pdb
from tps_cofolding.physics.forcefield.amaro import (
    AmaroEnergyFunction,
    download_amaro_checkpoint,
    load_amaro_model,
)


def test_load_alanine_dipeptide_noh_heavy_atom_count() -> None:
    pdb = repo_root() / "data/external/alanine_dipeptide.pdb"
    if not pdb.is_file():
        pytest.skip(f"missing {pdb}")
    bundle = load_alanine_dipeptide_noh(pdb)
    assert len(bundle.atoms) == 10
    assert int(bundle.bead_assignment.heavy_mask.sum()) == 10
    assert len(bundle.atom_keys) == 10


def test_amaro_calculator_energy_forces_finite() -> None:
    pytest.importorskip("torchmdnet")
    pdb = repo_root() / "data/external/alanine_dipeptide.pdb"
    if not pdb.is_file():
        pytest.skip(f"missing {pdb}")
    bundle = load_alanine_dipeptide_noh(pdb)
    ckpt = download_amaro_checkpoint(cache_dir=repo_root() / ".cache/amaro")
    scorer = AmaroEnergyFunction(
        model=load_amaro_model(ckpt, device="cpu"),
        bead_assignment=bundle.bead_assignment,
        device=torch.device("cpu"),
    )
    atoms = bundle.atoms.copy()
    atoms.calc = AmaroCalculator(scorer)
    energy = atoms.get_potential_energy()
    forces = atoms.get_forces()
    assert np.isfinite(energy)
    assert forces.shape == (len(atoms), 3)
    assert np.isfinite(forces).all()


@pytest.mark.cuda
@pytest.mark.integration
def test_run_amaro_langevin_md_smoke(tmp_path: Path) -> None:
    pytest.importorskip("torchmdnet")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    pdb = repo_root() / "data/external/alanine_dipeptide.pdb"
    if not pdb.is_file():
        pytest.skip(f"missing {pdb}")

    bundle = load_alanine_dipeptide_noh(pdb)
    meta = run_amaro_langevin_md(
        bundle,
        tmp_path / "smoke",
        config=AmaroMdConfig(
            n_frames=5,
            equilibration_steps=20,
            frame_stride_fs=50.0,
            dt_fs=1.0,
            checkpoint_every_frames=1,
            device="cuda:0",
            amaro_cache_dir=repo_root() / ".cache/amaro",
        ),
    )
    assert meta["n_frames"] == 5
    assert (tmp_path / "smoke" / "trajectory.h5").is_file()
    assert (tmp_path / "smoke" / "phi_rad.npy").is_file()
    assert (tmp_path / "smoke" / "psi_rad.npy").is_file()

    import mdtraj

    traj = mdtraj.load(str(tmp_path / "smoke" / "trajectory.h5"))
    assert traj.n_frames == 5
    assert traj.n_atoms == 10
    phi = np.load(tmp_path / "smoke" / "phi_rad.npy")
    psi = np.load(tmp_path / "smoke" / "psi_rad.npy")
    assert phi.shape == (5,)
    assert psi.shape == (5,)
    assert np.isfinite(phi).all()
    assert np.isfinite(psi).all()


def test_load_noh_pdb_parses_fixture_elements() -> None:
    pdb = repo_root() / "data/external/alanine_dipeptide.pdb"
    if not pdb.is_file():
        pytest.skip(f"missing {pdb}")
    elements, names, resnames, coords = load_noh_pdb(pdb)
    assert elements.size == 10
    assert coords.shape == (10, 3)
    assert "ALA" in set(resnames.tolist())

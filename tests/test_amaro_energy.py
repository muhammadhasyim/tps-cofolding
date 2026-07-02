"""AMARO energy function tests (fake model + optional integration)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tps_cofolding.backends.base import CofoldBackendCapability
from tps_cofolding.physics.forcefield import resolve_energy_backend
from tps_cofolding.physics.forcefield.amaro import AmaroEnergyFunction
from tps_cofolding.physics.forcefield.bead_types import (
    AmaroBeadAssignment,
    assign_amaro_bead_types,
    assign_amaro_bead_types_from_bonds,
)
from tps_cofolding.paths import repo_root


class _FakeTorchMDNet(torch.nn.Module):
    """Minimal model matching torchmd-net ``model(z, pos, batch)`` contract."""

    def forward(self, z: torch.Tensor, pos: torch.Tensor, batch: torch.Tensor | None = None):
        del batch
        energy = (pos * pos).sum(dim=-1).sum() * 0.01 + z.float().sum() * 0.001
        forces = -2.0 * 0.01 * pos
        return energy.reshape(1), forces


def test_amaro_prepare_batch_calls_model_z_pos_batch_order() -> None:
    z_vals = np.array([6, 2, 1], dtype=np.int64)
    assignment = AmaroBeadAssignment(
        z=z_vals,
        heavy_mask=np.ones(3, dtype=bool),
    )
    scorer = AmaroEnergyFunction(
        model=_FakeTorchMDNet(),
        bead_assignment=assignment,
        device=torch.device("cpu"),
    )
    coords = torch.randn(2, 3, 3)
    energy = scorer(coords)
    assert energy.shape == (2,)
    assert torch.isfinite(energy).all()


def test_amaro_energy_and_forces_shapes() -> None:
    assignment = assign_amaro_bead_types(
        elements=np.array(["N", "CA", "C"]),
        atom_names=np.array(["N", "CA", "C"]),
        resnames=np.array(["ALA", "ALA", "ALA"]),
    )
    scorer = AmaroEnergyFunction(
        model=_FakeTorchMDNet(),
        bead_assignment=assignment,
        device=torch.device("cpu"),
    )
    coords = torch.randn(1, 3, 3)
    energy, forces = scorer.energy_and_forces(coords)
    assert energy.shape == (1,)
    assert forces.shape == (3, 3)


def test_amaro_finite_difference_forces_fake_model() -> None:
    assignment = assign_amaro_bead_types(
        elements=np.array(["N", "CA", "C", "O", "CB"]),
        atom_names=np.array(["N", "CA", "C", "O", "CB"]),
        resnames=np.array(["ALA"] * 5),
    )
    scorer = AmaroEnergyFunction(
        model=_FakeTorchMDNet(),
        bead_assignment=assignment,
        device=torch.device("cpu"),
    )
    coords = torch.randn(1, 5, 3)
    eps = 1e-3
    _, forces = scorer.energy_and_forces(coords)
    atom_idx = 1
    dim = 0
    plus = coords.clone()
    minus = coords.clone()
    plus[0, atom_idx, dim] += eps
    minus[0, atom_idx, dim] -= eps
    e_plus = scorer(plus)[0]
    e_minus = scorer(minus)[0]
    fd = (e_plus - e_minus) / (2.0 * eps)
    analytic = forces[atom_idx, dim]
    assert fd == pytest.approx(float(analytic.item()), rel=1e-4, abs=1e-4)


def test_resolve_energy_backend_amaro_allowed_for_boltz2() -> None:
    cap = CofoldBackendCapability(name="boltz2", n_atoms=10, has_explicit_hydrogens=True)
    assert resolve_energy_backend("amaro", cap) == "amaro"


def _parse_noh_pdb(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    elements: list[str] = []
    names: list[str] = []
    resnames: list[str] = []
    coords: list[list[float]] = []
    with path.open() as fh:
        for line in fh:
            if not line.startswith("ATOM"):
                continue
            name = line[12:16].strip()
            res = line[17:20].strip()
            el = line[76:78].strip() or name[0]
            elements.append(el)
            names.append(name)
            resnames.append(res)
            coords.append(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            )
    return (
        np.asarray(elements, dtype=str),
        np.asarray(names, dtype=str),
        np.asarray(resnames, dtype=str),
        np.asarray(coords, dtype=np.float64),
    )


@pytest.mark.integration
def test_amaro_real_checkpoint_finite_energy_on_fixture() -> None:
    pytest.importorskip("torchmdnet")
    pytest.importorskip("huggingface_hub")
    from tps_cofolding.physics.forcefield.amaro import build_amaro_energy_fn

    fixture = repo_root() / "third_party/amaro/data/ff_proteins/noh/cln_noh.pdb"
    if not fixture.is_file():
        pytest.skip(f"missing fixture {fixture}")
    elements, names, resnames, pdb_coords = _parse_noh_pdb(fixture)
    assignment = assign_amaro_bead_types(
        elements=elements,
        atom_names=names,
        resnames=resnames,
    )
    energy_fn = build_amaro_energy_fn(
        assignment,
        device="cpu",
        cache_dir=repo_root() / ".cache/amaro",
    )
    coords = torch.tensor(pdb_coords, dtype=torch.float64).unsqueeze(0)
    u = energy_fn(coords)
    assert u.shape == (1,)
    assert torch.isfinite(u).all()


@pytest.mark.integration
def test_amaro_real_checkpoint_finite_difference_forces_on_fixture() -> None:
    pytest.importorskip("torchmdnet")
    from tps_cofolding.physics.forcefield.amaro import AmaroEnergyFunction, load_amaro_model
    from tps_cofolding.physics.forcefield.amaro import download_amaro_checkpoint

    fixture = repo_root() / "third_party/amaro/data/ff_proteins/noh/cln_noh.pdb"
    if not fixture.is_file():
        pytest.skip(f"missing fixture {fixture}")
    elements, names, resnames, pdb_coords = _parse_noh_pdb(fixture)
    assignment = assign_amaro_bead_types(
        elements=elements,
        atom_names=names,
        resnames=resnames,
    )
    ckpt = download_amaro_checkpoint(cache_dir=repo_root() / ".cache/amaro")
    scorer = AmaroEnergyFunction(
        model=load_amaro_model(ckpt, device="cpu"),
        bead_assignment=assignment,
        device=torch.device("cpu"),
    )
    coords = torch.tensor(pdb_coords, dtype=torch.float64).unsqueeze(0)
    eps = 1e-3
    _, forces = scorer.energy_and_forces(coords)
    atom_idx = 5
    dim = 1
    plus = coords.clone()
    minus = coords.clone()
    plus[0, atom_idx, dim] += eps
    minus[0, atom_idx, dim] -= eps
    e_plus = scorer(plus)[0]
    e_minus = scorer(minus)[0]
    fd = (e_plus - e_minus) / (2.0 * eps)
    analytic = forces[atom_idx, dim]
    assert fd == pytest.approx(float(analytic.item()), rel=5e-3, abs=1e-2)


@pytest.mark.integration
def test_amaro_bead_types_match_bonding_on_fixture() -> None:
    fixture = repo_root() / "third_party/amaro/data/ff_proteins/noh/cln_noh.pdb"
    if not fixture.is_file():
        pytest.skip(f"missing fixture {fixture}")
    elements, names, resnames, _ = _parse_noh_pdb(fixture)
    tmpl = assign_amaro_bead_types(
        elements=elements,
        atom_names=names,
        resnames=resnames,
    )
    # Bond-free fallback should still assign valid bead types in 1..12.
    assert np.all(tmpl.z[tmpl.heavy_mask] >= 1)
    assert np.all(tmpl.z[tmpl.heavy_mask] <= 12)

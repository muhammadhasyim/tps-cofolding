"""Numpy parity tests for Wave 0 PLUMED-study collective variables."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from tps_cofolding.backends.boltz.constants import NONPOLYMER_MOL_TYPE, PROTEIN_MOL_TYPE
from tps_cofolding.backends.boltz.cv_geometric import native_contacts_q_from_coords
from tps_cofolding.backends.boltz.cv_pose import (
    PoseCVIndexer,
    funnel_proj_from_coords,
    funnel_radial_from_coords,
    funnel_wall_from_coords,
    funnel_wall_radius_boundary,
    funnel_wall_value,
    ligand_phi_from_coords,
    ligand_rho_from_coords,
    ligand_theta_from_coords,
    make_funnel_wall_cv,
)


def _q_switch_numpy(
    distance: float,
    ref: float,
    *,
    beta: float = 5.0,
    lambda_val: float = 1.5,
    d0: float = 0.0,
) -> float:
    """PLUMED native-Q switch (coordinates in Å, beta in Å⁻¹)."""
    if distance <= d0:
        return 1.0
    rdist = beta * (distance - lambda_val * ref)
    return 1.0 / (1.0 + math.exp(rdist))


def _native_contacts_q_numpy(
    coords: np.ndarray,
    reference: np.ndarray,
    *,
    seq_sep: int = 1,
    beta: float = 5.0,
    lambda_val: float = 1.5,
) -> float:
    n = coords.shape[0]
    if n < 2:
        return 0.0
    switches: list[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            if abs(i - j) < seq_sep:
                continue
            d = float(np.linalg.norm(coords[i] - coords[j]))
            ref_d = float(np.linalg.norm(reference[i] - reference[j]))
            switches.append(_q_switch_numpy(d, ref_d, beta=beta, lambda_val=lambda_val))
    if not switches:
        return 0.0
    return float(np.mean(switches))


def _make_test_structure(
    ref_coords: np.ndarray,
    *,
    n_protein_ca: int = 4,
    ligand_atoms: tuple[int, ...] = (4, 5),
) -> SimpleNamespace:
    n_atoms = ref_coords.shape[0]
    atoms = [{"name": "CA" if i < n_protein_ca else "C1"} for i in range(n_atoms)]
    prot_chain = {
        "mol_type": PROTEIN_MOL_TYPE,
        "atom_idx": 0,
        "atom_num": n_protein_ca,
        "res_idx": 0,
        "res_num": n_protein_ca,
    }
    lig_chain = {
        "mol_type": NONPOLYMER_MOL_TYPE,
        "atom_idx": n_protein_ca,
        "atom_num": len(ligand_atoms),
        "res_idx": n_protein_ca,
        "res_num": 1,
    }
    residues = [
        {"atom_idx": i, "atom_num": 1} for i in range(n_protein_ca)
    ] + [{"atom_idx": n_protein_ca, "atom_num": len(ligand_atoms)}]
    return SimpleNamespace(chains=[prot_chain, lig_chain], atoms=atoms, residues=residues)


def _make_pose_indexer(
    ref_coords: np.ndarray,
    *,
    n_protein_ca: int = 4,
    ligand_atoms: tuple[int, ...] = (4, 5),
    funnel_anchor: np.ndarray | None = None,
    funnel_axis: np.ndarray | None = None,
) -> PoseCVIndexer:
    """Minimal Boltz-like topology for protein Cα + ligand atoms."""
    structure = _make_test_structure(
        ref_coords,
        n_protein_ca=n_protein_ca,
        ligand_atoms=ligand_atoms,
    )
    return PoseCVIndexer(
        structure,
        ref_coords,
        pocket_radius=8.0,
        funnel_anchor=funnel_anchor,
        funnel_axis=funnel_axis,
    )


def test_native_contacts_q_matches_numpy_reference() -> None:
    ref = np.array(
        [
            [0.0, 0.0, 0.0],
            [3.8, 0.0, 0.0],
            [7.6, 0.0, 0.0],
            [11.4, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    perturbed = ref.copy()
    perturbed[2, 0] += 2.0
    coords_t = torch.as_tensor(perturbed, dtype=torch.float64)
    ref_t = torch.as_tensor(ref, dtype=torch.float64)

    expected = _native_contacts_q_numpy(perturbed, ref, seq_sep=1)
    out = native_contacts_q_from_coords(coords_t, ref_t, seq_sep=1)
    assert out.shape == ()
    assert float(out.item()) == pytest.approx(expected, rel=1e-6, abs=1e-6)
    assert 0.0 <= float(out.item()) <= 1.0


def test_native_contacts_q_is_one_for_reference() -> None:
    ref = np.array(
        [
            [0.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [0.0, 4.0, 0.0],
        ],
        dtype=np.float64,
    )
    coords_t = torch.as_tensor(ref, dtype=torch.float64)
    ref_t = torch.as_tensor(ref, dtype=torch.float64)
    out = native_contacts_q_from_coords(coords_t, ref_t, seq_sep=1)
    assert float(out.item()) == pytest.approx(1.0, abs=1e-4)


def test_funnel_proj_radial_match_plumed_components() -> None:
    anchor = np.array([1.0, 2.0, 3.0])
    ref = np.zeros((6, 3), dtype=np.float64)
    ref[4:6, 0] = [10.0, 12.0]
    ref[4:6, 1] = [4.0, 4.0]
    ref[4:6, 2] = [5.0, 7.0]
    indexer = _make_pose_indexer(ref, funnel_anchor=anchor, funnel_axis=[0.0, 0.0, 1.0])

    coords_t = torch.as_tensor(ref, dtype=torch.float64)
    lig_com = ref[4:6].mean(axis=0)
    d = lig_com - anchor
    expected_proj = float(d[2])
    expected_radial = float(math.sqrt(d[0] ** 2 + d[1] ** 2))

    proj = funnel_proj_from_coords(coords_t, indexer)
    radial = funnel_radial_from_coords(coords_t, indexer)
    assert float(proj.item()) == pytest.approx(expected_proj, rel=1e-6)
    assert float(radial.item()) == pytest.approx(expected_radial, rel=1e-6)


def test_funnel_wall_value_matches_oneopes_formula() -> None:
    r_vals = np.linspace(0.0, 0.5, 6)
    z_vals = np.linspace(0.0, 2.0, 5)
    alpha, zcc, rcyl, cone_offset = 0.5, 1.2, 0.2, 1.6
    for r in r_vals:
        for z in z_vals:
            cone = r + alpha * (-cone_offset + z)
            cyl = r - rcyl
            expected = cone if z < zcc else cyl
            out = funnel_wall_value(
                torch.tensor(r, dtype=torch.float64),
                torch.tensor(z, dtype=torch.float64),
            )
            assert float(out.item()) == pytest.approx(expected, rel=1e-6, abs=1e-6)


def test_funnel_wall_radius_boundary_is_zero_contour() -> None:
    alpha, zcc, rcyl, cone_offset = 0.5, 1.2, 0.2, 1.6
    z = torch.tensor([0.0, 0.8, 1.2, 1.5, 2.5], dtype=torch.float64)
    r_wall = funnel_wall_radius_boundary(
        z,
        alpha=alpha,
        zcc=zcc,
        rcyl=rcyl,
        cone_offset=cone_offset,
        at=0.0,
    )
    expected = torch.tensor(
        [
            alpha * (cone_offset - 0.0),
            alpha * (cone_offset - 0.8),
            rcyl,  # z == zcc uses cylinder branch (z < zcc is strict)
            rcyl,
            rcyl,
        ],
        dtype=torch.float64,
    )
    assert torch.allclose(r_wall, expected, rtol=1e-6, atol=1e-6)
    for zi, ri in zip(z.tolist(), r_wall.tolist(), strict=True):
        assert float(
            funnel_wall_value(
                torch.tensor(ri, dtype=torch.float64),
                torch.tensor(zi, dtype=torch.float64),
                alpha=alpha,
                zcc=zcc,
                rcyl=rcyl,
                cone_offset=cone_offset,
            ).item()
        ) == pytest.approx(0.0, abs=1e-6)


def test_ligand_spherical_coords_match_vmetad_tutorial() -> None:
    # No atom at the origin: a reference row there is an unresolved atom and
    # is left out of the host frame.
    ref = np.zeros((6, 3), dtype=np.float64)
    ref[:4, 0] = np.linspace(2.0, 11.0, 4)
    ref[4:6] = np.array([[14.0, 1.0, 2.0], [15.0, -1.0, 4.0]])
    indexer = _make_pose_indexer(ref)

    coords_t = torch.as_tensor(ref, dtype=torch.float64)
    host_com = ref[:4].mean(axis=0)
    lig_com = ref[4:6].mean(axis=0)
    d = lig_com - host_com
    rho = float(np.linalg.norm(d))
    theta = float(math.acos(d[2] / rho))
    phi = float(math.atan2(d[1], d[0]))

    assert float(ligand_rho_from_coords(coords_t, indexer).item()) == pytest.approx(rho, rel=1e-6)
    assert float(ligand_theta_from_coords(coords_t, indexer).item()) == pytest.approx(theta, rel=1e-6)
    assert float(ligand_phi_from_coords(coords_t, indexer).item()) == pytest.approx(phi, rel=1e-6)


def test_make_cv_function_registers_wave0_cvs() -> None:
    pytest.importorskip("openmm")
    from tps_cofolding.backends.boltz.cv_factory import make_cv_function

    ref = np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 4.0, 0.0]], dtype=np.float64)
    ref_t = torch.as_tensor(ref, dtype=torch.float64)
    coords_t = ref_t.clone()

    q_fn = make_cv_function("native_contacts", reference_coords=ref_t)
    q_out = q_fn(coords_t)
    assert 0.0 <= float(q_out.item()) <= 1.0

    pose_ref = np.zeros((6, 3), dtype=np.float64)
    pose_ref[:4, 0] = np.linspace(0.0, 9.0, 4)
    pose_ref[4:6] = np.array([[12.0, 1.0, 2.0], [13.0, -1.0, 4.0]])
    pose_t = torch.as_tensor(pose_ref, dtype=torch.float64)
    fake_structure = _make_test_structure(pose_ref)

    with patch(
        "tps_cofolding.io.boltz_npz_export.load_topo",
        return_value=(fake_structure, None),
    ):
        for name in ("funnel_proj", "funnel_radial", "ligand_rho"):
            fn = make_cv_function(
                name,
                reference_coords=pose_t,
                topo_npz=Path("/fake/topo.npz"),
                funnel_anchor=np.zeros(3),
            )
            out = fn(pose_t)
            assert out.shape == (), f"{name} should return scalar tensor"


def test_funnel_wall_defaults_match_cv_factory_and_pose() -> None:
    pytest.importorskip("openmm")
    from tps_cofolding.backends.boltz.cv_factory import make_cv_function

    pose_ref = np.zeros((6, 3), dtype=np.float64)
    pose_ref[:4, 0] = np.linspace(0.0, 9.0, 4)
    pose_ref[4:6] = np.array([[12.0, 1.0, 2.0], [13.0, -1.0, 4.0]])
    pose_t = torch.as_tensor(pose_ref, dtype=torch.float64)
    fake_structure = _make_test_structure(pose_ref)
    indexer = _make_pose_indexer(pose_ref)
    direct_fn = make_funnel_wall_cv("funnel_wall", indexer)
    direct_val = float(direct_fn(pose_t).item())

    with patch(
        "tps_cofolding.io.boltz_npz_export.load_topo",
        return_value=(fake_structure, None),
    ):
        factory_fn = make_cv_function(
            "funnel_wall",
            reference_coords=pose_t,
            topo_npz=Path("/fake/topo.npz"),
            funnel_anchor=np.zeros(3),
        )
        factory_val = float(factory_fn(pose_t).item())

    coords_val = float(funnel_wall_from_coords(pose_t, indexer).item())
    assert factory_val == pytest.approx(direct_val)
    assert coords_val == pytest.approx(direct_val)

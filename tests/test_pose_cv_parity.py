"""Live GPU CV path must match posthoc numpy recompute (MDD ligand CVs)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tps_cofolding.io.chain_types import NONPOLYMER_MOL_TYPE, PROTEIN_MOL_TYPE
from tps_cofolding.cvs.pose import (
    PoseCVIndexer,
    _ligand_pocket_distance_from_coords,
    _ligand_pose_rmsd_from_coords,
    build_pose_cv_indexer,
    make_ligand_pocket_distance_cv,
    make_ligand_pose_rmsd_cv,
    make_protein_ligand_contacts_cv,
)
from tps_cofolding.cvs.batch import _cv_batch
from tps_cofolding.cvs.registry import build_cv
from tps_cofolding.io.all_atom_topology import AllAtomTopology

_ANGSTROM_TO_NM = 0.1


def _make_test_structure(ref_coords: np.ndarray, *, n_protein_ca: int = 4):
    from types import SimpleNamespace

    n_atoms = ref_coords.shape[0]
    n_ligand = max(0, n_atoms - n_protein_ca)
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
        "atom_num": n_ligand,
        "res_idx": n_protein_ca,
        "res_num": 1,
    }
    residues = [{"atom_idx": i, "atom_num": 1} for i in range(n_protein_ca)]
    if n_ligand > 0:
        residues.append({"atom_idx": n_protein_ca, "atom_num": n_ligand})
    return SimpleNamespace(chains=[prot_chain, lig_chain], atoms=atoms, residues=residues)


def _make_all_atom_topology(ref_coords: np.ndarray) -> AllAtomTopology:
    n = ref_coords.shape[0]
    keys = [("A", i + 1, "CA" if i < 4 else "C1") for i in range(n)]
    heavy_mask = np.array([not k[2].startswith("H") for k in keys], dtype=bool)
    parents = np.arange(n, dtype=np.int64)
    return AllAtomTopology(
        atom_keys=tuple(keys),
        atomic_numbers=np.full(n, 6, dtype=np.int64),
        heavy_atom_mask=heavy_mask,
        parent_heavy_index=parents,
        heavy_to_all_index=np.arange(n, dtype=np.int64),
        residue_names={("A", i + 1): ("ALA" if i < 4 else "LIG") for i in range(n)},
    )


def _live_nm_vector(coords: np.ndarray, indexer) -> np.ndarray:
    x = torch.as_tensor(coords, dtype=torch.float64)
    return np.array(
        [
            float(_ligand_pose_rmsd_from_coords(x, indexer)) * _ANGSTROM_TO_NM,
            float(_ligand_pocket_distance_from_coords(x, indexer)) * _ANGSTROM_TO_NM,
        ],
        dtype=np.float64,
    )


def _ligand_rmsd_mdd_style_nm(coords_ang, reference_ang, *, protein_ca_idx, ligand_heavy_idx, ref_ligand_heavy) -> float:
    """Independent numpy reference: ligand heavy-atom RMSD (nm) after superposing the protein Cα on the reference."""
    ca_idx = np.asarray(protein_ca_idx, dtype=np.int64)
    lig_idx = np.asarray(ligand_heavy_idx, dtype=np.int64)
    if ca_idx.size < 3 or lig_idx.size == 0:
        return float("nan")
    mobile = np.asarray(coords_ang, dtype=np.float64)
    ref = np.asarray(reference_ang, dtype=np.float64)
    mobile_ca = mobile[ca_idx]
    ref_ca = ref[ca_idx]
    c_mob = mobile_ca.mean(axis=0)
    c_ref = ref_ca.mean(axis=0)
    h = (mobile_ca - c_mob).T @ (ref_ca - c_ref)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    aligned = (mobile - c_mob) @ rot + c_ref
    diff = aligned[lig_idx] - ref_ligand_heavy
    return float(np.sqrt((diff * diff).sum(axis=-1).mean())) * _ANGSTROM_TO_NM


def _ligand_pocket_dist_nm(coords_ang, *, ligand_heavy_idx, pocket_ca_idx) -> float:
    """Independent numpy reference: distance (nm) from the ligand centre to the centre of the pocket Cα atoms."""
    lig_idx = np.asarray(ligand_heavy_idx, dtype=np.int64)
    pocket_idx = np.asarray(pocket_ca_idx, dtype=np.int64)
    if lig_idx.size == 0 or pocket_idx.size == 0:
        return float("nan")
    mobile = np.asarray(coords_ang, dtype=np.float64)
    return float(np.linalg.norm(mobile[lig_idx].mean(axis=0) - mobile[pocket_idx].mean(axis=0))) * _ANGSTROM_TO_NM


def _posthoc_nm_vector(coords: np.ndarray, ref: np.ndarray, indexer) -> np.ndarray:
    return np.array(
        [
            _ligand_rmsd_mdd_style_nm(
                coords,
                ref,
                protein_ca_idx=indexer.protein_ca_idx,
                ligand_heavy_idx=indexer.ligand_heavy_idx,
                ref_ligand_heavy=ref[indexer.ligand_heavy_idx],
            ),
            _ligand_pocket_dist_nm(
                coords,
                ligand_heavy_idx=indexer.ligand_heavy_idx,
                pocket_ca_idx=indexer.pocket_ca_idx,
            ),
        ],
        dtype=np.float64,
    )


def _make_sidechain_pocket_structure():
    """Three ALA-like residues (CA+CB) plus one ligand atom.

    Cβ atoms sit far from the ligand so pocket-heavy COM ≠ pocket-Cα COM.
    """
    from types import SimpleNamespace

    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 20.0, 0.0],
            [3.8, 0.0, 0.0],
            [3.8, 20.0, 0.0],
            [7.6, 0.0, 0.0],
            [7.6, 20.0, 0.0],
            [3.8, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    atoms = [
        {"name": "CA"},
        {"name": "CB"},
        {"name": "CA"},
        {"name": "CB"},
        {"name": "CA"},
        {"name": "CB"},
        {"name": "C1"},
    ]
    prot_chain = {
        "mol_type": PROTEIN_MOL_TYPE,
        "atom_idx": 0,
        "atom_num": 6,
        "res_idx": 0,
        "res_num": 3,
    }
    lig_chain = {
        "mol_type": NONPOLYMER_MOL_TYPE,
        "atom_idx": 6,
        "atom_num": 1,
        "res_idx": 3,
        "res_num": 1,
    }
    residues = [
        {"atom_idx": 0, "atom_num": 2},
        {"atom_idx": 2, "atom_num": 2},
        {"atom_idx": 4, "atom_num": 2},
        {"atom_idx": 6, "atom_num": 1},
    ]
    structure = SimpleNamespace(chains=[prot_chain, lig_chain], atoms=atoms, residues=residues)
    return coords, structure


def test_ligand_pocket_dist_uses_pocket_ca_com_not_heavy_com() -> None:
    """Blog s2 is |COM(ligand) − COM(pocket Cα)|, not pocket-heavy COM."""
    coords, structure = _make_sidechain_pocket_structure()
    indexer = build_pose_cv_indexer(coords, structure=structure)
    assert indexer.pocket_ca_idx.size == 3
    assert indexer.pocket_heavy_idx.size == 6

    x = torch.as_tensor(coords, dtype=torch.float64)
    live = float(_ligand_pocket_distance_from_coords(x, indexer))

    lig_com = coords[indexer.ligand_heavy_idx].mean(axis=0)
    ca_com = coords[indexer.pocket_ca_idx].mean(axis=0)
    heavy_com = coords[indexer.pocket_heavy_idx].mean(axis=0)
    want_ca = float(np.linalg.norm(lig_com - ca_com))
    want_heavy = float(np.linalg.norm(lig_com - heavy_com))
    assert want_ca == pytest.approx(1.0, abs=1e-6)
    assert want_heavy == pytest.approx(9.0, abs=1e-6)
    assert live == pytest.approx(want_ca, abs=1e-6)
    assert live != pytest.approx(want_heavy, abs=0.5)


def test_live_cv_fn_matches_posthoc_on_synthetic_pose() -> None:
    ref = np.array(
        [
            [0.0, 0.0, 0.0],
            [3.8, 0.0, 0.0],
            [7.6, 0.0, 0.0],
            [11.4, 0.0, 0.0],
            [12.0, 1.0, 0.5],
            [13.0, 0.5, -0.5],
        ],
        dtype=np.float64,
    )
    perturbed = ref.copy()
    perturbed[4:] += np.array([0.5, 0.2, -0.1])
    structure = _make_test_structure(ref)
    indexer = build_pose_cv_indexer(ref, structure=structure)

    live = _live_nm_vector(perturbed, indexer)
    post = _posthoc_nm_vector(perturbed, ref, indexer)
    np.testing.assert_allclose(live, post, rtol=0, atol=1e-5)


def test_pose_cv_invariant_under_rigid_motion() -> None:
    ref = np.array(
        [
            [0.0, 0.0, 0.0],
            [3.8, 0.0, 0.0],
            [7.6, 0.0, 0.0],
            [11.4, 0.0, 0.0],
            [12.0, 1.0, 0.5],
        ],
        dtype=np.float64,
    )
    structure = _make_test_structure(ref)
    indexer = build_pose_cv_indexer(ref, structure=structure)

    rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    trans = np.array([5.0, -2.0, 3.0], dtype=np.float64)
    moved = (ref @ rot.T) + trans

    x_ref = torch.as_tensor(ref, dtype=torch.float64)
    x_mov = torch.as_tensor(moved, dtype=torch.float64)
    rmsd_ref = float(_ligand_pose_rmsd_from_coords(x_ref, indexer))
    rmsd_mov = float(_ligand_pose_rmsd_from_coords(x_mov, indexer))
    dist_ref = float(_ligand_pocket_distance_from_coords(x_ref, indexer))
    dist_mov = float(_ligand_pocket_distance_from_coords(x_mov, indexer))
    assert rmsd_ref == pytest.approx(rmsd_mov, abs=1e-5)
    assert dist_ref == pytest.approx(dist_mov, abs=1e-5)


def test_all_atom_indexer_exposes_heavy_ligand_indices() -> None:
    # No atom at the origin: that is the unresolved-atom placeholder.
    ref = np.array(
        [
            [2.0, 0.0, 0.0],
            [5.8, 0.0, 0.0],
            [9.6, 0.0, 0.0],
            [13.4, 0.0, 0.0],
            [14.0, 1.0, 0.5],
        ],
        dtype=np.float64,
    )
    aa_topo = _make_all_atom_topology(ref)
    all_indexer = PoseCVIndexer.from_all_atom_topology(aa_topo, ref)
    assert len(all_indexer.ligand_heavy_idx) == 1
    assert len(all_indexer.protein_ca_idx) == 4
    assert all_indexer.n_atoms == ref.shape[0]


def test_direct_pose_cvs_are_finite_at_reference() -> None:
    ref = np.array(
        [
            [0.0, 0.0, 0.0],
            [3.8, 0.0, 0.0],
            [7.6, 0.0, 0.0],
            [11.4, 0.0, 0.0],
            [12.0, 1.0, 0.5],
        ],
        dtype=np.float64,
    )
    structure = _make_test_structure(ref)
    indexer = build_pose_cv_indexer(ref, structure=structure)
    x = torch.as_tensor(ref, dtype=torch.float64)
    rmsd_a = float(make_ligand_pose_rmsd_cv("ligand_rmsd", indexer)(x)) * _ANGSTROM_TO_NM
    dist_a = float(make_ligand_pocket_distance_cv("ligand_pocket_dist", indexer)(x)) * _ANGSTROM_TO_NM
    assert rmsd_a == pytest.approx(0.0, abs=1e-6)
    assert dist_a >= 0.0


def _two_pose_frames() -> tuple[torch.Tensor, object]:
    ref = np.array(
        [
            [0.0, 0.0, 0.0],
            [3.8, 0.0, 0.0],
            [7.6, 0.0, 0.0],
            [11.4, 0.0, 0.0],
            [12.0, 1.0, 0.5],
            [13.0, 0.5, -0.5],
        ],
        dtype=np.float64,
    )
    a = ref.copy()
    b = ref.copy()
    b[4:] += np.array([2.0, 0.4, -0.3])
    structure = _make_test_structure(ref)
    indexer = build_pose_cv_indexer(ref, structure=structure)
    batch = torch.stack(
        [
            torch.as_tensor(a, dtype=torch.float64),
            torch.as_tensor(b, dtype=torch.float64),
        ],
        dim=0,
    )
    return batch, indexer


def test_ligand_pose_cvs_return_batch_vector() -> None:
    """(B, N, 3) must return (B,) matching per-structure scalars."""
    batch, indexer = _two_pose_frames()
    pocket_fn = make_ligand_pocket_distance_cv("ligand_pocket_dist", indexer)
    contact_fn = make_protein_ligand_contacts_cv("ligand_contacts", indexer)
    rmsd_fn = make_ligand_pose_rmsd_cv("ligand_rmsd", indexer)
    for fn in (pocket_fn, contact_fn, rmsd_fn):
        out = fn(batch)
        assert out.shape == (2,)
        torch.testing.assert_close(out[0], fn(batch[0]))
        torch.testing.assert_close(out[1], fn(batch[1]))


def test_ligand_and_rmsd_to_state_stack_on_replica_batch() -> None:
    """MEK1 dump_cvs mix: ligand CVs + rmsd_to_bound must stack on (R, N, 3).

    Ligand factories used to squeeze to replica 0 (shape [1]) while
    rmsd_to_state returned (R,), so build_multi_cv's stack died with
    ``got [1] at entry 0 and [R] at entry 3``.
    """
    batch, indexer = _two_pose_frames()
    pocket_fn = make_ligand_pocket_distance_cv("ligand_pocket_dist", indexer)
    contact_fn = make_protein_ligand_contacts_cv("ligand_contacts", indexer)
    lig_rmsd_fn = make_ligand_pose_rmsd_cv("ligand_rmsd", indexer)
    state_fn = build_cv("rmsd_to_bound", reference_states={"bound": (batch[0], None)})

    def _vector(coords: torch.Tensor) -> torch.Tensor:
        parts = [pocket_fn(coords), contact_fn(coords), lig_rmsd_fn(coords), state_fn(coords)]
        tensors = [p if p.ndim > 0 else p.reshape(()) for p in parts]
        if all(int(p.ndim) == 0 for p in tensors):
            return torch.stack(tensors)
        return torch.stack([p.reshape(-1) for p in tensors], dim=-1)

    out = _cv_batch(_vector, batch)
    assert out.shape == (2, 4)
    serial = torch.stack([_vector(batch[i]) for i in range(2)], dim=0)
    torch.testing.assert_close(out, serial)

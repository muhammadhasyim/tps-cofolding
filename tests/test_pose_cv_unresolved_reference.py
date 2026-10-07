"""Reference atoms the builder could not place never enter a pose CV.

A crystal reference mapped onto the live layout leaves unresolved residues at
the origin. The 7XLP reference of mek1 has 36 of 348 Cα there; superposing on
all Cα then puts the pocket 6.5 A off and ``ligand_rmsd`` reads 5.6 A for a
ligand that sits 0.5 A from the crystal pose.
"""

from __future__ import annotations

import numpy as np
import torch

from tps_cofolding.backends.boltz.cv_pose import (
    PoseCVIndexer,
    _ligand_pose_rmsd_from_coords,
    build_pose_cv_indexer,
)
from tests.test_pose_cv_parity import _make_all_atom_topology, _make_test_structure

N_CA = 4


def _reference() -> np.ndarray:
    rng = np.random.default_rng(3)
    ca = rng.normal(size=(N_CA, 3)) * 6.0 + np.array([20.0, 0.0, 0.0])
    ligand = rng.normal(size=(3, 3)) * 1.5 + np.array([21.0, 1.0, 0.0])
    ref = np.concatenate([ca, ligand])
    ref[1] = 0.0  # a residue the crystal does not resolve
    return ref


def _rigidly_moved(ref: np.ndarray) -> np.ndarray:
    """The reference in another frame, the unresolved Cα predicted somewhere real."""
    theta = 0.7
    rot = np.array(
        [[np.cos(theta), -np.sin(theta), 0.0], [np.sin(theta), np.cos(theta), 0.0], [0.0, 0.0, 1.0]],
    )
    moved = ref @ rot.T + np.array([3.0, -2.0, 5.0])
    moved[1] = np.array([40.0, 40.0, 40.0]) @ rot.T + np.array([3.0, -2.0, 5.0])
    return moved


def test_structure_indexer_aligns_on_resolved_ca_only() -> None:
    ref = _reference()
    indexer = build_pose_cv_indexer(ref, structure=_make_test_structure(ref, n_protein_ca=N_CA))
    assert indexer.protein_ca_idx.tolist() == [0, 2, 3]
    value = _ligand_pose_rmsd_from_coords(torch.as_tensor(_rigidly_moved(ref)), indexer)
    assert float(value) < 1e-6


def test_all_atom_indexer_aligns_on_resolved_ca_only() -> None:
    ref = _reference()
    indexer = PoseCVIndexer.from_all_atom_topology(_make_all_atom_topology(ref), ref)
    assert indexer.protein_ca_idx.tolist() == [0, 2, 3]
    value = _ligand_pose_rmsd_from_coords(torch.as_tensor(_rigidly_moved(ref)), indexer)
    assert float(value) < 1e-6

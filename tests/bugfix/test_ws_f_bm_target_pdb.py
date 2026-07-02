"""Workstream F: validate_native_x1_structure clash early-return fix."""

from __future__ import annotations

import inspect

import numpy as np
import pytest
import torch

from tps_cofolding.io.all_atom_topology import AllAtomTopology
from tps_cofolding.training.bm_target_pdb import validate_native_x1_structure


def _minimal_topo(n_heavy: int = 2, n_h: int = 2) -> AllAtomTopology:
    keys = [("A", 1, "CA"), ("A", 1, "CB")]
    keys += [("A", 1, f"H{i}") for i in range(n_h)]
    heavy_mask = np.array([True, True] + [False] * n_h, dtype=bool)
    parent = np.array([-1, -1, 0, 0], dtype=np.int64)
    heavy_to_all = np.arange(n_heavy, dtype=np.int64)
    z = np.array([6, 6] + [1] * n_h, dtype=np.int64)
    return AllAtomTopology(
        atom_keys=tuple(keys),
        atomic_numbers=z,
        heavy_atom_mask=heavy_mask,
        parent_heavy_index=parent,
        heavy_to_all_index=heavy_to_all,
    )


def test_clash_validator_raises_hh_violation_when_min_nonbonded_lower() -> None:
    """H-H pair below min_hh but above min_nonbonded must still fail."""
    topo = _minimal_topo()
    coords = torch.tensor(
        [
            [
                [0.0, 0.0, 0.0],
                [10.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.5, 0.0, 0.0],
            ]
        ],
        dtype=torch.float32,
    )
    mask = torch.ones(1, 4)
    with pytest.raises(ValueError, match="non-bonded atom pair"):
        validate_native_x1_structure(
            coords,
            mask,
            all_atom_topology=topo,
            min_nonbonded_dist_angstrom=0.4,
            min_hh_dist_angstrom=0.8,
        )


def test_clash_validator_passes_when_no_sub_threshold_pairs() -> None:
    topo = _minimal_topo()
    coords = torch.tensor(
        [
            [
                [0.0, 0.0, 0.0],
                [10.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [5.0, 0.0, 0.0],
            ]
        ],
        dtype=torch.float32,
    )
    mask = torch.ones(1, 4)
    validate_native_x1_structure(
        coords,
        mask,
        all_atom_topology=topo,
        min_nonbonded_dist_angstrom=0.4,
        min_hh_dist_angstrom=0.8,
    )


def test_clash_validator_docstring_defaults_match_signature() -> None:
    sig = inspect.signature(validate_native_x1_structure)
    assert sig.parameters["min_nonbonded_dist_angstrom"].default == 0.9
    assert sig.parameters["min_hh_dist_angstrom"].default == 0.8
    doc = validate_native_x1_structure.__doc__ or ""
    assert "0.9" in doc
    assert "0.8" in doc

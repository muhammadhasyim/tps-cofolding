"""Round 4 WS15: all_atom_topology validation and element inference."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from tps_cofolding.io.all_atom_topology import (
    _infer_atomic_number_from_name,
    validate_heavy_inventory,
)


def test_validate_heavy_inventory_checks_structure_slot_count() -> None:
    """Bug: batch/topo/map agreement skipped structure walk mismatch."""
    structure = MagicMock()
    topo = MagicMock()
    topo.n_batch_slots = 5
    topo.heavy_to_all_index = np.arange(5, dtype=np.int64)
    batch = {"atom_pad_mask": torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0]])}
    structure_keys = [("A", i, "CA") for i in range(1, 8)]

    with patch(
        "tps_cofolding.io.all_atom_topology.boltz_atom_keys_from_structure",
        return_value=structure_keys,
    ):
        with pytest.raises(ValueError, match="structure slots=7"):
            validate_heavy_inventory(structure, batch, topo)


@pytest.mark.parametrize(
    ("atom_name", "expected_z"),
    [
        ("CL", 17),
        ("CL1", 17),
        ("NA", 11),
        ("CA", 6),
        ("CD", 6),
        ("ND", 7),
    ],
)
def test_infer_atomic_number_from_name_handles_halogens_and_ions(
    atom_name: str,
    expected_z: int,
) -> None:
    """Bug: organic 1-letter fallback misclassified CL/NA as C/N."""
    assert _infer_atomic_number_from_name(atom_name) == expected_z

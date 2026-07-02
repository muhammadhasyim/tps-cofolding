"""Round 4 WS9: boltz_prep_validation stamp checks."""

from __future__ import annotations

import json

import pytest

from tps_cofolding.backends.boltz.boltz_prep_validation import (
    ALL_ATOM_MODE_STAMP,
    validate_h_inventory_stamp,
)


def test_validate_h_inventory_stamp_ph_mismatch_raises(tmp_path) -> None:
    """Bug: mismatched stamp pH was ignored when the hash still matched."""
    stamp = {
        "boltz_all_atom": True,
        "pH": 7.0,
        "h_inventory_sha256": "abc123",
    }
    (tmp_path / ALL_ATOM_MODE_STAMP).write_text(json.dumps(stamp))
    with pytest.raises(RuntimeError, match="pH"):
        validate_h_inventory_stamp(
            tmp_path,
            expected_pH=8.0,
            expected_hash="abc123",
        )

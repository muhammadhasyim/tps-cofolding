"""Round 4 WS14: MSA backend preset resolution."""

from __future__ import annotations

import pytest

from tps_cofolding.data.prep.msa_backends import _colabfold_cache_class


def test_colabfold_cache_class_unknown_preset_raises() -> None:
    """Bug: unknown preset silently fell back to PlinderMsaCache."""
    with pytest.raises(ValueError, match="Unknown colabfold MSA preset"):
        _colabfold_cache_class("not_a_real_preset")

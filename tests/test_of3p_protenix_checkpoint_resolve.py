"""OF3p/Protenix must not treat study.checkpoint (resume dict) as weights."""

from __future__ import annotations

from pathlib import Path

import pytest

from tps_cofolding.evaluation.tps.studies._kernel_build import (
    resolve_backend_weight_checkpoint,
)


def test_resume_checkpoint_dict_is_ignored_for_weights() -> None:
    study = {
        "checkpoint": {
            "enabled": True,
            "interval_rounds": 5000,
            "keep_last": 6,
            "resume": "auto",
            "exact": True,
        }
    }
    assert resolve_backend_weight_checkpoint(study, ("of3p_checkpoint",)) is None
    assert resolve_backend_weight_checkpoint(study, ("protenix_checkpoint",)) is None


def test_explicit_weight_path_wins(tmp_path: Path) -> None:
    weights = tmp_path / "weights.pt"
    weights.write_bytes(b"x")
    study = {
        "checkpoint": {"enabled": True, "resume": "auto"},
        "of3p_checkpoint": str(weights),
    }
    assert resolve_backend_weight_checkpoint(study, ("of3p_checkpoint", "checkpoint")) == weights


def test_string_checkpoint_still_accepted(tmp_path: Path) -> None:
    weights = tmp_path / "weights.pt"
    weights.write_bytes(b"x")
    study = {"checkpoint": str(weights)}
    assert resolve_backend_weight_checkpoint(study, ("checkpoint",)) == weights


def test_non_path_types_rejected() -> None:
    with pytest.raises(TypeError, match="weight checkpoint"):
        resolve_backend_weight_checkpoint({"of3p_checkpoint": {"bad": 1}}, ("of3p_checkpoint",))

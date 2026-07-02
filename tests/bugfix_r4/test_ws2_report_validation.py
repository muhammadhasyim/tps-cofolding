"""Round 4 WS2: report.py validation for stored CV / landscape metrics."""

from __future__ import annotations

import numpy as np
import pytest

from tps_cofolding.evaluation.suite import basins as basins_mod
from tps_cofolding.evaluation.suite import report
from tps_cofolding.evaluation.suite.config import BenchmarkCase, ReferenceSpec


def _minimal_case(*, basins: dict | None = None) -> BenchmarkCase:
    return BenchmarkCase(
        id="validate",
        tier="multistate",
        references={"A": ReferenceSpec(native_x1_npz="dummy/a.npz")},
        basins=basins or {"low": {"cv_x": (0.0, 0.5)}},
        target_state="A",
        budget={"b": 1},
        thresholds={"tau_rmsd_nm": 0.25},
    )


def test_compute_case_metrics_rejects_mismatched_sample_cvs_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ref = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    terminal = np.stack([ref, ref * 1.01, ref * 0.99])
    case = _minimal_case()

    monkeypatch.setattr(
        basins_mod,
        "load_case_references",
        lambda *_args, **_kwargs: {"A": ref},
    )
    monkeypatch.setattr(
        basins_mod,
        "compute_case_cv_values",
        lambda *_args, **_kwargs: {"rmsd_to_A": np.array([0.05, 0.15, 0.08])},
    )

    with pytest.raises(ValueError, match="sample_cvs rows"):
        report.compute_case_metrics(
            case,
            terminal,
            sample_cvs=np.array([[0.1], [0.2]]),
            cv_names=["cv_x"],
        )


def test_basin_membership_rejects_inconsistent_cv_lengths() -> None:
    cv_values = {
        "cv_x": np.array([0.1, 0.2]),
        "rmsd_to_A": np.array([0.05, 0.15, 0.08]),
    }
    with pytest.raises(ValueError, match="same length"):
        basins_mod.basin_membership(cv_values, {"A": {"rmsd_to_A": (0.0, 0.5)}})

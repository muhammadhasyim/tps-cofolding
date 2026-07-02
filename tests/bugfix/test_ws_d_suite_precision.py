"""Workstream D bugfix tests for suite/report.py and suite/precision.py."""

from __future__ import annotations

import numpy as np
import pytest

from tps_cofolding.evaluation.suite import precision as precision_mod
from tps_cofolding.evaluation.suite.config import BenchmarkCase, ReferenceSpec
from tps_cofolding.evaluation.suite import report


def test_pb_valid_precision_uses_rmsd_tau_not_basin_mask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Report passes RMSD<=tau recall mask to pb_valid_precision, not basin box."""
    ref_a = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
        dtype=np.float64,
    )
    references = {"A": ref_a}
    terminal = np.stack([ref_a, ref_a * 1.01, ref_a * 0.99], axis=0)

    case = BenchmarkCase(
        id="pbvalid_basin_vs_tau",
        tier="multistate",
        references={"A": ReferenceSpec(native_x1_npz="dummy/a.npz")},
        basins={"A": {"rmsd_to_A": (0.0, 0.1)}},
        target_state="A",
        budget={"b": 1},
        thresholds={"tau_rmsd_nm": 0.25, "lddt_pli_min": 0.8},
    )
    monkeypatch.setattr(
        report._basins,
        "load_case_references",
        lambda _case, repo_root=None: references,
    )

    cv_values = {"rmsd_to_A": np.array([0.05, 0.15, 0.08], dtype=np.float64)}
    basin_masks = {"A": np.array([True, False, True], dtype=bool)}
    rmsd_tau_mask = cv_values["rmsd_to_A"] <= 0.25

    monkeypatch.setattr(
        report._basins,
        "compute_case_cv_values",
        lambda *_args, **_kwargs: cv_values,
    )
    monkeypatch.setattr(
        report._basins,
        "basin_membership",
        lambda *_args, **_kwargs: basin_masks,
    )

    captured: dict[str, np.ndarray] = {}
    original_pb_valid = precision_mod.pb_valid_precision

    def _capture(in_basin, pb_valid, lddt, thr=0.8):
        captured["mask"] = np.asarray(in_basin, dtype=bool)
        return original_pb_valid(in_basin, pb_valid, lddt, thr=thr)

    monkeypatch.setattr(report._precision, "pb_valid_precision", _capture)

    pb_valid = np.array([True, True, True])
    lddt_pli = np.full(3, 0.9)
    metrics = report.compute_case_metrics(
        case,
        terminal,
        pb_valid=pb_valid,
        lddt_pli=lddt_pli,
    )

    assert rmsd_tau_mask.sum() != basin_masks["A"].sum()
    np.testing.assert_array_equal(captured["mask"], rmsd_tau_mask)
    expected = precision_mod.pb_valid_precision(
        rmsd_tau_mask,
        pb_valid,
        lddt_pli,
        thr=0.8,
    )
    assert metrics["precision"]["pb_valid_precision"] == pytest.approx(expected)

"""Tests for coverage curve plotting utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tps_cofolding.evaluation.suite.config import BenchmarkCase, ReferenceSpec
from tps_cofolding.evaluation.suite.plots import build_coverage_curves_from_run


def _write_x1_cache(path: Path, coords: np.ndarray) -> None:
    np.savez(
        path,
        x1=coords.astype(np.float32),
        atom_mask=np.ones(len(coords), dtype=np.float32),
        cache_version="test",
        x1_source="test",
        pdb_id="test",
        target_name="test",
        h_provenance="test",
    )


def test_build_coverage_curves_from_run(tmp_path: Path) -> None:
    ref = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    cache = tmp_path / "bound_native_x1.npz"
    _write_x1_cache(cache, ref)
    case = BenchmarkCase(
        id="plot_test_case",
        tier="multistate",
        references={"bound": ReferenceSpec(native_x1_npz=str(cache))},
        cv=(),
        cv_reference_state=None,
        ca_indices=None,
        topo_npz=None,
        basins={},
        thresholds={"tau_rmsd_nm": 0.5},
        target_state="bound",
        stratification={},
        budget={"b": 2, "n_boot": 50},
        md_reference_fes=None,
        manifest_path=str(tmp_path / "case.yaml"),
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    n = 5
    coords = np.tile(ref[None], (n, 1, 1))
    np.savez(
        run_dir / "tps_terminal_ensemble.npz",
        coords=coords.astype(np.float32),
        weights=np.ones(n, dtype=np.float32),
        sampling_mode=np.array("iid"),
    )
    curve = build_coverage_curves_from_run(case, run_dir, repo_root=tmp_path)
    assert curve["n_terminal_samples"] == n
    assert len(curve["success_at_b_vs_b"]) == len(curve["b_grid"])
    assert curve["success_at_b_point"] == pytest.approx(1.0)

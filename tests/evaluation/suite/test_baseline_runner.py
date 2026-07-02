"""Tests for baseline_runner (B0/B1/B2 ensemble writing and scoring)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import yaml

from tps_cofolding.evaluation.suite.baseline_runner import (
    BaselineMode,
    run_iid_baseline,
    score_baseline_run,
    write_terminal_ensemble_npz,
)
from tps_cofolding.evaluation.suite.config import BenchmarkCase, ReferenceSpec


def _reference_coords() -> np.ndarray:
    return np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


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


def _synthetic_case(tmp_path: Path) -> BenchmarkCase:
    ref = _reference_coords()
    cache_path = tmp_path / "bound_native_x1.npz"
    _write_x1_cache(cache_path, ref)
    return BenchmarkCase(
        id="baseline_test_case",
        tier="multistate",
        references={"bound": ReferenceSpec(native_x1_npz=str(cache_path))},
        cv=(),
        cv_reference_state=None,
        ca_indices=None,
        topo_npz=None,
        basins={},
        thresholds={"tau_rmsd_nm": 0.5},
        target_state="bound",
        stratification={},
        budget={"b": 3, "n_boot": 100},
        md_reference_fes=None,
        manifest_path=str(tmp_path / "case.yaml"),
    )


class TestWriteTerminalEnsembleNpz:
    def test_writes_sampling_mode(self, tmp_path: Path) -> None:
        coords = _reference_coords()[None]
        path = write_terminal_ensemble_npz(
            tmp_path / "tps_terminal_ensemble.npz",
            coords=coords,
            weights=np.ones(1),
            sampling_mode="iid",
        )
        data = np.load(path)
        assert str(np.asarray(data["sampling_mode"]).item()) == "iid"
        assert data["coords"].shape == (1, 4, 3)


class TestRunIidBaseline:
    def test_generates_ensemble(self, tmp_path: Path) -> None:
        ref = _reference_coords()
        core = MagicMock()
        core.num_sampling_steps = 1
        core.sample_initial_noise.return_value = MagicMock()
        core.single_forward_step.return_value = (
            MagicMock(detach=MagicMock(return_value=MagicMock(contiguous=MagicMock(return_value=MagicMock())))),
            None,
            None,
            None,
            {},
        )

        fake_coords = ref[None].astype(np.float32)
        with patch(
            "tps_cofolding.evaluation.suite.baseline_runner.generate_structures",
            return_value=fake_coords,
        ):
            path = run_iid_baseline(
                core,
                "cpu",
                n_samples=1,
                output_dir=tmp_path,
                sampling_mode=BaselineMode.SINGLE_SHOT,
            )
        assert path.is_file()
        summary = json.loads((tmp_path / "baseline_summary.json").read_text())
        assert summary["baseline_mode"] == "single_shot"


class TestScoreBaselineRun:
    def test_scores_written_ensemble(self, tmp_path: Path) -> None:
        case = _synthetic_case(tmp_path)
        ref = _reference_coords()
        n = 6
        coords = np.tile(ref[None], (n, 1, 1))
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        write_terminal_ensemble_npz(
            run_dir / "tps_terminal_ensemble.npz",
            coords=coords,
            weights=np.ones(n),
            sampling_mode="iid",
        )
        metrics, metrics_path = score_baseline_run(case, run_dir, repo_root=tmp_path)
        assert metrics_path.is_file()
        assert metrics["baseline_mode"] == "iid"
        assert metrics["recall"]["success_at_b"] == 1.0

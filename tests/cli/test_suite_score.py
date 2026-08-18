"""End-to-end tests for ``tps-cofolding suite score``."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import yaml
from typer.testing import CliRunner

from tps_cofolding.cli.main import app
from tps_cofolding.evaluation.suite.recall import success_at_b


def _write_x1_cache(path: Path, coords: np.ndarray) -> None:
    x1 = coords.astype(np.float32)
    atom_mask = np.ones(len(coords), dtype=np.float32)
    np.savez(
        path,
        x1=x1,
        atom_mask=atom_mask,
        cache_version="test",
        x1_source="test",
        pdb_id="test",
        target_name="test",
        h_provenance="test",
    )


def _reference_coords() -> np.ndarray:
    return np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )


def _build_synthetic_run(tmp_path: Path) -> tuple[Path, Path, Path, int]:
    ref = _reference_coords()
    cache_path = tmp_path / "ref_a.npz"
    _write_x1_cache(cache_path, ref)

    manifest_path = tmp_path / "case.yaml"
    manifest = {
        "id": "cli_synthetic_multistate",
        "tier": "multistate",
        "references": {
            "A": {"native_x1_npz": str(cache_path)},
        },
        "target_state": "A",
        "thresholds": {"tau_rmsd_nm": 0.5},
        "budget": {"b": 3, "n_boot": 200},
        "cv": [],
    }
    manifest_path.write_text(yaml.safe_dump(manifest), encoding="utf-8")

    rng = np.random.default_rng(11)
    n = 8
    noise = 0.02
    coords = ref[None] + noise * rng.standard_normal((n, ref.shape[0], 3))
    weights = np.ones(n, dtype=np.float64)

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    np.savez(run_dir / "tps_terminal_ensemble.npz", coords=coords, weights=weights)

    output_dir = tmp_path / "metrics_out"
    output_dir.mkdir()
    return manifest_path, run_dir, output_dir, n


class TestSuiteScoreCli:
    def test_score_writes_metrics_json(self, tmp_path: Path) -> None:
        manifest_path, run_dir, output_dir, n = _build_synthetic_run(tmp_path)

        result = CliRunner().invoke(
            app,
            [
                "suite",
                "score",
                "--manifest",
                str(manifest_path),
                "--run-dir",
                str(run_dir),
                "--output",
                str(output_dir),
            ],
        )
        if result.exit_code != 0:
            raise AssertionError(
                f"CLI failed (exit={result.exit_code}): "
                f"output={result.output!r} exception={result.exception!r}"
            )

        metrics_path = output_dir / "metrics.json"
        assert metrics_path.is_file(), f"expected {metrics_path}; output={result.output!r}"

        with metrics_path.open(encoding="utf-8") as fh:
            metrics = json.load(fh)

        assert metrics["case_id"] == "cli_synthetic_multistate"
        recall = metrics["recall"]
        assert recall is not None
        assert recall["n"] == n
        assert recall["k"] == n
        assert recall["success_at_b"] == success_at_b(n, n, 3)
        assert recall["success_at_b"] == 1.0

    def test_missing_ensemble_exits_nonzero(self, tmp_path: Path) -> None:
        manifest_path, run_dir, output_dir, _ = _build_synthetic_run(tmp_path)
        (run_dir / "tps_terminal_ensemble.npz").unlink()

        result = CliRunner().invoke(
            app,
            [
                "suite",
                "score",
                "--manifest",
                str(manifest_path),
                "--run-dir",
                str(run_dir),
                "--output",
                str(output_dir),
            ],
        )
        assert result.exit_code != 0

    def test_bad_scores_npz_exits_cleanly(self, tmp_path: Path) -> None:
        """A bad --scores-npz path must surface as a clean error, not a raw traceback.

        Regression test for the UX bug where optional-array loading happened
        outside the try/except that converts suite/np errors into
        ``typer.BadParameter`` -- see suite_commands.py's ``score`` command.
        """
        manifest_path, run_dir, output_dir, _ = _build_synthetic_run(tmp_path)
        missing_scores_npz = tmp_path / "does_not_exist_scores.npz"

        result = CliRunner().invoke(
            app,
            [
                "suite",
                "score",
                "--manifest",
                str(manifest_path),
                "--run-dir",
                str(run_dir),
                "--output",
                str(output_dir),
                "--scores-npz",
                str(missing_scores_npz),
            ],
        )
        assert result.exit_code != 0
        assert "Traceback" not in result.output
        assert "--scores-npz" in result.output
        # Click wraps long error lines inside a bordered box, breaking the
        # path (and even individual filenames) across lines with padding
        # whitespace/box-drawing chars -- strip those before substring
        # matching so wrapping doesn't make this test flaky.
        cleaned_output = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
        cleaned_output = re.sub(r"[\s│╭╮╰╯─]+", "", cleaned_output)
        assert missing_scores_npz.name in cleaned_output

    def test_score_with_full_npz_metadata(self, tmp_path: Path) -> None:
        manifest_path, run_dir, output_dir, n = _build_synthetic_run(tmp_path)
        rng = np.random.default_rng(42)
        sample_cvs = rng.standard_normal((n, 2))
        np.savez(
            run_dir / "tps_terminal_ensemble.npz",
            coords=np.load(run_dir / "tps_terminal_ensemble.npz")["coords"],
            weights=np.linspace(1.0, 2.0, n),
            sample_cvs=sample_cvs,
            cv_names=np.array(["cv_x", "cv_y"]),
            reweight_method=np.array("metad_tiwary_parrinello"),
            bias_method=np.array("metad"),
            bias_engine=np.array("plumed"),
        )

        result = CliRunner().invoke(
            app,
            [
                "suite",
                "score",
                "--manifest",
                str(manifest_path),
                "--run-dir",
                str(run_dir),
                "--output",
                str(output_dir),
            ],
        )
        assert result.exit_code == 0, result.output

        metrics = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
        assert metrics["reweighting"]["method"] == "metad_tiwary_parrinello"
        assert metrics["reweighting"]["bias_method"] == "metad"
        assert metrics["reweighting"]["bias_engine"] == "plumed"

    def test_sample_cvs_without_cv_names_raises(self, tmp_path: Path) -> None:
        manifest_path, run_dir, output_dir, n = _build_synthetic_run(tmp_path)
        data = np.load(run_dir / "tps_terminal_ensemble.npz")
        np.savez(
            run_dir / "tps_terminal_ensemble.npz",
            coords=data["coords"],
            weights=data["weights"],
            sample_cvs=np.zeros((n, 1)),
        )

        result = CliRunner().invoke(
            app,
            [
                "suite",
                "score",
                "--manifest",
                str(manifest_path),
                "--run-dir",
                str(run_dir),
                "--output",
                str(output_dir),
            ],
        )
        assert result.exit_code != 0
        assert "cv_names" in result.output

    def test_missing_manifest_exits_nonzero(self, tmp_path: Path) -> None:
        _, run_dir, output_dir, _ = _build_synthetic_run(tmp_path)
        missing_manifest = tmp_path / "missing_case.yaml"

        result = CliRunner().invoke(
            app,
            [
                "suite",
                "score",
                "--manifest",
                str(missing_manifest),
                "--run-dir",
                str(run_dir),
                "--output",
                str(output_dir),
            ],
        )
        assert result.exit_code != 0

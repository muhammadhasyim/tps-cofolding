"""``tps-cofolding analyze`` on the mock runs: the files it writes agree with ``load_cell`` and ``surface``."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from tps_cofolding.analysis import bin_edges, load_cell, mass_range, surface
from tps_cofolding.cli.main import app


@pytest.mark.parametrize("name", ["iid", "opes_explore", "composite_metad"])
def test_analyze_writes_the_landscape_and_a_summary(runs, name: str, tmp_path: Path) -> None:
    run_dir, campaign = runs[name]
    out = tmp_path / "analysis"
    result = CliRunner().invoke(app, ["analyze", str(run_dir), str(campaign), "--output", str(out), "--bins", "24"])
    assert result.exit_code == 0, result.output

    cell = load_cell(run_dir, campaign, finite_plane=True)
    xy, w = cell.on_plane(), cell.weights
    low, high = mass_range([xy], [w])
    want = surface(xy, w, bin_edges(low[0], high[0], 24), bin_edges(low[1], high[1], 24))

    with np.load(out / "landscape.npz") as z:
        np.testing.assert_array_equal(z["landscape"], want.landscape)
        np.testing.assert_array_equal(z["x_edges"], want.x_edges)
        np.testing.assert_array_equal(z["y_edges"], want.y_edges)
        np.testing.assert_array_equal(z["cv"], xy)
        np.testing.assert_array_equal(z["log_weights"], cell.log_weights)
        assert list(z["plane"]) == list(cell.plane)
        assert z["landscape"].shape == (24, 24)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["kind"] == cell.kind and summary["estimator"] == cell.estimator
    assert summary["n_samples"] == cell.n
    assert summary["effective_sample_size"] == pytest.approx(cell.ess)
    assert summary["plane"] == list(cell.plane) == ["d01", "d02"]
    assert summary["bins"] == [24, 24]


def test_analyze_default_output_is_inside_the_run_folder_and_paths_follow_the_root(runs, tmp_path: Path) -> None:
    import shutil

    run_dir, campaign = runs["iid"]
    root = tmp_path / "release"
    shutil.copytree(run_dir, root / "runs" / "iid")
    shutil.copy(campaign, root / "iid.yaml")
    result = CliRunner().invoke(app, ["analyze", "runs/iid", "iid.yaml", "--root", str(root)])
    assert result.exit_code == 0, result.output
    assert (root / "runs" / "iid" / "analysis" / "landscape.npz").is_file()
    assert json.loads((root / "runs" / "iid" / "analysis" / "summary.json").read_text())["kind"] == "independent"


def test_analyze_says_when_epoch_mbar_cannot_replay_the_bias_and_snis_still_works(runs, tmp_path: Path) -> None:
    """The mock OPES MetaD run is the one whose replayed bias misses the recorded one (see ``test_port``)."""
    run_dir, campaign = runs["opes_metad"]
    out = tmp_path / "analysis"
    result = CliRunner().invoke(app, ["analyze", str(run_dir), str(campaign), "--output", str(out)])
    assert result.exit_code == 2
    assert "--estimator snis" in result.output and "Traceback" not in result.output
    assert not (out / "landscape.npz").exists()
    result = CliRunner().invoke(app, ["analyze", str(run_dir), str(campaign), "-o", str(out), "--estimator", "snis"])
    assert result.exit_code == 0, result.output
    assert json.loads((out / "summary.json").read_text())["estimator"] == "snis"


def test_analyze_of_a_folder_without_a_run_is_a_clean_error(tmp_path: Path, runs) -> None:
    _, campaign = runs["iid"]
    (tmp_path / "empty").mkdir()
    result = CliRunner().invoke(app, ["analyze", str(tmp_path / "empty"), str(campaign)])
    assert result.exit_code == 2
    assert "no CV dump" in result.output
    assert "Traceback" not in result.output

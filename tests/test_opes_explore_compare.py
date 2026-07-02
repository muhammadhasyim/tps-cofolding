"""Unit tests for OPES vs OPES-Explore comparison study (mock TPS, no GPU)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tps_cofolding.evaluation.tps.opes_fes_estimate import OpesKernelFesResult
from tps_cofolding.evaluation.tps.studies.opes_explore_compare import (
    OpesMethodRunResult,
    load_study_config,
    run_opes_explore_comparison,
    write_comparison_report,
)


BASIN_DEFS = {
    "folded": {"native_contacts": [0.7, 1.0], "rmsd": [0.0, 0.15]},
    "unfolded": {"native_contacts": [0.0, 0.3], "rmsd": [0.3, 999.0]},
}


def _fake_fes() -> OpesKernelFesResult:
    x = np.linspace(0.0, 1.0, 5)
    y = np.linspace(0.0, 1.0, 5)
    fes = np.zeros((5, 5), dtype=np.float64)
    return OpesKernelFesResult(
        target_name="mock",
        cv_x="native_contacts",
        cv_y="rmsd",
        x_centres=x,
        y_centres=y,
        fes_2d_kbt=fes,
        fes_x_kbt=fes.min(axis=0),
        fes_y_kbt=fes.min(axis=1),
        kbt=1.0,
        n_kernels=4,
    )


def _mock_run_method(**kwargs: object) -> OpesMethodRunResult:
    method = str(kwargs["method"])
    output_dir = Path(kwargs["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    if method == "opes_metad":
        basins_discovered = 1
        first_passage = {"folded": 3, "unfolded": None}
        n_kernels = 5
    else:
        basins_discovered = 2
        first_passage = {"folded": 2, "unfolded": 7}
        n_kernels = 8
    return OpesMethodRunResult(
        method=method,
        n_accepted=10,
        n_kernels=n_kernels,
        basins_discovered=basins_discovered,
        first_passage_kmc=first_passage,
        opes_fes=_fake_fes(),
        output_dir=output_dir,
    )


def test_load_study_config_reads_block() -> None:
    cfg = {"study": {"seed": 7, "n_mc_steps": 50}, "basins": BASIN_DEFS}
    study = load_study_config(cfg)
    assert study["seed"] == 7
    assert study["n_mc_steps"] == 50


def test_run_opes_explore_comparison_mock(tmp_path: Path) -> None:
    campaign_cfg = {
        "bias": {
            "engine": "torch",
            "method": "opes_metad",
            "cvs": ["native_contacts", "rmsd"],
        },
        "study": {"seed": 11, "n_mc_steps": 20, "cv_x": "native_contacts", "cv_y": "rmsd"},
        "basins": BASIN_DEFS,
    }
    result = run_opes_explore_comparison(
        "torchmd",
        "chignolin",
        campaign_cfg,
        output_dir=tmp_path,
        run_method_fn=_mock_run_method,
    )
    assert set(result.methods) == {"opes_metad", "opes_explore"}
    assert result.seed == 11
    assert result.n_mc_steps == 20
    assert result.methods["opes_metad"].basins_discovered == 1
    assert result.methods["opes_explore"].basins_discovered == 2
    assert result.report_path.is_file()

    payload = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert payload["benchmark"] == "torchmd"
    assert payload["target"] == "chignolin"
    assert payload["methods"]["opes_explore"]["first_passage_kmc"]["unfolded"] == 7


def test_write_comparison_report_roundtrip(tmp_path: Path) -> None:
    from tps_cofolding.evaluation.tps.studies.opes_explore_compare import OpesExploreComparisonResult

    arm = _mock_run_method(
        benchmark="torchmd",
        target="chignolin",
        method="opes_metad",
        output_dir=tmp_path / "opes_metad",
        seed=1,
        n_mc_steps=5,
        cv_names=("native_contacts", "rmsd"),
        basin_defs=BASIN_DEFS,
    )
    result = OpesExploreComparisonResult(
        benchmark="torchmd",
        target="chignolin",
        seed=1,
        n_mc_steps=5,
        methods={"opes_metad": arm},
        report_path=tmp_path / "opes_explore_comparison.json",
    )
    path = write_comparison_report(result, output_dir=tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["methods"]["opes_metad"]["n_kernels"] == 5


def test_run_requires_yaml_without_mock(tmp_path: Path) -> None:
    campaign_cfg = {
        "bias": {"cvs": ["native_contacts", "rmsd"]},
        "basins": BASIN_DEFS,
    }
    with pytest.raises(ValueError, match="yaml_path"):
        run_opes_explore_comparison(
            "torchmd",
            "chignolin",
            campaign_cfg,
            output_dir=tmp_path,
        )

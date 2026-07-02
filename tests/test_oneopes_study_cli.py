"""Smoke tests for OneOPES study driver CLI wiring."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from tps_cofolding.evaluation.tps.studies.oneopes import load_campaign_yaml, run_oneopes_study
from tps_cofolding.paths import repo_root

from tests.test_replica_exchange import MockBias
from tests.test_tps_loop import LoopFakeKernel, _terminal_x_cv


def test_run_oneopes_study_smoke(tmp_path: Path) -> None:
    campaign = load_campaign_yaml(
        repo_root() / "data/campaigns/studies/oneopes_trypsin.yaml",
    )
    kernel = LoopFakeKernel()
    explore = MockBias(scale=0.0)

    def _fake_build_bias(cfg, **kwargs):
        method = cfg.get("method") if isinstance(cfg, dict) else cfg.method
        if method == "opes_explore":
            return explore
        return MockBias(scale=0.0)

    with patch(
        "tps_cofolding.evaluation.tps.studies.oneopes.build_bias_from_config",
        side_effect=_fake_build_bias,
    ):
        summary = run_oneopes_study(
            campaign,
            kernel=kernel,
            cv_fn=_terminal_x_cv,
            energy_fn=_terminal_x_cv,
            n_rounds=2,
            output_dir=tmp_path,
            device="cpu",
        )

    assert summary["n_replicas"] == 8
    assert summary["n_rounds"] == 2
    assert (tmp_path / "oneopes_summary.json").is_file()
    assert len(explore.updates or []) == 2 * 8

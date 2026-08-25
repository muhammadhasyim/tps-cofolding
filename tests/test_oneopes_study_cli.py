"""Smoke tests for OneOPES study driver CLI wiring.

Uses the checked-in ``oneopes_chignolin.yaml`` (8 rungs, plain ``oneopes``
mode, no score/noise/joint tempering) as the real-campaign fixture: it needs
no cache/model files (``kernel``/``cv_fn`` are always overridden below), and
its uniform-``kbt`` rungs are compatible with ``LoopFakeKernel`` (which does
not emit the ``step_score_linear``/``step_score_quadratic`` stats a
score/joint-tempering ladder's exchange step would need).
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from tps_cofolding.evaluation.tps.studies.oneopes import load_campaign_yaml, run_oneopes_study
from tps_cofolding.physics.bias.walls import CompositeBias, OneSidedWallBias

from tests.conftest import require_repo_path
from tests.test_replica_exchange import MockBias
from tests.test_tps_loop import LoopFakeKernel, _terminal_x_cv


def test_run_oneopes_study_smoke(tmp_path: Path) -> None:
    campaign = load_campaign_yaml(
        require_repo_path("data/campaigns/studies/oneopes_chignolin.yaml"),
    )
    campaign.setdefault("study", {})["checkpoint"] = {"enabled": False}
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
    ), patch(
        "tps_cofolding.physics.bias.plumed_composite.build_oneopes_plumed_bias",
        side_effect=lambda *a, **k: explore,
    ):
        summary = run_oneopes_study(
            campaign,
            kernel=kernel,
            cv_fn=_terminal_x_cv,
            n_rounds=2,
            output_dir=tmp_path,
            device="cpu",
        )

    assert summary["n_replicas"] == 8
    assert summary["n_rounds"] == 2
    assert (tmp_path / "oneopes_summary.json").is_file()
    assert len(explore.updates or []) == 2 * 8


def test_run_oneopes_study_threads_move_schedule_and_exchange_prob(tmp_path: Path) -> None:
    """study.move_schedule / study.exchange_prob must reach advance_oneopes_round."""
    campaign = load_campaign_yaml(
        require_repo_path("data/campaigns/studies/oneopes_chignolin.yaml"),
    )
    campaign.setdefault("study", {})["checkpoint"] = {"enabled": False}
    campaign["study"]["move_schedule"] = "mixture"
    campaign["study"]["exchange_prob"] = 0.3
    kernel = LoopFakeKernel()
    explore = MockBias(scale=0.0)

    def _fake_build_bias(cfg, **kwargs):
        method = cfg.get("method") if isinstance(cfg, dict) else cfg.method
        if method == "opes_explore":
            return explore
        return MockBias(scale=0.0)

    from tps_cofolding.evaluation.tps.replica_exchange import (
        advance_oneopes_round as _real_advance_oneopes_round,
    )

    captured_kwargs: list[dict] = []

    def _spy_advance_oneopes_round(*args, **kwargs):
        captured_kwargs.append(dict(kwargs))
        return _real_advance_oneopes_round(*args, **kwargs)

    with patch(
        "tps_cofolding.evaluation.tps.studies.oneopes.build_bias_from_config",
        side_effect=_fake_build_bias,
    ), patch(
        "tps_cofolding.physics.bias.plumed_composite.build_oneopes_plumed_bias",
        side_effect=lambda *a, **k: explore,
    ), patch(
        "tps_cofolding.evaluation.tps.replica_exchange.advance_oneopes_round",
        side_effect=_spy_advance_oneopes_round,
    ):
        run_oneopes_study(
            campaign,
            kernel=kernel,
            cv_fn=_terminal_x_cv,
            n_rounds=2,
            output_dir=tmp_path,
            device="cpu",
        )

    assert captured_kwargs, "advance_oneopes_round was never called"
    for kwargs in captured_kwargs:
        assert kwargs["move_schedule"] == "mixture"
        assert kwargs["exchange_prob"] == pytest.approx(0.3)


def test_run_oneopes_study_threads_deposit_timing(tmp_path: Path) -> None:
    """study.deposit_timing must reach advance_oneopes_round via runner_kwargs."""
    campaign = load_campaign_yaml(
        require_repo_path("data/campaigns/studies/oneopes_chignolin.yaml"),
    )
    campaign.setdefault("study", {})["checkpoint"] = {"enabled": False}
    campaign["study"]["deposit_timing"] = "end_of_round"
    kernel = LoopFakeKernel()
    explore = MockBias(scale=0.0)

    def _fake_build_bias(cfg, **kwargs):
        method = cfg.get("method") if isinstance(cfg, dict) else cfg.method
        if method == "opes_explore":
            return explore
        return MockBias(scale=0.0)

    from tps_cofolding.evaluation.tps.replica_exchange import (
        advance_oneopes_round as _real_advance_oneopes_round,
    )

    captured_kwargs: list[dict] = []

    def _spy_advance_oneopes_round(*args, **kwargs):
        captured_kwargs.append(dict(kwargs))
        return _real_advance_oneopes_round(*args, **kwargs)

    with patch(
        "tps_cofolding.evaluation.tps.studies.oneopes.build_bias_from_config",
        side_effect=_fake_build_bias,
    ), patch(
        "tps_cofolding.physics.bias.plumed_composite.build_oneopes_plumed_bias",
        side_effect=lambda *a, **k: explore,
    ), patch(
        "tps_cofolding.evaluation.tps.replica_exchange.advance_oneopes_round",
        side_effect=_spy_advance_oneopes_round,
    ):
        run_oneopes_study(
            campaign,
            kernel=kernel,
            cv_fn=_terminal_x_cv,
            n_rounds=2,
            output_dir=tmp_path,
            device="cpu",
        )

    assert captured_kwargs, "advance_oneopes_round was never called"
    for kwargs in captured_kwargs:
        assert kwargs["deposit_timing"] == "end_of_round"


def test_run_oneopes_study_initial_state_carries_deposit_timing(tmp_path: Path) -> None:
    """deposit_timing must propagate to init_oneopes_state -> initial_state field.

    Patched at ``replica_exchange.init_oneopes_state`` (not
    ``studies.oneopes.init_oneopes_state``): without checkpointing or a
    shared explore bias, ``run_oneopes_study`` leaves ``initial_state``
    unset and ``run_oneopes`` builds it internally via its own
    module-level name, which the ``studies.oneopes``-qualified patch target
    would not intercept.
    """
    campaign = load_campaign_yaml(
        require_repo_path("data/campaigns/studies/oneopes_chignolin.yaml"),
    )
    campaign.setdefault("study", {})["checkpoint"] = {"enabled": False}
    campaign["study"]["deposit_timing"] = "end_of_round"
    kernel = LoopFakeKernel()
    explore = MockBias(scale=0.0)

    def _fake_build_bias(cfg, **kwargs):
        method = cfg.get("method") if isinstance(cfg, dict) else cfg.method
        if method == "opes_explore":
            return explore
        return MockBias(scale=0.0)

    from tps_cofolding.evaluation.tps.replica_exchange import (
        init_oneopes_state as _real_init,
    )

    captured_states: list = []

    def _spy_init(*args, **kwargs):
        state = _real_init(*args, **kwargs)
        captured_states.append(state)
        return state

    with patch(
        "tps_cofolding.evaluation.tps.studies.oneopes.build_bias_from_config",
        side_effect=_fake_build_bias,
    ), patch(
        "tps_cofolding.physics.bias.plumed_composite.build_oneopes_plumed_bias",
        side_effect=lambda *a, **k: explore,
    ), patch(
        "tps_cofolding.evaluation.tps.replica_exchange.init_oneopes_state",
        side_effect=_spy_init,
    ):
        run_oneopes_study(
            campaign,
            kernel=kernel,
            cv_fn=_terminal_x_cv,
            n_rounds=2,
            output_dir=tmp_path,
            device="cpu",
        )

    assert captured_states, "init_oneopes_state was never called"
    for state in captured_states:
        assert state.deposit_timing == "end_of_round"


def test_run_oneopes_study_rejects_bogus_deposit_timing(tmp_path: Path) -> None:
    campaign = load_campaign_yaml(
        require_repo_path("data/campaigns/studies/oneopes_chignolin.yaml"),
    )
    campaign.setdefault("study", {})["checkpoint"] = {"enabled": False}
    campaign["study"]["deposit_timing"] = "bogus"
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
    ), patch(
        "tps_cofolding.physics.bias.plumed_composite.build_oneopes_plumed_bias",
        side_effect=lambda *a, **k: explore,
    ), pytest.raises(ValueError, match="deposit_timing"):
        run_oneopes_study(
            campaign,
            kernel=kernel,
            cv_fn=_terminal_x_cv,
            n_rounds=2,
            output_dir=tmp_path,
            device="cpu",
        )


def test_run_oneopes_study_rejects_end_of_round_with_multi_walker(tmp_path: Path) -> None:
    campaign = load_campaign_yaml(
        require_repo_path("data/campaigns/studies/oneopes_chignolin.yaml"),
    )
    campaign.setdefault("study", {})["checkpoint"] = {"enabled": False}
    campaign["study"]["deposit_timing"] = "end_of_round"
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
    ), patch(
        "tps_cofolding.physics.bias.plumed_composite.build_oneopes_plumed_bias",
        side_effect=lambda *a, **k: explore,
    ), pytest.raises(ValueError, match="n_walkers_per_replica"):
        run_oneopes_study(
            campaign,
            kernel=kernel,
            cv_fn=_terminal_x_cv,
            n_rounds=2,
            output_dir=tmp_path,
            n_walkers=2,
            device="cpu",
        )


def test_run_oneopes_study_rejects_bogus_move_schedule(tmp_path: Path) -> None:
    campaign = load_campaign_yaml(
        require_repo_path("data/campaigns/studies/oneopes_chignolin.yaml"),
    )
    campaign.setdefault("study", {})["checkpoint"] = {"enabled": False}
    campaign["study"]["move_schedule"] = "bogus"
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
    ), patch(
        "tps_cofolding.physics.bias.plumed_composite.build_oneopes_plumed_bias",
        side_effect=lambda *a, **k: explore,
    ), pytest.raises(ValueError, match="move_schedule"):
        run_oneopes_study(
            campaign,
            kernel=kernel,
            cv_fn=_terminal_x_cv,
            n_rounds=2,
            output_dir=tmp_path,
            device="cpu",
        )


def test_run_oneopes_study_rejects_mixture_with_single_rung(tmp_path: Path) -> None:
    """mixture schedule requires >= 2 rungs and exchange_interval > 0."""
    campaign = load_campaign_yaml(
        require_repo_path("data/campaigns/studies/oneopes_chignolin.yaml"),
    )
    campaign.setdefault("study", {})["checkpoint"] = {"enabled": False}
    campaign["study"]["move_schedule"] = "mixture"
    campaign["replicas"] = {
        "exchange_interval": 0,
        "configs": [{"kbt": 2.4943398, "score_scale": 1.0}],
    }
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
    ), patch(
        "tps_cofolding.physics.bias.plumed_composite.build_oneopes_plumed_bias",
        side_effect=lambda *a, **k: explore,
    ), pytest.raises(ValueError, match="exchange_interval"):
        run_oneopes_study(
            campaign,
            kernel=kernel,
            cv_fn=_terminal_x_cv,
            n_rounds=2,
            output_dir=tmp_path,
            device="cpu",
        )


def test_run_oneopes_study_rejects_end_of_round_with_full_cv_explore(tmp_path: Path) -> None:
    """end_of_round must reject explore biases that use the full CV (composite/wall)."""
    campaign = load_campaign_yaml(
        require_repo_path("data/campaigns/studies/oneopes_chignolin.yaml"),
    )
    campaign.setdefault("study", {})["checkpoint"] = {"enabled": False}
    campaign["study"]["deposit_timing"] = "end_of_round"
    kernel = LoopFakeKernel()
    plain = MockBias(scale=0.0)
    wall = OneSidedWallBias(cv_index=0, at=5.0, kappa=100.0, kind="upper", kbt=2.4943398)
    composite = CompositeBias(main=plain, walls=[wall], cv_names=("cv0",), main_ndim=1)

    def _fake_build_bias(cfg, **kwargs):
        return composite

    with patch(
        "tps_cofolding.evaluation.tps.studies.oneopes.build_bias_from_config",
        side_effect=_fake_build_bias,
    ), patch(
        "tps_cofolding.physics.bias.plumed_composite.build_oneopes_plumed_bias",
        side_effect=lambda *a, **k: composite,
    ), pytest.raises(ValueError, match="full CV"):
        run_oneopes_study(
            campaign,
            kernel=kernel,
            cv_fn=_terminal_x_cv,
            n_rounds=2,
            output_dir=tmp_path,
            device="cpu",
        )

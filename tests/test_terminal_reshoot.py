"""Large-Δγ pairs omit path Δlog W (terminal-reshoot Metropolis)."""

from __future__ import annotations

import math
import random
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig
from tps_cofolding.evaluation.tps.replica_exchange import (
    ReplicaState,
    attempt_replica_swap,
    pair_uses_terminal_reshoot,
    _score_tempering_swap_log_path,
)
from tps_cofolding.evaluation.tps.studies.oneopes import run_oneopes_study
from tests.test_replica_exchange import MockBias
from tests.test_tps_loop import LoopFakeKernel, _terminal_x_cv


def _path(linear: float, quadratic: float, fill: float) -> TPSPath:
    return TPSPath(
        trajectory=torch.full((2, 1, 1, 3), fill),
        sigmas=torch.tensor([1.0, 0.0]),
        step_score_linear=torch.tensor([linear], dtype=torch.float64),
        step_score_quadratic=torch.tensor([quadratic], dtype=torch.float64),
    )


def test_pair_uses_terminal_reshoot_on_large_dgamma() -> None:
    left = ReplicaState(config=ReplicaConfig(kbt=2.5, score_scale=1.0), path=_path(0.5, 2.0, 0.0))
    right = ReplicaState(config=ReplicaConfig(kbt=2.5, score_scale=0.70), path=_path(-0.2, 1.5, 1.0))
    assert pair_uses_terminal_reshoot(left, right, dgamma_min=0.05) is True
    assert pair_uses_terminal_reshoot(left, right, dgamma_min=0.40) is False
    assert pair_uses_terminal_reshoot(left, right, dgamma_min=None) is False


def test_terminal_reshoot_omits_path_weight() -> None:
    left = ReplicaState(config=ReplicaConfig(kbt=2.5, score_scale=1.0), path=_path(0.5, 2.0, 0.0))
    right = ReplicaState(config=ReplicaConfig(kbt=2.5, score_scale=0.70), path=_path(-0.2, 1.5, 1.0))

    def cv_fn(x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(1)

    path_term = _score_tempering_swap_log_path(left, right)
    assert abs(path_term) > 1e-6
    _, log_accept = attempt_replica_swap(
        left,
        right,
        explore_bias=MockBias(scale=0.0),
        cv_fn=cv_fn,
        rng=random.Random(0),
        terminal_reshoot_dgamma=0.05,
    )
    assert math.isclose(log_accept, 0.0, abs_tol=1e-12)


def test_small_dgamma_keeps_path_swap_weight() -> None:
    left = ReplicaState(config=ReplicaConfig(kbt=2.5, score_scale=1.0), path=_path(0.5, 2.0, 0.0))
    right = ReplicaState(config=ReplicaConfig(kbt=2.5, score_scale=0.99), path=_path(-0.2, 1.5, 1.0))

    def cv_fn(x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(1)

    expected = _score_tempering_swap_log_path(left, right)
    _, log_accept = attempt_replica_swap(
        left,
        right,
        explore_bias=MockBias(scale=0.0),
        cv_fn=cv_fn,
        rng=random.Random(0),
        terminal_reshoot_dgamma=0.05,
    )
    assert math.isclose(log_accept, expected, rel_tol=1e-9)


def _terminal_reshoot_campaign() -> dict:
    return {
        "name": "test_terminal_reshoot_gate",
        "system": {
            "benchmark": "alanine",
            "boltz_yaml": "data/boltz_yamls/alanine/alanine_dipeptide.yaml",
        },
        "bias": {
            "engine": "torch",
            "method": "opes_explore",
            "kbt": 2.4943398,
            "pace": 5000,
            "cvs": ["psi"],
            "params": {
                "barrier": 50.0,
                "sigma": 0.2,
                "oneopes_mode": "oneopes",
            },
        },
        "replicas": {
            "exchange_interval": 500,
            "configs": [
                {"kbt": 2.4943398},
                {"kbt": 2.4943398},
            ],
        },
        "study": {
            "checkpoint": {"enabled": False},
            "terminal_reshoot_dgamma": 0.05,
        },
    }


def _fake_run_oneopes(**kwargs):
    _fake_run_oneopes.captured.append(kwargs)
    return SimpleNamespace(
        replica0_samples=(),
        all_replica_samples=(),
        stats=(),
        replica0_terminals=(),
        progress=None,
    )


_fake_run_oneopes.captured = []


def _fake_build_bias(cfg, **kwargs):
    method = cfg.get("method") if isinstance(cfg, dict) else cfg.method
    if method == "opes_explore":
        return MockBias(scale=0.0)
    return MockBias(scale=0.0)


def test_explicit_mmcif_without_topology_fails_before_sampling(tmp_path: Path) -> None:
    """mmCIF is opt-in; naming it without a CV topology must still abort."""
    campaign = _terminal_reshoot_campaign()
    campaign["study"]["allow_biased_terminal_reshoot"] = True
    campaign["study"]["structure_dump"] = {
        "interval_rounds": 250,
        "formats": ["npz", "mmcif"],
    }
    kernel = LoopFakeKernel()
    with patch(
        "tps_cofolding.evaluation.tps.studies.oneopes.build_bias_from_config",
        side_effect=_fake_build_bias,
    ), patch(
        "tps_cofolding.physics.bias.plumed_composite.build_oneopes_plumed_bias",
        side_effect=lambda *a, **k: MockBias(scale=0.0),
    ), pytest.raises(ValueError, match="includes mmcif"):
        run_oneopes_study(
            campaign,
            kernel=kernel,
            cv_fn=_terminal_x_cv,
            n_rounds=2,
            output_dir=tmp_path,
            device="cpu",
        )


def test_run_oneopes_study_rejects_terminal_reshoot_without_opt_in(tmp_path: Path) -> None:
    campaign = _terminal_reshoot_campaign()
    kernel = LoopFakeKernel()

    with patch(
        "tps_cofolding.evaluation.tps.studies.oneopes.build_bias_from_config",
        side_effect=_fake_build_bias,
    ), patch(
        "tps_cofolding.physics.bias.plumed_composite.build_oneopes_plumed_bias",
        side_effect=lambda *a, **k: MockBias(scale=0.0),
    ), pytest.raises(ValueError, match="allow_biased_terminal_reshoot"):
        run_oneopes_study(
            campaign,
            kernel=kernel,
            cv_fn=_terminal_x_cv,
            n_rounds=2,
            output_dir=tmp_path,
            device="cpu",
        )


def test_run_oneopes_study_accepts_terminal_reshoot_with_opt_in(tmp_path: Path) -> None:
    campaign = _terminal_reshoot_campaign()
    campaign["study"]["allow_biased_terminal_reshoot"] = True
    kernel = LoopFakeKernel()
    _fake_run_oneopes.captured = []

    with patch(
        "tps_cofolding.evaluation.tps.studies.oneopes.build_bias_from_config",
        side_effect=_fake_build_bias,
    ), patch(
        "tps_cofolding.physics.bias.plumed_composite.build_oneopes_plumed_bias",
        side_effect=lambda *a, **k: MockBias(scale=0.0),
    ), patch(
        "tps_cofolding.evaluation.tps.studies.oneopes.run_oneopes",
        side_effect=_fake_run_oneopes,
    ):
        run_oneopes_study(
            campaign,
            kernel=kernel,
            cv_fn=_terminal_x_cv,
            n_rounds=2,
            output_dir=tmp_path,
            device="cpu",
        )

    assert _fake_run_oneopes.captured, "run_oneopes was never called"
    assert _fake_run_oneopes.captured[0]["terminal_reshoot_dgamma"] == pytest.approx(0.05)


def test_allow_biased_terminal_reshoot_alone_does_not_raise(tmp_path: Path) -> None:
    campaign = _terminal_reshoot_campaign()
    del campaign["study"]["terminal_reshoot_dgamma"]
    campaign["study"]["allow_biased_terminal_reshoot"] = True
    kernel = LoopFakeKernel()
    _fake_run_oneopes.captured = []

    with patch(
        "tps_cofolding.evaluation.tps.studies.oneopes.build_bias_from_config",
        side_effect=_fake_build_bias,
    ), patch(
        "tps_cofolding.physics.bias.plumed_composite.build_oneopes_plumed_bias",
        side_effect=lambda *a, **k: MockBias(scale=0.0),
    ), patch(
        "tps_cofolding.evaluation.tps.studies.oneopes.run_oneopes",
        side_effect=_fake_run_oneopes,
    ):
        summary = run_oneopes_study(
            campaign,
            kernel=kernel,
            cv_fn=_terminal_x_cv,
            n_rounds=2,
            output_dir=tmp_path,
            device="cpu",
        )

    assert summary["n_rounds"] == 2
    assert "terminal_reshoot_dgamma" not in _fake_run_oneopes.captured[0]

"""Unit tests for OneOPES replica exchange (mock biases)."""

from __future__ import annotations

import random
from dataclasses import dataclass

import pytest
import torch

from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.replica_config import (
    ReplicaConfig,
    ReplicaExchangeConfig,
    replica_configs_from_campaign,
)
from tps_cofolding.evaluation.tps.replica_exchange import (
    KbtRescaledBias,
    OneOPESResult,
    ReplicaState,
    attempt_replica_swap,
    combined_bias_energy,
    run_oneopes,
)
from tps_cofolding.evaluation.tps.loop import tps_step
from tps_cofolding.physics.bias import CVValue

from tests.test_tps_loop import LoopFakeKernel, _always_reactive, _terminal_x_cv


@dataclass
class MockBias:
    """Scalar bias V = scale * cv for unit tests."""

    scale: float = 1.0
    updates: list[float] | None = None

    def __post_init__(self) -> None:
        if self.updates is None:
            self.updates = []

    def evaluate(self, cv: CVValue) -> float:
        if isinstance(cv, torch.Tensor):
            return self.scale * float(cv.reshape(-1)[0].item())
        return self.scale * float(cv)

    def compute_acceptance_factor(self, cv_old: CVValue, cv_new: CVValue) -> torch.Tensor:
        delta = self.evaluate(cv_new) - self.evaluate(cv_old)
        return torch.exp(torch.tensor(-delta, dtype=torch.float64))

    def update(self, cv_committed: CVValue, mc_step: int) -> None:
        assert self.updates is not None
        val = float(cv_committed.reshape(-1)[0].item()) if isinstance(cv_committed, torch.Tensor) else float(cv_committed)
        self.updates.append(val)

    @property
    def n_kernels(self) -> int:
        return len(self.updates or [])


def _make_path(terminal_x: float) -> TPSPath:
    kernel = LoopFakeKernel(terminal_shift=terminal_x - 1.0)
    return kernel.generate_path(batch_size=1)


def test_replica_config_from_dict() -> None:
    cfg = ReplicaConfig.from_dict({"kbt": 2.5, "multithermal_temp_max": 350})
    assert cfg.kbt == pytest.approx(2.5)
    assert cfg.multithermal_temp_max == pytest.approx(350)


def test_replica_configs_from_campaign_yaml_block() -> None:
    cfg = replica_configs_from_campaign(
        {
            "replicas": {
                "exchange_interval": 50,
                "configs": [
                    {"kbt": 2.4943398},
                    {"kbt": 2.4943398, "multithermal_temp_max": 310},
                ],
            },
        },
    )
    assert isinstance(cfg, ReplicaExchangeConfig)
    assert cfg.exchange_interval == 50
    assert len(cfg.replicas) == 2
    assert cfg.replicas[1].multithermal_temp_max == pytest.approx(310)


def test_combined_bias_energy_sums_explore_and_multithermal() -> None:
    path = _make_path(2.0)
    explore = MockBias(scale=1.0)
    multi = MockBias(scale=0.5)
    energy = combined_bias_energy(
        explore_bias=explore,
        multithermal_bias=multi,
        path=path,
        cv_fn=_terminal_x_cv,
        energy_fn=_terminal_x_cv,
        evaluate_fn=lambda b, cv: b.evaluate(cv),
    )
    assert energy == pytest.approx(2.0 + 1.0)


def test_attempt_replica_swap_exchanges_paths_on_accept() -> None:
    left = ReplicaState(config=ReplicaConfig(kbt=1.0), path=_make_path(1.0), cv_committed=1.0)
    right = ReplicaState(config=ReplicaConfig(kbt=2.0), path=_make_path(3.0), cv_committed=3.0)
    left_id = id(left.path.trajectory)
    right_id = id(right.path.trajectory)

    accepted, log_accept = attempt_replica_swap(
        left,
        right,
        explore_bias=MockBias(scale=0.0),
        cv_fn=_terminal_x_cv,
        energy_fn=_terminal_x_cv,
        evaluate_fn=lambda b, cv: b.evaluate(cv),
        rng=random.Random(0),
    )
    assert isinstance(accepted, bool)
    assert isinstance(log_accept, float)
    if accepted:
        assert id(left.path.trajectory) == right_id
        assert id(right.path.trajectory) == left_id
    else:
        assert id(left.path.trajectory) == left_id
        assert id(right.path.trajectory) == right_id


def test_campaign_yaml_oneopes_trypsin_replicas() -> None:
    from tps_cofolding.evaluation.tps.studies.oneopes import load_campaign_yaml
    from tps_cofolding.paths import repo_root

    campaign = load_campaign_yaml(
        repo_root() / "data/campaigns/studies/oneopes_trypsin.yaml",
    )
    cfg = replica_configs_from_campaign(campaign)
    assert len(cfg.replicas) == 8
    assert cfg.replicas[4].multithermal_temp_max == pytest.approx(310)
    assert cfg.replicas[7].multithermal_temp_max == pytest.approx(370)
    assert cfg.replicas[0].multithermal_temp_max is None


def test_kbt_rescaled_bias_rescales_acceptance() -> None:
    explore = MockBias(scale=1.0)
    explore.kbt = 2.0  # type: ignore[attr-defined]
    wrapped = KbtRescaledBias(explore, replica_kbt=1.0)
    factor_inner = explore.compute_acceptance_factor(0.0, 1.0)
    factor_wrapped = wrapped.compute_acceptance_factor(0.0, 1.0)
    expected = factor_inner ** (2.0 / 1.0)
    assert float(factor_wrapped.item()) == pytest.approx(float(expected.item()))


def test_tps_step_applies_multithermal_aux_bias() -> None:
    kernel = LoopFakeKernel()
    path = kernel.generate_path(batch_size=1)
    explore = MockBias(scale=0.0)
    multi = MockBias(scale=0.5)
    multi.kbt = 1.0  # type: ignore[attr-defined]

    _, accepted, _, _ = tps_step(
        kernel,
        path,
        explore,
        _terminal_x_cv,
        reactivity_fn=_always_reactive,
        aux_bias=multi,
        energy_fn=_terminal_x_cv,
        rng=random.Random(0),
    )
    assert isinstance(accepted, bool)
    assert len(multi.updates or []) == 1


def test_run_oneopes_collects_replica0_terminals() -> None:
    kernel = LoopFakeKernel()
    configs = (
        ReplicaConfig(kbt=1.0),
        ReplicaConfig(kbt=1.5),
    )
    explore = MockBias(scale=0.1)
    result = run_oneopes(
        kernel,
        _terminal_x_cv,
        configs,
        n_rounds=4,
        exchange_interval=2,
        explore_bias=explore,
        reactivity_fn=_always_reactive,
        seed=0,
        collect_replica0_interval=1,
    )
    assert isinstance(result, OneOPESResult)
    assert len(result.replica0_terminals) == 4
    assert len(result.replicas) == 2
    assert any(s.get("move") == "exchange" for s in result.stats)
    assert len(explore.updates or []) == 4 * 2

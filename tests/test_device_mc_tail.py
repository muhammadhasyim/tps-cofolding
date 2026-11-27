"""Parity tests for the device-resident OneOPES tail (MH, swap, RN, occupancy)."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np
import pytest
import torch

from tps_cofolding.enhanced.opes.occupancy_freeze import fes_box_bin_occupancy
from tps_cofolding.tps.metropolis import _metropolis_mask
from tps_cofolding.campaign.replicas import ReplicaConfig
from tps_cofolding.tps.state import ReplicaState
from tps_cofolding.enhanced.replica_exchange.acceptance import _path_stat_sum_vectors
from tps_cofolding.enhanced.replica_exchange.sweep import attempt_replica_swaps_batched, replica_swap_log_accepts
from tests.test_replica_exchange import _score_path_for_swap
from tests.test_tps_loop import _terminal_x_cv


def _serial_metropolis(factors: torch.Tensor, uniforms: torch.Tensor) -> tuple[list[bool], list[float]]:
    accepted: list[bool] = []
    log_ratios: list[float] = []
    for f, u in zip(factors.tolist(), uniforms.tolist(), strict=True):
        lr = math.log(f) if f > 0.0 else float("-inf")
        log_ratios.append(lr)
        accepted.append(True if lr >= 0.0 else math.log(u) < lr)
    return accepted, log_ratios


def test_metropolis_mask_matches_frozen_uniform() -> None:
    factors = torch.tensor([2.0, 0.25, 0.0, 1.0, 0.05], dtype=torch.float64)
    uniforms = torch.tensor([0.9, 0.1, 0.5, 0.3, 0.99], dtype=torch.float64)
    accepted, log_ratios = _metropolis_mask(factors, random.Random(0), uniforms=uniforms)
    expect_acc, expect_lr = _serial_metropolis(factors, uniforms)
    assert accepted.tolist() == expect_acc
    assert log_ratios.tolist() == pytest.approx(expect_lr)
    assert accepted.device == factors.device
    assert log_ratios.device == factors.device


def test_path_stat_sum_vectors_stay_on_path_device() -> None:
    path = _score_path_for_swap(0.4, 1.5)
    replicas = [
        ReplicaState(
            config=ReplicaConfig(kbt=2.5, score_scale=1.0),
            path=path,
        ),
        ReplicaState(
            config=ReplicaConfig(kbt=2.5, score_scale=0.9),
            path=path,
        ),
    ]
    eps, linear, quadratic, dof = _path_stat_sum_vectors(replicas)
    device = path.trajectory.device
    assert eps.device == device
    assert linear.device == device
    assert quadratic.device == device
    assert dof.device == device
    assert linear.tolist() == pytest.approx([3.0, 3.0])
    assert quadratic.tolist() == pytest.approx([2.0, 2.0])


def test_swap_log_accepts_stay_on_path_device_and_match_serial_u() -> None:
    gammas = [1.0, 0.97, 0.94, 0.91]
    linears = [0.5, 1.0, 1.5, 2.0]
    terminals = [0.1, 0.4, 0.7, 1.0]
    replicas = [
        ReplicaState(
            config=ReplicaConfig(kbt=2.5, score_scale=gamma),
            path=_score_path_for_swap(x, linear),
            cv_committed=torch.tensor([x]),
        )
        for gamma, linear, x in zip(gammas, linears, terminals, strict=True)
    ]
    pairs, log_accepts = replica_swap_log_accepts(
        replicas,
        exchange_round=0,
        explore_bias=None,
        cv_fn=_terminal_x_cv,
    )
    assert pairs == [(0, 1), (2, 3)]
    assert log_accepts.device == replicas[0].path.trajectory.device

    uniforms = torch.tensor([0.2, 0.8], dtype=torch.float64, device=log_accepts.device)
    expect = []
    for log_a, u in zip(log_accepts.tolist(), uniforms.tolist(), strict=True):
        expect.append(True if log_a >= 0.0 else math.log(u) < log_a)

    apply_reps = [
        ReplicaState(
            config=ReplicaConfig(kbt=2.5, score_scale=gamma),
            path=_score_path_for_swap(x, linear),
            cv_committed=torch.tensor([x]),
        )
        for gamma, linear, x in zip(gammas, linears, terminals, strict=True)
    ]
    results = attempt_replica_swaps_batched(
        apply_reps,
        exchange_round=0,
        explore_bias=None,
        cv_fn=_terminal_x_cv,
        rng=random.Random(0),
        uniforms=uniforms,
    )
    assert [accepted for _, accepted, _ in results] == expect


def test_mh_and_swap_helpers_do_not_call_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    orig = torch.Tensor.cpu

    def _spy(self: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        calls.append("cpu")
        return orig(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cpu", _spy)

    factors = torch.tensor([0.4, 1.2], dtype=torch.float64)
    uniforms = torch.tensor([0.3, 0.7], dtype=torch.float64)
    _metropolis_mask(factors, random.Random(1), uniforms=uniforms)

    replicas = [
        ReplicaState(
            config=ReplicaConfig(kbt=2.5, score_scale=1.0),
            path=_score_path_for_swap(0.2, 0.5),
            cv_committed=torch.tensor([0.2]),
        ),
        ReplicaState(
            config=ReplicaConfig(kbt=2.5, score_scale=0.9),
            path=_score_path_for_swap(0.6, 1.0),
            cv_committed=torch.tensor([0.6]),
        ),
    ]
    replica_swap_log_accepts(
        replicas,
        exchange_round=0,
        explore_bias=None,
        cv_fn=_terminal_x_cv,
    )
    assert calls == []


@dataclass
class _BatchScaleBias:
    """Per-replica V = scale * cv[..., 0] with a real ``evaluate_batch``."""

    scale: float

    def evaluate(self, cv: object) -> torch.Tensor:
        t = torch.as_tensor(cv, dtype=torch.float64).reshape(-1)
        return t[0] * float(self.scale)

    def evaluate_batch(self, cv: torch.Tensor) -> torch.Tensor:
        t = cv.to(dtype=torch.float64)
        if t.ndim == 1:
            t = t.unsqueeze(0)
        return (t[..., 0] * float(self.scale)).reshape(-1)


def _three_col_cv(x: torch.Tensor) -> torch.Tensor:
    """Dump-style ``(B, 3)`` CV: leading pair plus one spectator column."""
    lead = x.reshape(x.shape[0], -1)[:, 0]
    return torch.stack([lead, lead + 0.1, lead + 0.2], dim=-1)


def test_local_explore_swap_keeps_pair_batch_when_dump_cv_has_extra_cols() -> None:
    """Local Explore: pair evaluate_batch must see (2, leading_ndim), not a flatten."""
    left_bias = _BatchScaleBias(1.0)
    right_bias = _BatchScaleBias(3.0)
    replicas = [
        ReplicaState(
            config=ReplicaConfig(kbt=2.5, score_scale=1.0),
            path=_score_path_for_swap(0.2, 0.5),
            explore_bias=left_bias,
        ),
        ReplicaState(
            config=ReplicaConfig(kbt=2.5, score_scale=1.0),
            path=_score_path_for_swap(0.6, 0.5),
            explore_bias=right_bias,
        ),
    ]
    pairs, log_accepts = replica_swap_log_accepts(
        replicas,
        exchange_round=0,
        explore_bias=None,
        cv_fn=_three_col_cv,
        leading_ndim=2,
    )
    assert pairs == [(0, 1)]
    assert log_accepts.shape == (1,)
    cv_i = _three_col_cv(replicas[0].path.terminal)[0, :2]
    cv_j = _three_col_cv(replicas[1].path.terminal)[0, :2]
    u_ll = float(left_bias.evaluate(cv_i))
    u_lr = float(left_bias.evaluate(cv_j))
    u_rl = float(right_bias.evaluate(cv_i))
    u_rr = float(right_bias.evaluate(cv_j))
    expect = (-u_lr + u_ll - u_rl + u_rr) / 2.5
    assert float(log_accepts[0]) == pytest.approx(expect)


def test_fes_box_occupancy_histc_matches_numpy_histogram() -> None:
    rng = np.random.default_rng(0)
    samples = rng.normal(loc=0.4, scale=0.25, size=200)
    samples = np.concatenate([samples, np.array([-2.0, 3.5])])
    lo, hi, n_bins = 0.0, 1.0, 20
    counts, _ = np.histogram(samples, bins=n_bins, range=(lo, hi))
    expect = float(np.mean(counts > 0))
    got_np = fes_box_bin_occupancy(samples, grid_min=lo, grid_max=hi, n_bins=n_bins)
    got_t = fes_box_bin_occupancy(
        torch.as_tensor(samples, dtype=torch.float64),
        grid_min=lo,
        grid_max=hi,
        n_bins=n_bins,
    )
    assert got_np == pytest.approx(expect)
    assert got_t == pytest.approx(expect)

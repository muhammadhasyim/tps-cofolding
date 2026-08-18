"""Parity tests for the device-resident OneOPES tail (MH, swap, RN, occupancy)."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np
import pytest
import torch

from tps_cofolding.evaluation.tps.fes_box_occupancy import fes_box_bin_occupancy
from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.loop import _metropolis_mask
from tps_cofolding.evaluation.tps.regrow_exchange import (
    GuideField,
    attempt_regrow_exchange,
    guided_log_rn,
)
from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig
from tps_cofolding.evaluation.tps.replica_exchange import (
    ReplicaState,
    _path_stat_sum_vectors,
    attempt_replica_swaps_batched,
    replica_swap_log_accepts,
)
from tests.test_regrow_exchange import GaussianRegrowKernel, _cv_x, _gaussian_path, _replica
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
    pair_starts, log_accepts = replica_swap_log_accepts(
        replicas,
        exchange_round=0,
        explore_bias=None,
        cv_fn=_terminal_x_cv,
    )
    assert pair_starts == [0, 2]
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


def _guided_log_rn_step_loop(
    path: TPSPath,
    z: torch.Tensor,
    guide: GuideField,
    *,
    noise_scale: float = 1.0,
) -> float:
    """Host step loop used as the RN reference (the pre-vectorized formula)."""
    c2 = float(noise_scale) ** 2
    total = 0.0
    for m in range(path.n_steps):
        q = float(path.sigmas[m] ** 2 - path.sigmas[m + 1] ** 2)
        if q <= 1e-30:
            continue
        g = guide.shift(
            path.trajectory[m],
            z,
            sigma=float(path.sigmas[m]),
            sigmas=path.sigmas,
        )
        dw = path.step_eps[m]
        dw64 = dw.reshape(-1).to(dtype=torch.float64)
        g64 = g.reshape(-1).to(dtype=torch.float64)
        total += -(float(torch.dot(dw64, g64)) + 0.5 * float(torch.dot(g64, g64))) / (
            c2 * q
        )
    return total


def test_guided_log_rn_batch_matches_step_loop() -> None:
    z = torch.ones(1, 2, 3)
    guide = GuideField(lambda0=0.4, window=(0.0, 1.0))
    path0 = _gaussian_path(seed=3, guide=guide, z=z)
    path1 = _gaussian_path(seed=8, guide=guide, z=z)
    batched = TPSPath(
        trajectory=torch.cat([path0.trajectory, path1.trajectory], dim=1),
        sigmas=path0.sigmas,
        step_eps=torch.cat([path0.step_eps, path1.step_eps], dim=1),
        step_noise_var=path0.step_noise_var,
    )
    got = guided_log_rn(batched, z, guide, noise_scale=1.0)
    serial = torch.tensor(
        [
            _guided_log_rn_step_loop(path0, z, guide),
            _guided_log_rn_step_loop(path1, z, guide),
        ],
        dtype=torch.float64,
    )
    assert isinstance(got, torch.Tensor)
    assert got.shape == (2,)
    assert torch.allclose(got.to(dtype=torch.float64), serial, atol=1e-6, rtol=1e-6)


def test_guided_regrow_calls_generate_path_once_batch_2() -> None:
    calls: list[int] = []
    inner = GaussianRegrowKernel()

    class RecordingKernel:
        @property
        def device(self) -> torch.device:
            return inner.device

        def generate_path(self, *, batch_size: int = 1, **kwargs: object) -> TPSPath:
            calls.append(int(batch_size))
            return inner.generate_path(batch_size=batch_size, **kwargs)

        def generate_suffix(self, *args: object, **kwargs: object) -> TPSPath:
            return inner.generate_suffix(*args, **kwargs)

    left = _replica(_gaussian_path(seed=1), score_scale=1.0)
    right = _replica(_gaussian_path(seed=2), score_scale=0.8)
    guide = GuideField(lambda0=0.3, window=(0.0, 1.0))
    attempt_regrow_exchange(
        left,
        right,
        kernel=RecordingKernel(),
        mode="guided",
        cv_fn=_cv_x,
        rng=random.Random(0),
        guide_cold=guide,
        guide_hot=guide,
    )
    assert calls == [2]


def test_lambda_at_accepts_tensor_sigma_without_item() -> None:
    sigmas = torch.linspace(4.0, 0.5, 5)
    guide = GuideField(lambda0=0.5, window=(0.0, 1.0))
    sigma = sigmas[2]
    assert isinstance(sigma, torch.Tensor)
    scale = guide.lambda_at(sigma, sigmas)
    assert isinstance(scale, torch.Tensor)
    assert scale.device == sigmas.device
    bound = guide.bind(torch.ones(1, 2, 3), sigmas)
    shift = bound(torch.zeros(1, 2, 3), 2)
    assert shift.device == sigmas.device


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
    pair_starts, log_accepts = replica_swap_log_accepts(
        replicas,
        exchange_round=0,
        explore_bias=None,
        cv_fn=_three_col_cv,
        leading_ndim=2,
    )
    assert pair_starts == [0]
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

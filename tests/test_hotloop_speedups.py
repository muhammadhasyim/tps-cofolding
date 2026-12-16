"""Unit tests for TPS, OPES, and replica-exchange hot-loop vectorizations."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tps_cofolding.backends.boltz2.sampler_core import BoltzSamplerCore
from tps_cofolding.enhanced.composite.bias import CompositeOpesBias
from tps_cofolding.enhanced.composite.multithermal import TorchOPESExpanded
from tps_cofolding.enhanced.opes.bias import TorchOPESBias
from tps_cofolding.enhanced.opes.scaled_explore import ScaledExploreBias
from tps_cofolding.enhanced.replica_exchange.acceptance import (
    _bias_swap_log_accepts,
    attempt_replica_swap,
)
from tps_cofolding.tps.metropolis import _local_move_accept_factors, _replica_accept_factors
from tps_cofolding.tps.path import TPSPath, _path_stat_sums, _path_stat_sums_batch
from tps_cofolding.tps.phase_timing import counting_host_reads
from tps_cofolding.tps.state import ReplicaConfig, ReplicaState


def _make_path(seed: int, *, l_steps: int = 6, n_atoms: int = 4) -> TPSPath:
    gen = torch.Generator().manual_seed(seed)
    traj = torch.randn((l_steps + 1, 1, n_atoms, 3), generator=gen, dtype=torch.float32)
    sigmas = torch.linspace(1.0, 0.05, l_steps + 1, dtype=torch.float64)
    lin = torch.randn((l_steps, 1), generator=gen, dtype=torch.float64)
    quad = torch.rand((l_steps, 1), generator=gen, dtype=torch.float64) + 0.1
    eps_q = torch.rand((l_steps, 1), generator=gen, dtype=torch.float64) * 10.0
    dof = torch.full((l_steps, 1), float(3 * n_atoms), dtype=torch.float64)
    return TPSPath(
        trajectory=traj,
        sigmas=sigmas,
        step_score_linear=lin,
        step_score_quadratic=quad,
        step_eps_quadratic=eps_q,
        step_noise_dof=dof,
    )


def _make_opes(seed: int = 0) -> TorchOPESBias:
    bias = TorchOPESBias(
        ndim=2,
        kbt=2.5,
        barrier=30.0,
        biasfactor=10.0,
        fixed_sigma=torch.tensor([0.4, 0.4], dtype=torch.float64),
        pace=1,
        explore=False,
    )
    rng = np.random.default_rng(seed)
    for step in range(1, 7):
        bias.update(torch.tensor(rng.normal(size=2), dtype=torch.float64), step)
    return bias


def _make_expanded(seed: int = 0) -> TorchOPESExpanded:
    mt = TorchOPESExpanded(
        kbt=2.5,
        pace=1,
        observation_steps=4,
        temp_min=300.0,
        temp_max=450.0,
    )
    rng = np.random.default_rng(seed)
    for step in range(1, 10):
        mt.update(float(rng.normal(loc=2.0, scale=1.5)), step)
    assert mt.initialized
    return mt


def test_compile_batch_buckets_halving_and_linear(monkeypatch):
    assert BoltzSamplerCore._build_compile_batch_buckets(148, 4, spacing="halving") == (
        19,
        37,
        74,
        148,
    )
    assert BoltzSamplerCore._build_compile_batch_buckets(148, 4, spacing="linear") == (
        37,
        74,
        111,
        148,
    )
    with pytest.raises(ValueError, match="compile_batch_bucket_spacing"):
        BoltzSamplerCore._build_compile_batch_buckets(16, 4, spacing="quadratic")

    from tests.mock_boltz_diffusion import GaussianPosteriorMockDiffusion

    monkeypatch.setenv("TPS_COMPILE_BATCH_PAD", "16")
    monkeypatch.setenv("TPS_COMPILE_BATCH_BUCKETS", "4")
    monkeypatch.setenv("TPS_COMPILE_BATCH_BUCKET_SPACING", "linear")
    core = BoltzSamplerCore(
        GaussianPosteriorMockDiffusion(),
        torch.ones(1, 4),
        {},
        multiplicity=1,
    )
    assert core._compile_batch_buckets == (4, 8, 12, 16)


def test_torch_opes_expanded_batch_and_vectorized_delta_f_match_scalar():
    mt = _make_expanded(seed=5)
    u_old = torch.tensor([-1.2, 0.4, 2.1, 4.8], dtype=torch.float64)
    u_new = torch.tensor([0.3, -0.5, 3.3, 1.0], dtype=torch.float64)
    batch_factors = mt.compute_acceptance_factor_batch(u_old, u_new)
    scalar_factors = torch.stack(
        [mt.compute_acceptance_factor(u_old[i], u_new[i]) for i in range(4)]
    )
    torch.testing.assert_close(batch_factors, scalar_factors, rtol=1e-13, atol=1e-13)


def test_composite_sum_tensor_and_grouped_acceptance_match_reference():
    c0 = CompositeOpesBias(
        kernel=_make_opes(1),
        multithermal=None,
        cv_names=("c0", "c1"),
        score_scale=1.0,
    )
    c1 = CompositeOpesBias(
        kernel=_make_opes(2),
        multithermal=_make_expanded(3),
        cv_names=("c0", "c1"),
        score_scale=0.88,
    )
    replicas = [
        ReplicaState(ReplicaConfig(kbt=2.5, score_scale=1.0), _make_path(10), explore_bias=c0),
        ReplicaState(ReplicaConfig(kbt=2.5, score_scale=1.0), _make_path(11), explore_bias=c0),
        ReplicaState(
            ReplicaConfig(kbt=2.5, score_scale=0.88, bias_scale=0.8),
            _make_path(12),
            explore_bias=ScaledExploreBias(c1, bias_scale=0.8),
        ),
        ReplicaState(
            ReplicaConfig(kbt=2.5, score_scale=0.88, bias_scale=0.8),
            _make_path(13),
            explore_bias=ScaledExploreBias(c1, bias_scale=0.8),
        ),
    ]
    candidates = [_make_path(20 + i) for i in range(4)]
    cv_old = torch.tensor([[0.1, 0.2], [-0.3, 0.4], [0.5, -0.1], [-0.2, -0.4]], dtype=torch.float64)
    cv_new = torch.tensor([[0.2, -0.1], [0.0, 0.3], [-0.4, 0.6], [0.3, 0.1]], dtype=torch.float64)
    biases = [r.explore_bias for r in replicas]

    with counting_host_reads() as counts:
        got = _local_move_accept_factors(
            biases, replicas, candidates, cv_old, cv_new, leading_ndim=2,
        )
    assert counts.get("shoot.path_stat_sums", 0) == 0

    want = []
    for i in range(4):
        inner = c0 if i < 2 else c1
        scale = 1.0 if i < 2 else 0.8
        f = inner.compute_acceptance_factor(
            cv_old[i],
            cv_new[i],
            sums_old=_path_stat_sums(replicas[i].path),
            sums_new=_path_stat_sums(candidates[i]),
        )
        want.append(f ** scale)
    torch.testing.assert_close(got, torch.stack(want), rtol=1e-12, atol=1e-12)


def test_grouped_replica_accept_factors_and_swap_log_accepts():
    b0 = _make_opes(7)
    b1 = _make_opes(8)
    biases = [b0, b0, ScaledExploreBias(b1, bias_scale=0.75), ScaledExploreBias(b1, bias_scale=0.75)]
    cv_old = torch.randn((4, 3), dtype=torch.float64)
    cv_new = torch.randn((4, 3), dtype=torch.float64)
    got = _replica_accept_factors(biases, cv_old, cv_new, leading_ndim=2)
    want = torch.stack(
        [
            b0.compute_acceptance_factor(cv_old[0, :2], cv_new[0, :2]),
            b0.compute_acceptance_factor(cv_old[1, :2], cv_new[1, :2]),
            b1.compute_acceptance_factor(cv_old[2, :2], cv_new[2, :2]) ** 0.75,
            b1.compute_acceptance_factor(cv_old[3, :2], cv_new[3, :2]) ** 0.75,
        ]
    )
    torch.testing.assert_close(got, want, rtol=1e-12, atol=1e-12)

    c0 = CompositeOpesBias(kernel=b0, multithermal=None, cv_names=("c0", "c1"), score_scale=1.0)
    c1 = CompositeOpesBias(
        kernel=b1, multithermal=_make_expanded(9), cv_names=("c0", "c1"), score_scale=0.9,
    )
    reps = [
        ReplicaState(ReplicaConfig(kbt=2.5, score_scale=1.0), _make_path(31), explore_bias=c0),
        ReplicaState(
            ReplicaConfig(kbt=2.5, score_scale=0.9, bias_scale=0.85),
            _make_path(32),
            explore_bias=ScaledExploreBias(c1, bias_scale=0.85),
        ),
    ]

    def _cv_fn(x: torch.Tensor) -> torch.Tensor:
        x64 = x.reshape(x.shape[0], -1, 3).double()
        out = torch.stack(
            [(x64[:, 0] - x64[:, 1]).norm(dim=-1), (x64[:, 0] - x64[:, 2]).norm(dim=-1)],
            dim=-1,
        )
        return out[0] if out.shape[0] == 1 else out

    batched_delta_v = _bias_swap_log_accepts(
        reps, [(0, 1)], explore_bias=None, cv_fn=_cv_fn, leading_ndim=2,
    )
    import copy
    import random

    r_left, r_right = copy.deepcopy(reps[0]), copy.deepcopy(reps[1])
    _, scalar_total = attempt_replica_swap(
        r_left,
        r_right,
        explore_bias=None,
        cv_fn=_cv_fn,
        rng=random.Random(0),
        leading_ndim=2,
        terminal_reshoot_dgamma=0.01,  # isolate Delta V_ij without path-weight cross term
    )
    assert float(batched_delta_v[0].item()) == pytest.approx(scalar_total, rel=1e-12, abs=1e-12)


def test_path_stat_sums_batch_single_host_read():
    paths = [_make_path(40 + i) for i in range(5)]
    with counting_host_reads() as counts:
        batch = _path_stat_sums_batch(paths)
    assert counts.get("shoot.path_stat_sums", 0) == 1
    assert batch == [_path_stat_sums(p) for p in paths]

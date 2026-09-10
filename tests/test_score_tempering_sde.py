"""Tests for reverse-SDE score tempering with rescorable path statistics."""

from __future__ import annotations

import math
import os
import random

import numpy as np
import pytest
import torch

from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore
from tps_cofolding.backends.boltz.reverse_sde_sampler import (
    build_effective_sigmas,
    tempering_schedule_c,
)
from tps_cofolding.evaluation.tps.boltz_reverse_sde_kernel import BoltzReverseSDEKernel
from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.loop import _splice_path, batched_suffix_for_replica
from tps_cofolding.evaluation.tps.oneopes_checkpoint import (
    pack_run_state_payload,
    restore_run_state_from_checkpoint,
    unpack_run_state_payload,
)
from tps_cofolding.evaluation.tps.oneopes_fes import (
    ReplicaCVSample,
    compute_replica0_reweight_fes,
    has_score_tempering_metadata,
    reweight_log_weights_for_samples,
)
from tps_cofolding.evaluation.tps.replica_config import (
    ReplicaConfig,
    ReplicaExchangeConfig,
    validate_score_tempering_config,
)
from tps_cofolding.evaluation.tps.replica_exchange import (
    OneOPESProgress,
    OneOPESRunState,
    ReplicaState,
    _score_tempering_swap_log_path,
    advance_oneopes_round,
    attempt_replica_swap,
    can_batch_cross_replica_shoots,
    init_oneopes_state,
)
from tests.mock_boltz_diffusion import MockDiffusion
from tests.test_replica_exchange import MockBias
from tests.test_tps_loop import LoopFakeKernel, _always_reactive, _terminal_x_cv


def _gaussian_log_weight(delta: float, linear: float, quadratic: float) -> float:
    return -delta * linear + 0.5 * delta * delta * quadratic


def test_direct_gaussian_log_density_matches_stored_weight() -> None:
    h = 0.25
    d = torch.tensor([0.3, -0.1, 0.2])
    z = torch.tensor([1.0, -0.5, 0.2])
    r = math.sqrt(h) * z
    drift = 0.9 * h * d
    linear = float((r * drift).sum() / h)
    quadratic = float((drift * drift).sum() / h)
    gamma = 1.9
    expected = _gaussian_log_weight(gamma - 1.0, linear, quadratic)
    path = TPSPath(
        trajectory=torch.zeros(2, 1, 3, 3),
        sigmas=torch.tensor([1.0, 0.0]),
        step_score_linear=torch.tensor([linear], dtype=torch.float64),
        step_score_quadratic=torch.tensor([quadratic], dtype=torch.float64),
    )
    assert math.isclose(path.score_tempering_log_weight(gamma), expected, rel_tol=1e-6)


def test_toy_reweight_mean_near_zero() -> None:
    rng = np.random.default_rng(0)
    gamma = 0.98
    n = 5000
    linear = rng.normal(size=n)
    quadratic = np.full(n, 2.0)
    log_w = np.array(
        [_gaussian_log_weight(gamma - 1.0, float(l), float(q)) for l, q in zip(linear, quadratic)],
    )
    w = np.exp(log_w - log_w.max())
    w /= w.sum()
    assert abs(float(np.sum(w * linear))) < 0.15


def test_path_rescore_at_multiple_gamma() -> None:
    linear = torch.tensor([0.2, -0.1], dtype=torch.float64)
    quadratic = torch.tensor([1.5, 0.8], dtype=torch.float64)
    path = TPSPath(
        trajectory=torch.zeros(3, 1, 2, 3),
        sigmas=torch.linspace(1.0, 0.0, 3),
        step_score_linear=linear,
        step_score_quadratic=quadratic,
    )
    assert path.score_tempering_log_weight(0.98) != path.score_tempering_log_weight(0.99)


def test_splice_preserves_score_stats() -> None:
    prefix = TPSPath(
        trajectory=torch.zeros(4, 1, 2, 3),
        sigmas=torch.linspace(1.0, 0.1, 4),
        step_score_linear=torch.tensor([0.1, 0.2, 0.25], dtype=torch.float64),
        step_score_quadratic=torch.tensor([1.0, 1.1, 1.15], dtype=torch.float64),
    )
    suffix = TPSPath(
        trajectory=torch.ones(3, 1, 2, 3),
        sigmas=torch.linspace(0.5, 0.0, 3),
        step_score_linear=torch.tensor([0.3, 0.4], dtype=torch.float64),
        step_score_quadratic=torch.tensor([1.2, 1.3], dtype=torch.float64),
    )
    merged = _splice_path(prefix, suffix, shoot_index=2)
    assert merged.step_score_linear is not None
    assert torch.allclose(
        merged.step_score_linear,
        torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float64),
    )


def test_splice_path_aligns_1d_prefix_with_width1_suffix_stats() -> None:
    """Seeded replicas store ``(L,)``; cv_be pair-suffix slices keep ``(L, 1)``."""
    prefix = TPSPath(
        trajectory=torch.zeros(4, 1, 2, 3),
        sigmas=torch.linspace(1.0, 0.1, 4),
        step_score_linear=torch.tensor([0.1, 0.2, 0.25], dtype=torch.float64),
        step_score_quadratic=torch.tensor([1.0, 1.1, 1.15], dtype=torch.float64),
        step_eps_quadratic=torch.tensor([0.01, 0.02, 0.03], dtype=torch.float64),
        step_noise_dof=torch.tensor([3.0, 3.0, 3.0], dtype=torch.float64),
    )
    suffix = TPSPath(
        trajectory=torch.ones(3, 1, 2, 3),
        sigmas=torch.linspace(0.5, 0.0, 3),
        step_score_linear=torch.tensor([[0.3], [0.4]], dtype=torch.float64),
        step_score_quadratic=torch.tensor([[1.2], [1.3]], dtype=torch.float64),
        step_eps_quadratic=torch.tensor([[0.04], [0.05]], dtype=torch.float64),
        step_noise_dof=torch.tensor([[3.0], [3.0]], dtype=torch.float64),
    )
    merged = _splice_path(prefix, suffix, shoot_index=2)
    assert merged.step_score_linear is not None
    torch.testing.assert_close(
        merged.step_score_linear.reshape(-1),
        torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float64),
    )
    assert merged.step_score_quadratic is not None
    torch.testing.assert_close(
        merged.step_score_quadratic.reshape(-1),
        torch.tensor([1.0, 1.1, 1.2, 1.3], dtype=torch.float64),
    )


def test_splice_path_fills_missing_suffix_score_stats() -> None:
    """Heun score-tempering suffixes may omit (L_k, Q_k) on zero-churn steps."""
    prefix = TPSPath(
        trajectory=torch.zeros(4, 1, 2, 3),
        sigmas=torch.linspace(1.0, 0.1, 4),
        step_score_linear=torch.tensor([0.1, 0.2, 0.25], dtype=torch.float64),
        step_score_quadratic=torch.tensor([1.0, 1.1, 1.15], dtype=torch.float64),
    )
    suffix = TPSPath(
        trajectory=torch.ones(3, 1, 2, 3),
        sigmas=torch.linspace(0.5, 0.0, 3),
        step_score_linear=None,
        step_score_quadratic=None,
    )
    merged = _splice_path(prefix, suffix, shoot_index=2)
    assert merged.step_score_linear is not None
    assert torch.allclose(
        merged.step_score_linear,
        torch.tensor([0.1, 0.2, 0.0, 0.0], dtype=torch.float64),
    )
    assert merged.step_score_quadratic is not None
    assert torch.allclose(
        merged.step_score_quadratic,
        torch.tensor([1.0, 1.1, 0.0, 0.0], dtype=torch.float64),
    )


def test_replica_exchange_cross_gamma_ratio() -> None:
    path_i = TPSPath(
        trajectory=torch.zeros(2, 1, 1, 3),
        sigmas=torch.tensor([1.0, 0.0]),
        step_score_linear=torch.tensor([0.5], dtype=torch.float64),
        step_score_quadratic=torch.tensor([2.0], dtype=torch.float64),
    )
    path_j = TPSPath(
        trajectory=torch.ones(2, 1, 1, 3),
        sigmas=torch.tensor([1.0, 0.0]),
        step_score_linear=torch.tensor([-0.2], dtype=torch.float64),
        step_score_quadratic=torch.tensor([1.5], dtype=torch.float64),
    )
    left = ReplicaState(config=ReplicaConfig(kbt=2.5, score_scale=1.0), path=path_i)
    right = ReplicaState(config=ReplicaConfig(kbt=2.5, score_scale=0.99), path=path_j)
    gi, gj = 1.0, 0.99
    expected_path = (
        path_i.score_tempering_log_weight(gi)
        + path_j.score_tempering_log_weight(gj)
        - path_i.score_tempering_log_weight(gj)
        - path_j.score_tempering_log_weight(gi)
    )
    assert math.isclose(_score_tempering_swap_log_path(left, right), expected_path, rel_tol=1e-9)


def test_checkpoint_roundtrip_preserves_score_stats() -> None:
    traj = torch.randn(3, 1, 2, 3)
    sigmas = torch.tensor([1.0, 0.5, 0.0])
    linear = torch.tensor([0.5, -0.1], dtype=torch.float64)
    quadratic = torch.tensor([2.0, 1.5], dtype=torch.float64)
    path = TPSPath(
        trajectory=traj,
        sigmas=sigmas,
        step_score_linear=linear,
        step_score_quadratic=quadratic,
    )
    rep = ReplicaState(config=ReplicaConfig(kbt=2.5, score_scale=0.99), path=path)
    state = OneOPESRunState(
        replicas=[rep],
        completed_round=1,
        exchange_round=0,
        replica0_terminals=[traj[-1]],
        replica0_samples=[],
        all_replica_samples=[],
        progress=OneOPESProgress(0, 0, 0, 0, []),
    )
    payload = pack_run_state_payload(state)
    restored, _ = unpack_run_state_payload(payload)
    restored_path = restored.replicas[0].path
    assert restored_path.step_score_linear is not None
    assert torch.allclose(restored_path.step_score_linear, linear)
    assert math.isclose(
        restored_path.score_tempering_log_weight(0.99),
        path.score_tempering_log_weight(0.99),
    )
    moved, _ = restore_run_state_from_checkpoint(payload, device="cpu")
    assert moved.replicas[0].path.step_score_quadratic is not None


def test_score_tempering_fes_uses_combined_log_weights() -> None:
    rows = [
        ReplicaCVSample(
            replica_idx=0,
            mc_step=1,
            cv=(0.1,),
            explore_bias_kbt=0.4,
            log_path_weight=0.2,
            replica_score_scale=1.0,
            tempering_mode="score_tempering",
        ),
        ReplicaCVSample(
            replica_idx=1,
            mc_step=2,
            cv=(0.3,),
            explore_bias_kbt=0.5,
            log_path_weight=-0.1,
            replica_score_scale=0.99,
            tempering_mode="score_tempering",
        ),
    ]
    assert has_score_tempering_metadata(rows)
    log_w = reweight_log_weights_for_samples(rows, kbt0=2.5)
    assert log_w.shape == (2,)
    assert math.isclose(float(log_w[0]), 0.4 + 0.2, rel_tol=1e-12)
    assert math.isclose(float(log_w[1]), 0.5 - 0.1, rel_tol=1e-12)
    meta = compute_replica0_reweight_fes(
        rows,
        cv_index=0,
        kbt=2.5,
        sigma=0.5,
        grid_min=-1.0,
        grid_max=1.0,
        log_weights=log_w,
        burnin_fraction=0.0,
    )
    assert meta["n_samples"] == 2
    assert meta["effective_sample_size"] > 0.0


def test_gamma_one_reverse_sde_parity() -> None:
    mock = MockDiffusion(device=torch.device("cpu"))
    atom_mask = torch.ones(1, 4, dtype=torch.float32)
    core = BoltzSamplerCore(mock, atom_mask, {}, multiplicity=1, sampling_solver="euler")
    kernel = BoltzReverseSDEKernel(core, n_steps=3)
    torch.manual_seed(7)
    path_a = kernel.generate_path(batch_size=1, score_scale=1.0)
    torch.manual_seed(7)
    path_b = kernel.generate_path(batch_size=1, score_scale=1.0)
    assert torch.allclose(path_a.trajectory, path_b.trajectory)
    assert math.isclose(path_a.score_tempering_log_weight(1.0), 0.0, abs_tol=1e-12)


def test_validate_score_tempering_rejects_multiwalker() -> None:
    cfg = ReplicaExchangeConfig.from_dict(
        {
            "mode": "score_tempering",
            "exchange_interval": 10,
            "configs": [
                {"kbt": 2.5, "score_scale": 1.0},
                {"kbt": 2.5, "score_scale": 0.99},
            ],
        },
    )
    validate_score_tempering_config(cfg, n_walkers_per_replica=1)
    try:
        validate_score_tempering_config(cfg, n_walkers_per_replica=2)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_init_paths_use_per_replica_score_scale() -> None:
    kernel = LoopFakeKernel(n_steps=4)
    configs = [
        ReplicaConfig(kbt=2.5, score_scale=1.0),
        ReplicaConfig(kbt=2.5, score_scale=0.99),
    ]
    state = init_oneopes_state(
        kernel,
        _terminal_x_cv,
        configs,
        explore_bias=MockBias(scale=0.0),
        score_tempering=True,
    )
    assert len(state.replicas) == 2


def test_sigma_min_stop_truncates_and_terminal_zero_stats() -> None:
    mock = MockDiffusion(device=torch.device("cpu"))
    atom_mask = torch.ones(1, 4, dtype=torch.float32)
    core = BoltzSamplerCore(mock, atom_mask, {}, multiplicity=1, sampling_solver="euler")
    core.build_schedule(3)
    stop = 0.5
    eff = build_effective_sigmas(core.schedule, sigma_min_stop=stop)
    assert eff[-1] == stop
    assert all(s > stop for s in eff[:-1])

    denoise_sigmas: list[float] = []

    def _track_denoise(x, sigma, batch_size=1):
        denoise_sigmas.append(float(sigma))
        return core._call_denoiser.__wrapped__(core, x, sigma, batch_size=batch_size)  # type: ignore[attr-defined]

    # Patch instance method directly
    original = core._call_denoiser

    def _wrapped(x, sigma, batch_size=1):
        denoise_sigmas.append(float(sigma))
        return original(x, sigma, batch_size=batch_size)

    core._call_denoiser = _wrapped  # type: ignore[method-assign]

    kernel = BoltzReverseSDEKernel(core, n_steps=3, sigma_min_stop=stop)
    path = kernel.generate_path(batch_size=1, score_scale=1.0)

    assert path.step_score_linear is not None
    assert path.step_score_quadratic is not None
    assert int(path.step_score_linear.shape[0]) == path.n_steps
    assert int(path.trajectory.shape[0]) == path.n_steps + 1
    assert float(path.step_score_linear[-1]) == 0.0
    assert float(path.step_score_quadratic[-1]) == 0.0
    assert float(path.sigmas[-2]) == stop
    assert all(float(s) >= stop - 1e-6 or s == 0.0 for s in path.sigmas.tolist())
    assert denoise_sigmas
    assert all(s >= stop - 1e-6 for s in denoise_sigmas)
    assert math.isclose(denoise_sigmas[-1], stop, rel_tol=1e-5)


def test_missing_score_stats_raises_on_cross_gamma_swap() -> None:
    path = TPSPath(
        trajectory=torch.zeros(2, 1, 1, 3),
        sigmas=torch.tensor([1.0, 0.0]),
    )
    left = ReplicaState(config=ReplicaConfig(kbt=2.5, score_scale=1.0), path=path)
    right = ReplicaState(config=ReplicaConfig(kbt=2.5, score_scale=0.99), path=path)
    try:
        _score_tempering_swap_log_path(left, right)
        raise AssertionError("expected RuntimeError")
    except RuntimeError:
        pass


def test_attempt_replica_swap_includes_cross_gamma_path_ratio() -> None:
    path_i = TPSPath(
        trajectory=torch.zeros(2, 1, 1, 3),
        sigmas=torch.tensor([1.0, 0.0]),
        step_score_linear=torch.tensor([0.5], dtype=torch.float64),
        step_score_quadratic=torch.tensor([2.0], dtype=torch.float64),
    )
    path_j = TPSPath(
        trajectory=torch.ones(2, 1, 1, 3),
        sigmas=torch.tensor([1.0, 0.0]),
        step_score_linear=torch.tensor([-0.2], dtype=torch.float64),
        step_score_quadratic=torch.tensor([1.5], dtype=torch.float64),
    )
    left = ReplicaState(config=ReplicaConfig(kbt=2.5, score_scale=1.0), path=path_i)
    right = ReplicaState(config=ReplicaConfig(kbt=2.5, score_scale=0.99), path=path_j)

    def cv_fn(x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(1)

    rng = random.Random(0)
    expected_path = _score_tempering_swap_log_path(left, right)
    _, log_accept = attempt_replica_swap(
        left,
        right,
        explore_bias=MockBias(scale=0.0),
        cv_fn=cv_fn,
        rng=rng,
    )
    assert math.isclose(log_accept, expected_path, rel_tol=1e-9)


def test_tempering_schedule_endpoints() -> None:
    assert tempering_schedule_c(100.0, sigma_max=100.0, sigma_min=1.0) == 0.0
    assert tempering_schedule_c(1.0, sigma_max=100.0, sigma_min=1.0) == 1.0
    assert tempering_schedule_c(75.0, sigma_max=50.0, sigma_min=1.0) == 0.0
    assert tempering_schedule_c(10.0, sigma_max=50.0, sigma_min=1.0) > 0.0


class ScoreTemperingFakeKernel:
    """Minimal kernel with rescorable stats for OneOPES integration tests."""

    n_steps: int = 2

    def __init__(self) -> None:
        self.suffix_calls: list[tuple[int, tuple[float, ...]]] = []

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    def _recorded_scales(self, score_scale: float | torch.Tensor, batch: int) -> tuple[float, ...]:
        if isinstance(score_scale, torch.Tensor):
            values = [float(v) for v in score_scale.detach().reshape(-1).tolist()]
            if len(values) == 1:
                return tuple(values * batch)
            return tuple(values)
        return tuple(float(score_scale) for _ in range(batch))

    def _make_path(
        self,
        *,
        starts: list[float],
        n_trans: int,
        gammas: tuple[float, ...],
    ) -> TPSPath:
        batch = len(starts)
        frames = []
        for j in range(n_trans + 1):
            frame = torch.zeros(batch, 1, 3)
            for idx, start in enumerate(starts):
                frame[idx] = start + float(j)
            frames.append(frame)
        traj = torch.stack(frames, dim=0)
        sigmas = torch.linspace(1.0, 0.1, n_trans + 1)
        linear = torch.tensor(
            [[float(gamma)] * n_trans for gamma in gammas],
            dtype=torch.float64,
        ).T.contiguous()
        quadratic = torch.ones(n_trans, batch, dtype=torch.float64)
        if batch == 1:
            linear = linear.reshape(-1)
            quadratic = quadratic.reshape(-1)
        return TPSPath(
            trajectory=traj,
            sigmas=sigmas,
            step_score_linear=linear,
            step_score_quadratic=quadratic,
        )

    def generate_path(
        self,
        *,
        batch_size: int = 1,
        score_scale: float | torch.Tensor = 1.0,
        noise_scale: float | torch.Tensor = 1.0,
    ) -> TPSPath:
        del noise_scale
        batch = int(batch_size)
        x_k = torch.zeros(batch, 1, 3)
        return self.generate_suffix(
            x_k,
            start_step=0,
            score_scale=score_scale,
            batch_size=batch,
        )

    def generate_suffix(
        self,
        x_k: torch.Tensor,
        start_step: int,
        *,
        batch_size: int | None = None,
        score_scale: float | torch.Tensor = 1.0,
        noise_scale: float | torch.Tensor = 1.0,
    ) -> TPSPath:
        del noise_scale
        batch = int(x_k.shape[0]) if batch_size is None else int(batch_size)
        gammas = self._recorded_scales(score_scale, batch)
        self.suffix_calls.append((batch, gammas))
        n_trans = self.n_steps - int(start_step)
        starts = [float(x_k[i].reshape(-1)[0].item()) for i in range(batch)]
        return self._make_path(starts=starts, n_trans=n_trans, gammas=gammas)


def _score_path_with_stats(*, n_steps: int = 2) -> TPSPath:
    traj = torch.zeros(n_steps + 1, 1, 1, 3)
    return TPSPath(
        trajectory=traj,
        sigmas=torch.linspace(1.0, 0.1, n_steps + 1),
        step_score_linear=torch.zeros(n_steps, dtype=torch.float64),
        step_score_quadratic=torch.ones(n_steps, dtype=torch.float64),
    )


def test_can_batch_enabled_for_score_tempering() -> None:
    path = _score_path_with_stats()
    state = OneOPESRunState(
        replicas=[
            ReplicaState(
                config=ReplicaConfig(kbt=2.5, score_scale=1.0),
                path=path,
                cv_committed=torch.zeros(1),
            ),
            ReplicaState(
                config=ReplicaConfig(kbt=2.5, score_scale=0.95),
                path=path,
                cv_committed=torch.zeros(1),
            ),
            ReplicaState(
                config=ReplicaConfig(kbt=2.5, score_scale=0.90),
                path=path,
                cv_committed=torch.zeros(1),
            ),
        ],
        completed_round=0,
        exchange_round=0,
        replica0_terminals=[],
        replica0_samples=[],
        all_replica_samples=[],
        progress=OneOPESProgress(
            n_shoot=0,
            n_shoot_accepted=0,
            n_exchange=0,
            n_exchange_accepted=0,
            per_replica=[
                {"shoot": 0, "accepted": 0},
                {"shoot": 0, "accepted": 0},
                {"shoot": 0, "accepted": 0},
            ],
        ),
    )
    assert can_batch_cross_replica_shoots(state) is True

    same_scale = OneOPESRunState(
        replicas=[
            ReplicaState(
                config=ReplicaConfig(kbt=2.5, score_scale=1.0),
                path=path,
                cv_committed=torch.zeros(1),
            ),
            ReplicaState(
                config=ReplicaConfig(kbt=2.5, score_scale=1.0),
                path=path,
                cv_committed=torch.zeros(1),
            ),
        ],
        completed_round=0,
        exchange_round=0,
        replica0_terminals=[],
        replica0_samples=[],
        all_replica_samples=[],
        progress=OneOPESProgress(
            n_shoot=0,
            n_shoot_accepted=0,
            n_exchange=0,
            n_exchange_accepted=0,
            per_replica=[{"shoot": 0, "accepted": 0}, {"shoot": 0, "accepted": 0}],
        ),
    )
    assert can_batch_cross_replica_shoots(same_scale) is True


def test_advance_oneopes_round_score_tempering_batched_shoots() -> None:
    kernel = ScoreTemperingFakeKernel()
    configs = (
        ReplicaConfig(kbt=2.5, score_scale=1.0),
        ReplicaConfig(kbt=2.5, score_scale=0.95),
    )
    state = init_oneopes_state(
        kernel,
        lambda x: torch.zeros(1),
        configs,
        explore_bias=MockBias(scale=0.0),
        score_tempering=True,
    )
    assert can_batch_cross_replica_shoots(state) is True
    kernel.suffix_calls.clear()

    advance_oneopes_round(
        state,
        mc_step=1,
        kernel=kernel,
        cv_fn=lambda x: torch.zeros(1),
        exchange_interval=1,
        reactivity_fn=_always_reactive,
        rng=random.Random(0),
        score_tempering=True,
        tempering_mode="score_tempering",
    )

    assert state.completed_round == 1
    assert len(kernel.suffix_calls) == 1
    batch, scales = kernel.suffix_calls[0]
    assert batch == 2
    assert scales == pytest.approx((1.0, 0.95))
    for replica in state.replicas:
        assert replica.path.has_score_tempering_stats


def test_advance_oneopes_round_score_tempering_chunks_suffix() -> None:
    kernel = ScoreTemperingFakeKernel()
    configs = (
        ReplicaConfig(kbt=2.5, score_scale=1.0),
        ReplicaConfig(kbt=2.5, score_scale=0.95),
    )
    state = init_oneopes_state(
        kernel,
        lambda x: torch.zeros(1),
        configs,
        explore_bias=MockBias(scale=0.0),
        score_tempering=True,
    )
    kernel.suffix_calls.clear()
    old = os.environ.get("TPS_CROSS_REPLICA_SHOOT_BATCH")
    os.environ["TPS_CROSS_REPLICA_SHOOT_BATCH"] = "1"
    try:
        advance_oneopes_round(
            state,
            mc_step=1,
            kernel=kernel,
            cv_fn=lambda x: torch.zeros(1),
            exchange_interval=1,
            reactivity_fn=_always_reactive,
            rng=random.Random(0),
            score_tempering=True,
            tempering_mode="score_tempering",
        )
    finally:
        if old is None:
            os.environ.pop("TPS_CROSS_REPLICA_SHOOT_BATCH", None)
        else:
            os.environ["TPS_CROSS_REPLICA_SHOOT_BATCH"] = old

    assert [batch for batch, _ in kernel.suffix_calls] == [1, 1]
    assert kernel.suffix_calls[0][1] == pytest.approx((1.0,))
    assert kernel.suffix_calls[1][1] == pytest.approx((0.95,))
    assert state.replicas[0].path.step_score_linear is not None
    assert state.replicas[1].path.step_score_linear is not None


def test_batched_suffix_matches_solo_generate_suffix() -> None:
    kernel = ScoreTemperingFakeKernel()
    x0 = torch.tensor([[[0.0, 0.0, 0.0]], [[4.0, 0.0, 0.0]]])
    gammas = torch.tensor([1.0, 0.85], dtype=torch.float64)
    batched = kernel.generate_suffix(x0, start_step=0, score_scale=gammas)
    for idx, gamma in enumerate((1.0, 0.85)):
        solo = kernel.generate_suffix(
            x0[idx : idx + 1],
            start_step=0,
            score_scale=gamma,
        )
        sliced = batched_suffix_for_replica(batched, idx)
        assert torch.equal(sliced.trajectory, solo.trajectory)
        assert torch.allclose(sliced.step_score_linear, solo.step_score_linear)
        assert torch.allclose(sliced.step_score_quadratic, solo.step_score_quadratic)


def test_sigma_tempering_max_caps_schedule() -> None:
    mock = MockDiffusion(device=torch.device("cpu"))
    atom_mask = torch.ones(1, 4, dtype=torch.float32)
    core = BoltzSamplerCore(mock, atom_mask, {}, multiplicity=1, sampling_solver="euler")
    core.build_schedule(3)
    eff = build_effective_sigmas(core.schedule, sigma_min_stop=None)
    native_max = float(eff[0])
    configured = native_max * 0.5
    kernel = BoltzReverseSDEKernel(
        core,
        n_steps=3,
        sigma_tempering_max=configured,
    )
    assert math.isclose(kernel._sde._tempering_sigma_max(), configured, rel_tol=1e-6)
    assert tempering_schedule_c(native_max, sigma_max=configured, sigma_min=float(eff[-1])) == 0.0


def test_n_steps_excludes_terminal_when_sigma_min_zero() -> None:
    mock = MockDiffusion(device=torch.device("cpu"))
    atom_mask = torch.ones(1, 4, dtype=torch.float32)
    core = BoltzSamplerCore(mock, atom_mask, {}, multiplicity=1, sampling_solver="euler")
    core.build_schedule(3)
    eff = build_effective_sigmas(core.schedule, sigma_min_stop=None)
    kernel = BoltzReverseSDEKernel(core, n_steps=3, sigma_min_stop=None)
    if float(eff[-1]) <= 0.0:
        assert kernel.n_steps == max(0, len(eff) - 1)


def test_missing_path_weight_raises_for_non_base_score_replica() -> None:
    rows = [
        ReplicaCVSample(
            replica_idx=0,
            mc_step=1,
            cv=(0.5,),
            explore_bias_kbt=0.0,
            log_path_weight=0.0,
            replica_score_scale=1.0,
            tempering_mode="score_tempering",
        ),
        ReplicaCVSample(
            replica_idx=1,
            mc_step=1,
            cv=(0.6,),
            explore_bias_kbt=0.0,
            log_path_weight=None,
            replica_score_scale=0.95,
            tempering_mode="score_tempering",
        ),
    ]
    try:
        reweight_log_weights_for_samples(rows, kbt0=2.5, tempering_mode="score_tempering")
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "missing log_path_weight" in str(exc)


def test_checkpoint_roundtrip_preserves_tempering_mode() -> None:
    run_state = OneOPESRunState(
        replicas=[
            ReplicaState(
                config=ReplicaConfig(kbt=2.5, score_scale=1.0),
                path=_score_path_with_stats(),
                cv_committed=torch.zeros(1),
            ),
        ],
        completed_round=1,
        exchange_round=0,
        replica0_terminals=[],
        replica0_samples=[
            ReplicaCVSample(
                replica_idx=0,
                mc_step=1,
                cv=(0.5,),
                explore_bias_kbt=0.1,
                log_path_weight=0.0,
                replica_score_scale=1.0,
                tempering_mode="score_tempering",
            ),
        ],
        all_replica_samples=[],
        progress=OneOPESProgress(
            n_shoot=1,
            n_shoot_accepted=1,
            n_exchange=0,
            n_exchange_accepted=0,
            per_replica=[{"shoot": 1, "accepted": 1}],
        ),
    )
    payload = pack_run_state_payload(run_state)
    restored, _ = unpack_run_state_payload(payload)
    sample = restored.replica0_samples[0]
    assert sample.tempering_mode == "score_tempering"
    assert sample.replica_score_scale == 1.0

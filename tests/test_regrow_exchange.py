"""Algebraic detailed-balance checks for regrow exchange."""

from __future__ import annotations

import inspect
import math
import random
from dataclasses import dataclass, replace

import pytest
import torch

from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.pathwise_mh import isotropic_gaussian_log_density
from tps_cofolding.evaluation.tps.regrow_exchange import (
    FixedPairSelector,
    FixedShootLevelSelector,
    GuideField,
    attempt_regrow_exchange,
    guided_log_rn,
    prefix_swap_cross_log_weight,
    require_state_independent_selector,
)
from tps_cofolding.evaluation.tps.replica_config import (
    RegrowExchangeConfig,
    ReplicaConfig,
    ReplicaExchangeConfig,
)
from tps_cofolding.evaluation.tps.replica_exchange import (
    ReplicaState,
    _tempering_swap_log_path,
)
from tps_cofolding.physics.tilt import joint_tempering_log_weight_from_stats


def _cv_x(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(-1)[0].reshape(())


def _replica(path: TPSPath, *, score_scale: float, noise_scale: float = 1.0) -> ReplicaState:
    return ReplicaState(
        config=ReplicaConfig(
            kbt=1.0,
            score_scale=score_scale,
            noise_scale=noise_scale,
            tempering_mode="score_tempering" if abs(noise_scale - 1.0) < 1e-12 else "joint_tempering",
        ),
        path=path,
    )


def _gaussian_path(
    *,
    n_steps: int = 4,
    seed: int = 0,
    guide: GuideField | None = None,
    z: torch.Tensor | None = None,
    sigma_max: float = 4.0,
    sigma_min: float = 0.5,
) -> TPSPath:
    rng = torch.Generator().manual_seed(int(seed))
    sigmas = torch.linspace(sigma_max, sigma_min, n_steps + 1)
    x = sigma_max * torch.randn(1, 2, 3, generator=rng)
    frames = [x.clone()]
    eps = []
    for m in range(n_steps):
        q = float(sigmas[m] ** 2 - sigmas[m + 1] ** 2)
        dw = math.sqrt(max(q, 1e-12)) * torch.randn(1, 2, 3, generator=rng)
        g = torch.zeros_like(x)
        if guide is not None and z is not None:
            g = guide.shift(x, z, sigma=float(sigmas[m].item()), sigmas=sigmas)
        x = x + g + dw
        frames.append(x.clone())
        eps.append(dw)
    return TPSPath(
        trajectory=torch.stack(frames, dim=0),
        sigmas=sigmas,
        step_eps=torch.stack(eps, dim=0),
        step_noise_var=torch.tensor(
            [float(sigmas[m] ** 2 - sigmas[m + 1] ** 2) for m in range(n_steps)],
            dtype=torch.float64,
        ),
    )


@dataclass
class GaussianRegrowKernel:
    n_steps: int = 4
    seed: int = 0

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    def generate_path(
        self,
        *,
        batch_size: int = 1,
        score_scale: float = 1.0,
        noise_scale: float = 1.0,
        guide_fn=None,
    ) -> TPSPath:
        del score_scale, noise_scale, guide_fn
        paths = []
        for _ in range(int(batch_size)):
            self.seed += 1
            paths.append(_gaussian_path(n_steps=self.n_steps, seed=self.seed, guide=None))
        if int(batch_size) == 1:
            return paths[0]
        return TPSPath(
            trajectory=torch.cat([p.trajectory for p in paths], dim=1),
            sigmas=paths[0].sigmas,
            step_eps=torch.cat([p.step_eps for p in paths], dim=1),
            step_noise_var=paths[0].step_noise_var,
        )


    def generate_suffix(
        self,
        x_k: torch.Tensor,
        start_step: int,
        *,
        batch_size: int | None = None,
        score_scale: float = 1.0,
        noise_scale: float = 1.0,
        guide_fn=None,
    ) -> TPSPath:
        del batch_size, score_scale, noise_scale, guide_fn
        n = self.n_steps - int(start_step)
        sigmas = torch.linspace(4.0, 0.5, self.n_steps + 1)[int(start_step) :]
        if n <= 0:
            return TPSPath(trajectory=x_k.unsqueeze(0), sigmas=sigmas[:1])
        frames = [x_k]
        x = x_k
        for _ in range(n):
            x = x + 0.01
            frames.append(x.clone())
        return TPSPath(trajectory=torch.stack(frames, dim=0), sigmas=sigmas)


def test_lambda_zero_gives_zero_rn() -> None:
    z = torch.zeros(1, 2, 3)
    path = _gaussian_path(seed=1, guide=GuideField(0.0), z=z)
    assert float(guided_log_rn(path, z, GuideField(0.0), noise_scale=1.0)) == 0.0


def test_guided_log_rn_matches_gaussian_density() -> None:
    z = torch.ones(1, 2, 3)
    guide = GuideField(lambda0=0.4, window=(0.0, 1.0))
    path = _gaussian_path(seed=3, guide=guide, z=z)
    got = float(guided_log_rn(path, z, guide, noise_scale=1.0))
    brute = 0.0
    for m in range(path.n_steps):
        q = float(path.sigmas[m] ** 2 - path.sigmas[m + 1] ** 2)
        if q <= 1e-30:
            continue
        g = guide.shift(path.trajectory[m], z, sigma=float(path.sigmas[m]), sigmas=path.sigmas)
        dw = path.step_eps[m]
        # Λ = log P − log G on the increment, with r = g + dW under the guided map.
        brute += isotropic_gaussian_log_density(dw + g, torch.zeros_like(dw), q)
        brute -= isotropic_gaussian_log_density(dw, torch.zeros_like(dw), q)
    assert got == pytest.approx(brute, rel=1e-6, abs=1e-6)


def test_live_rollout_lambda_matches_offline() -> None:
    z = torch.randn(1, 2, 3)
    guide = GuideField(lambda0=0.25, window=(0.0, 1.0))
    path = _gaussian_path(seed=9, guide=guide, z=z)
    offline = float(guided_log_rn(path, z, guide, noise_scale=1.0))
    live = 0.0
    for m in range(path.n_steps):
        q = float(path.sigmas[m] ** 2 - path.sigmas[m + 1] ** 2)
        g = guide.shift(path.trajectory[m], z, sigma=float(path.sigmas[m]), sigmas=path.sigmas)
        dw = path.step_eps[m]
        live += -(float((dw * g).sum()) + 0.5 * float((g * g).sum())) / q
    assert offline == pytest.approx(live, rel=1e-6, abs=1e-6)


def _forced_guided_pair(*, seed_left: int, seed_right: int, gamma_right: float):
    z_dummy = torch.zeros(1, 2, 3)
    left_path = _gaussian_path(seed=seed_left, guide=GuideField(0.0), z=z_dummy)
    right_path = _gaussian_path(seed=seed_right, guide=GuideField(0.0), z=z_dummy)
    guide = GuideField(lambda0=0.3, window=(0.0, 1.0))
    new_left = _gaussian_path(seed=seed_left + 50, guide=guide, z=right_path.terminal)
    new_right = _gaussian_path(seed=seed_right + 50, guide=guide, z=left_path.terminal)
    return left_path, right_path, new_left, new_right, guide, gamma_right


def test_guided_reverse_ratio_antisymmetric() -> None:
    left_path, right_path, new_left, new_right, guide, _g = _forced_guided_pair(
        seed_left=2, seed_right=7, gamma_right=0.8,
    )
    kernel = GaussianRegrowKernel()
    left = _replica(left_path, score_scale=1.0)
    right = _replica(right_path, score_scale=0.8)
    _, log_fwd, _ = attempt_regrow_exchange(
        left,
        right,
        kernel=kernel,
        mode="guided",
        cv_fn=_cv_x,
        rng=random.Random(0),
        guide_cold=guide,
        guide_hot=guide,
        proposed_left=new_left,
        proposed_right=new_right,
    )
    left_r = _replica(new_left, score_scale=1.0)
    right_r = _replica(new_right, score_scale=0.8)
    _, log_rev, _ = attempt_regrow_exchange(
        left_r,
        right_r,
        kernel=kernel,
        mode="guided",
        cv_fn=_cv_x,
        rng=random.Random(0),
        guide_cold=guide,
        guide_hot=guide,
        proposed_left=left_path,
        proposed_right=right_path,
    )
    assert log_fwd + log_rev == pytest.approx(0.0, abs=1e-6)


def test_sequential_new_terminal_guide_breaks_antisymmetry() -> None:
    left_path, right_path, new_left, new_right, guide, _g = _forced_guided_pair(
        seed_left=4, seed_right=11, gamma_right=0.7,
    )
    _, c = 1.0, 1.0
    z_i = right_path.terminal
    z_j = left_path.terminal
    # Correct forward uses old terminals.
    log_fwd = (
        float(guided_log_rn(new_left, z_i, guide, noise_scale=c))
        - float(guided_log_rn(left_path, new_right.terminal, guide, noise_scale=c))
        + float(guided_log_rn(new_right, z_j, guide, noise_scale=c))
        - float(guided_log_rn(right_path, new_left.terminal, guide, noise_scale=c))
    )
    # Buggy reverse: right side was guided by t(new_left) instead of t(old left).
    log_rev_wrong = (
        float(guided_log_rn(left_path, new_right.terminal, guide, noise_scale=c))
        - float(guided_log_rn(new_left, z_i, guide, noise_scale=c))
        + float(guided_log_rn(right_path, new_left.terminal, guide, noise_scale=c))
        - float(guided_log_rn(new_right, new_left.terminal, guide, noise_scale=c))
    )
    assert abs(log_fwd + log_rev_wrong) > 1e-4


def test_selectors_reject_replica_state_parameter() -> None:
    def bad_k(rng, n_steps, path=None):
        del rng, n_steps, path
        return 1

    with pytest.raises(TypeError, match="replica state"):
        require_state_independent_selector(bad_k, label="shoot-level")
    require_state_independent_selector(FixedShootLevelSelector(0.5).__call__, label="shoot-level")
    require_state_independent_selector(FixedPairSelector(((0, -1),)).__call__, label="pair")
    names = set(inspect.signature(FixedPairSelector.__call__).parameters)
    assert "path" not in names and "replicas" not in names


def test_state_dependent_k_without_storing_k_breaks_antisymmetry() -> None:
    """If k is redrawn from the destination state, the written ratio does not flip."""
    def k_from_terminal(path: TPSPath) -> int:
        return 1 if float(path.terminal.reshape(-1)[0]) > 0.0 else 2

    def stats_path(seed: int, shift: float) -> TPSPath:
        base = _gaussian_path(seed=seed, n_steps=4)
        linear = torch.linspace(0.2, 1.1, 4, dtype=torch.float64) + shift
        quadratic = torch.full((4,), 3.0, dtype=torch.float64)
        return replace(base, step_score_linear=linear, step_score_quadratic=quadratic)

    left_path = stats_path(1, 0.0)
    right_path = stats_path(2, 0.4)
    new_left = stats_path(3, -0.2)
    new_right = stats_path(4, 0.8)
    k_fwd = k_from_terminal(left_path)
    k_rev = k_from_terminal(new_left)
    assert k_fwd != k_rev
    left = _replica(left_path, score_scale=1.0)
    right = _replica(right_path, score_scale=0.7)
    log_fwd = prefix_swap_cross_log_weight(left, right, k_fwd)
    left_r = _replica(new_left, score_scale=1.0)
    right_r = _replica(new_right, score_scale=0.7)
    log_rev = prefix_swap_cross_log_weight(left_r, right_r, k_rev)
    assert abs(log_fwd + log_rev) > 1e-8


def test_prefix_equal_gamma_cross_term_is_zero() -> None:
    path_a = replace(
        _gaussian_path(seed=1),
        step_score_linear=torch.ones(4, dtype=torch.float64),
        step_score_quadratic=torch.full((4,), 2.0, dtype=torch.float64),
    )
    path_b = replace(
        _gaussian_path(seed=2),
        step_score_linear=torch.zeros(4, dtype=torch.float64),
        step_score_quadratic=torch.full((4,), 5.0, dtype=torch.float64),
    )
    left = _replica(path_a, score_scale=0.9)
    right = _replica(path_b, score_scale=0.9)
    assert prefix_swap_cross_log_weight(left, right, 3) == pytest.approx(0.0, abs=1e-12)


def test_prefix_k_equals_l_matches_tempering_swap() -> None:
    def _with_stats(seed: int, lin: float) -> TPSPath:
        p = _gaussian_path(seed=seed)
        return replace(
            p,
            step_score_linear=torch.full((p.n_steps,), lin, dtype=torch.float64),
            step_score_quadratic=torch.full((p.n_steps,), 4.0, dtype=torch.float64),
        )

    left = _replica(_with_stats(1, 0.3), score_scale=1.0)
    right = _replica(_with_stats(2, 1.1), score_scale=0.75)
    k = left.path.n_steps
    got = prefix_swap_cross_log_weight(left, right, k)
    expect = _tempering_swap_log_path(left, right)
    assert got == pytest.approx(expect, abs=1e-9)


def test_prefix_k_l_exchanges_terminals() -> None:
    def _st(p: TPSPath, lin: float) -> TPSPath:
        return replace(
            p,
            step_score_linear=torch.full((p.n_steps,), lin, dtype=torch.float64),
            step_score_quadratic=torch.full((p.n_steps,), 2.0, dtype=torch.float64),
        )

    left_path = _st(_gaussian_path(seed=5), 0.4)
    right_path = _st(_gaussian_path(seed=6), 0.9)
    left = _replica(left_path, score_scale=1.0)
    right = _replica(right_path, score_scale=0.8)
    kernel = GaussianRegrowKernel(n_steps=left_path.n_steps)
    k = left_path.n_steps
    attempt_regrow_exchange(
        left,
        right,
        kernel=kernel,
        mode="prefix_swap",
        cv_fn=_cv_x,
        rng=random.Random(1),
        k=k,
        proposed_left=right_path,
        proposed_right=left_path,
    )
    assert torch.allclose(left.path.terminal, right_path.terminal)
    assert torch.allclose(right.path.terminal, left_path.terminal)


def test_prefix_reverse_ratio_antisymmetric() -> None:
    def _with_stats(seed: int, lin: float) -> TPSPath:
        p = _gaussian_path(seed=seed)
        return replace(
            p,
            step_score_linear=torch.full((p.n_steps,), lin, dtype=torch.float64),
            step_score_quadratic=torch.full((p.n_steps,), 2.5, dtype=torch.float64),
        )

    left_path = _with_stats(1, 0.2)
    right_path = _with_stats(2, 0.9)
    # Reverse uses the same k and the exchanged prefixes (k = L here).
    new_left = right_path
    new_right = left_path
    kernel = GaussianRegrowKernel()
    k = left_path.n_steps
    left = _replica(left_path, score_scale=1.0)
    right = _replica(right_path, score_scale=0.6)
    _, log_fwd, _ = attempt_regrow_exchange(
        left,
        right,
        kernel=kernel,
        mode="prefix_swap",
        cv_fn=_cv_x,
        rng=random.Random(0),
        k=k,
        proposed_left=new_left,
        proposed_right=new_right,
    )
    left_r = _replica(new_left, score_scale=1.0)
    right_r = _replica(new_right, score_scale=0.6)
    _, log_rev, _ = attempt_regrow_exchange(
        left_r,
        right_r,
        kernel=kernel,
        mode="prefix_swap",
        cv_fn=_cv_x,
        rng=random.Random(0),
        k=k,
        proposed_left=left_path,
        proposed_right=right_path,
    )
    assert log_fwd + log_rev == pytest.approx(0.0, abs=1e-6)


def test_regrow_config_parse_and_reject_bad_mode() -> None:
    cfg = ReplicaExchangeConfig.from_dict(
        {
            "mode": "score_tempering",
            "exchange_interval": 1,
            "configs": [
                {"kbt": 2.5, "score_scale": 1.0},
                {"kbt": 2.5, "score_scale": 0.9},
            ],
            "regrow_exchange": {
                "mode": "guided",
                "interval": 1,
                "pairs": [[0, -1]],
                "guide_lambda_cold": 0.05,
                "guide_lambda_hot": 0.0,
                "guide_sigma_window": [0.2, 0.8],
            },
        },
    )
    assert cfg.regrow_exchange is not None
    assert cfg.regrow_exchange.mode == "guided"
    assert cfg.regrow_exchange.guide_lambda_cold == pytest.approx(0.05)
    with pytest.raises(ValueError, match="regrow_exchange.mode"):
        RegrowExchangeConfig.from_dict({"mode": "forward_noise"})


def test_joint_weight_on_prefix_matches_direct_slice() -> None:
    path = replace(
        _gaussian_path(seed=8),
        step_score_linear=torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float64),
        step_score_quadratic=torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float64),
    )
    k = 2
    sliced = joint_tempering_log_weight_from_stats(
        None,
        path.step_score_linear[:k],
        path.step_score_quadratic[:k],
        None,
        score_scale=0.8,
        noise_scale=1.0,
    )
    left = _replica(path, score_scale=0.8)
    assert prefix_swap_cross_log_weight(left, left, k) == pytest.approx(0.0)
    other = _replica(
        replace(
            path,
            step_score_linear=torch.zeros(4, dtype=torch.float64),
            step_score_quadratic=torch.ones(4, dtype=torch.float64),
        ),
        score_scale=1.0,
    )
    cross = prefix_swap_cross_log_weight(other, left, k)
    w_left_at_08 = sliced
    w_other_at_08 = joint_tempering_log_weight_from_stats(
        None,
        other.path.step_score_linear[:k],
        other.path.step_score_quadratic[:k],
        None,
        score_scale=0.8,
        noise_scale=1.0,
    )
    expect = 0.0 + w_left_at_08 - 0.0 - w_other_at_08
    assert cross == pytest.approx(expect, abs=1e-9)

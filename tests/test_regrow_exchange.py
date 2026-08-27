"""Algebraic detailed-balance checks for regrow exchange."""

from __future__ import annotations

import inspect
import math
import random
from dataclasses import dataclass

import pytest
import torch

from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.pathwise_mh import isotropic_gaussian_log_density
from tps_cofolding.evaluation.tps.regrow_exchange import (
    FixedPairSelector,
    GuideField,
    _run_guided_batched,
    attempt_regrow_exchange,
    guided_log_rn,
    regrow_exchange_pairs,
    require_state_independent_selector,
    run_regrow_exchange_pairs,
)
from tps_cofolding.evaluation.tps.replica_config import (
    RegrowExchangeConfig,
    ReplicaConfig,
    ReplicaExchangeConfig,
)
from tps_cofolding.evaluation.tps.replica_exchange import (
    ReplicaState,
    exchange_pair_proposals,
)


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
    def bad_pair(rng, n_replicas, exchange_round, replicas=None):
        del rng, n_replicas, exchange_round, replicas
        return [(0, 1)]

    with pytest.raises(TypeError, match="replica state"):
        require_state_independent_selector(bad_pair, label="pair")
    require_state_independent_selector(FixedPairSelector(((0, -1),)).__call__, label="pair")
    names = set(inspect.signature(FixedPairSelector.__call__).parameters)
    assert "path" not in names and "replicas" not in names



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
                "pair_schedule": "fixed",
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
    for retired in ("prefix_swap", "guided_cold_only"):
        with pytest.raises(ValueError, match="regrow_exchange.mode"):
            RegrowExchangeConfig.from_dict({"mode": retired})


def _make_ladder_replicas(n: int) -> list[ReplicaState]:
    path = _gaussian_path(seed=0)
    return [
        _replica(path, score_scale=1.0 - 0.002 * i)
        for i in range(int(n))
    ]


def test_config_parses_pair_schedule() -> None:
    cfg = RegrowExchangeConfig.from_dict(
        {
            "mode": "guided",
            "interval": 1,
            "pair_schedule": "staggered_neighbor",
            "regrow_pair_batch": 8,
        },
    )
    assert cfg.pair_schedule == "staggered_neighbor"
    assert cfg.regrow_pair_batch == 8
    fixed = RegrowExchangeConfig.from_dict(
        {
            "mode": "guided",
            "pair_schedule": "fixed",
            "pairs": [[0, -1]],
        },
    )
    assert fixed.pairs == ((0, -1),)
    with pytest.raises(ValueError, match="pair_schedule"):
        RegrowExchangeConfig.from_dict({"mode": "guided", "pair_schedule": "bogus"})


def test_staggered_regrow_pair_count() -> None:
    replicas = _make_ladder_replicas(139)
    cfg = RegrowExchangeConfig.from_dict({"mode": "guided", "pair_schedule": "staggered_neighbor"})
    even = regrow_exchange_pairs(replicas, cfg, rng=random.Random(0), exchange_round=0)
    odd = regrow_exchange_pairs(replicas, cfg, rng=random.Random(0), exchange_round=1)
    assert len(even) == 69
    assert len(odd) == 69
    assert even == exchange_pair_proposals(replicas, exchange_round=0, rng=random.Random(0))
    assert odd == exchange_pair_proposals(replicas, exchange_round=1, rng=random.Random(0))


def test_regrow_matches_pt_pairs() -> None:
    replicas = _make_ladder_replicas(20)
    cfg = RegrowExchangeConfig.from_dict({"mode": "guided", "pair_schedule": "staggered_neighbor"})
    rng = random.Random(17)
    for exchange_round in (0, 1, 2):
        pt_pairs = exchange_pair_proposals(replicas, exchange_round=exchange_round, rng=rng)
        regrow_pairs = regrow_exchange_pairs(
            replicas, cfg, rng=rng, exchange_round=exchange_round,
        )
        assert regrow_pairs == pt_pairs


def test_fixed_pair_backward_compat() -> None:
    replicas = _make_ladder_replicas(10)
    cfg = RegrowExchangeConfig.from_dict(
        {
            "mode": "guided",
            "pair_schedule": "fixed",
            "pairs": [[0, -1]],
        },
    )
    pairs = regrow_exchange_pairs(replicas, cfg, rng=random.Random(0), exchange_round=0)
    assert pairs == [(0, 9)]


def test_regrow_batched_chunks() -> None:
    replicas = _make_ladder_replicas(4)
    pairs = [(0, 1), (1, 2), (2, 3), (0, 1), (1, 2), (2, 3), (0, 1), (1, 2), (2, 3), (0, 1)]
    kernel = GaussianRegrowKernel()
    guide = GuideField(lambda0=0.1, window=(0.0, 1.0))
    calls = {"n": 0}
    real_generate = kernel.generate_path

    def counting_generate(**kwargs):
        calls["n"] += 1
        return real_generate(**kwargs)

    kernel.generate_path = counting_generate  # type: ignore[method-assign]
    cfg = RegrowExchangeConfig.from_dict(
        {
            "mode": "guided",
            "pair_schedule": "fixed",
            "pairs": [[0, 1]],
            "regrow_pair_batch": 3,
        },
    )
    diags = _run_guided_batched(
        replicas,
        pairs,
        kernel=kernel,
        guide_cold=guide,
        guide_hot=guide,
        cv_fn=_cv_x,
        rng=random.Random(0),
        explore_bias=None,
        evaluate_fn=None,
        leading_ndim=None,
        aux_cv_names=(),
        import_cv_tol=cfg.import_cv_tol,
        pair_batch=cfg.regrow_pair_batch,
    )
    assert calls["n"] == 4
    assert len(diags) == 10


def test_run_regrow_exchange_pairs_staggered_on_small_ladder() -> None:
    replicas = _make_ladder_replicas(6)
    cfg = RegrowExchangeConfig.from_dict({"mode": "guided", "pair_schedule": "staggered_neighbor"})
    kernel = GaussianRegrowKernel()
    diags = run_regrow_exchange_pairs(
        replicas,
        kernel=kernel,
        cfg=cfg,
        cv_fn=_cv_x,
        rng=random.Random(0),
        exchange_round=0,
    )
    assert len(diags) == 3
    assert {d.pair for d in diags} == {(0, 1), (2, 3), (4, 5)}

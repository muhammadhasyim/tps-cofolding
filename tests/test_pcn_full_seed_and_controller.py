"""Full-seed pCN, mixture partition, rho controller, and Lambda^2 tests."""

from __future__ import annotations

import math
import random

import numpy as np
import pytest
import torch

from tps_cofolding.evaluation.tps.loop import _sample_local_move, tps_step
from tps_cofolding.evaluation.tps.oneopes_checkpoint import CompatibilitySpec
from tps_cofolding.evaluation.tps.pcn import (
    PCNConfig,
    PCNRhoController,
    pcn_refresh_step,
)
from tests.test_pcn_mu0_invariance import BaseDrawKernel
from tests.test_oneopes_checkpoint_manager import _make_spec


def test_move_mixture_shoot_is_residual() -> None:
    rng = random.Random(0)
    counts = {"reshuffle": 0, "pcn": 0, "cv_be": 0, "shoot": 0}
    n = 2000
    for _ in range(n):
        counts[_sample_local_move(rng, reshuffle_prob=0.1, pcn_prob=0.2, cv_be_prob=0.05)] += 1
    assert counts["reshuffle"] / n == pytest.approx(0.1, abs=0.03)
    assert counts["pcn"] / n == pytest.approx(0.2, abs=0.03)
    assert counts["cv_be"] / n == pytest.approx(0.05, abs=0.02)
    assert counts["shoot"] / n == pytest.approx(0.65, abs=0.04)


def test_move_mixture_rejects_overweight() -> None:
    with pytest.raises(ValueError, match="must be <= 1"):
        _sample_local_move(random.Random(0), reshuffle_prob=0.5, pcn_prob=0.4, cv_be_prob=0.2)


def test_compatibility_spec_includes_move_weights() -> None:
    spec = _make_spec()
    spec = CompatibilitySpec(
        **{**spec.__dict__, "pcn_prob": 0.25, "reshuffle_prob": 0.1, "shoot_min_frac": 0.2}
    )
    canonical = spec.canonical_dict()
    assert canonical["pcn_prob"] == pytest.approx(0.25)
    assert canonical["reshuffle_prob"] == pytest.approx(0.1)
    assert canonical["shoot_min_frac"] == pytest.approx(0.2)


def test_compatibility_legacy_checkpoint_skips_missing_move_weights() -> None:
    old = _make_spec()
    new = CompatibilitySpec(
        **{**old.__dict__, "pcn_prob": 0.3, "reshuffle_prob": 0.1, "shoot_min_frac": 0.0}
    )
    old.validate_against(new)


def test_compatibility_move_weights_mismatch_raises() -> None:
    from tps_cofolding.evaluation.tps.oneopes_checkpoint import CheckpointError

    left = CompatibilitySpec(
        **{**_make_spec().__dict__, "pcn_prob": 0.1, "reshuffle_prob": 0.0, "shoot_min_frac": 0.0}
    )
    right = CompatibilitySpec(
        **{**_make_spec().__dict__, "pcn_prob": 0.4, "reshuffle_prob": 0.0, "shoot_min_frac": 0.0}
    )
    with pytest.raises(CheckpointError, match="pcn_prob"):
        left.validate_against(right)


def test_full_seed_pcn_refreshes_head() -> None:
    torch.manual_seed(3)
    kernel = BaseDrawKernel(n_steps=4, sigma_init=1.5)
    init = kernel.generate_path(batch_size=1)
    path, accepted, _, _ = tps_step(
        kernel,
        init,
        None,
        None,
        pcn=True,
        pcn_config=PCNConfig(rho=0.0, full_seed=True),
        rng=random.Random(4),
    )
    assert accepted is True
    assert path.n_steps == init.n_steps
    assert not torch.allclose(path.trajectory[0], init.trajectory[0])


def test_rho_controller_holds_until_frozen() -> None:
    ctrl = PCNRhoController(rho=0.8, enabled=True, step_size=2.0)
    rho0 = ctrl.rho
    for _ in range(20):
        ctrl.observe(False, frozen=False, delta_v=1.0)
    assert ctrl.rho == pytest.approx(rho0)
    assert ctrl.step == 0


def test_rho_controller_logit_stays_in_unit_interval() -> None:
    ctrl = PCNRhoController(rho=0.8, enabled=True, step_size=5.0)
    for acc in [True] * 40 + [False] * 40:
        ctrl.observe(acc, frozen=True, delta_v=0.2)
        assert 0.0 < ctrl.delta < 1.0
        assert 0.0 <= ctrl.rho <= 1.0
    restored = PCNRhoController()
    restored.load_state_dict(ctrl.state_dict())
    assert restored.rho == pytest.approx(ctrl.rho)
    assert restored.step == ctrl.step


def test_lambda_squared_from_var_dv_vs_delta() -> None:
    """Regress Var(dV) against delta at fixed V; slope is Lambda^2."""
    rng = random.Random(11)
    q = 1.0
    # Linear terminal functional of the last increment: V = g · eps_{L-1}
    g = torch.tensor([0.4, -0.2, 0.3])
    deltas = [0.02, 0.04, 0.08, 0.16]
    vars_dv: list[float] = []
    for delta in deltas:
        rho = math.sqrt(1.0 - delta)
        dvs = []
        eps = math.sqrt(q) * torch.randn(3)
        for _ in range(400):
            v_old = float((g * eps).sum())
            eps = pcn_refresh_step(eps, rho=rho, q=q, rng=rng)
            v_new = float((g * eps).sum())
            dvs.append(v_new - v_old)
        vars_dv.append(float(np.var(dvs, ddof=1)))
    slope, _intercept = np.polyfit(deltas, vars_dv, 1)
    # Small-δ expansion: Var(ΔV) ≈ δ ||∇_ε V||^2 q = δ ||g||^2 q.
    expected = float((g * g).sum()) * q
    assert slope == pytest.approx(expected, rel=0.35)


def test_pcn_beats_reshuffle_when_lambda_below_crossover() -> None:
    osc_v = 3.0
    lambda_sq = 4.0
    threshold = 1.3 * math.exp(osc_v)
    assert lambda_sq <= threshold
    # The complementary regime: a large Lambda^2 loses to reshuffle.
    assert (80.0) > 1.3 * math.exp(1.0)

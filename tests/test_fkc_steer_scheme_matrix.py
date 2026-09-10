"""FKC steer coverage across TPS-OPES schemes (λ=0 parity, wrappers, path stats)."""

from __future__ import annotations

import math
import random

import pytest
import torch

from tps_cofolding.evaluation.tps.fkc_steer import resolve_steer_bias
from tps_cofolding.evaluation.tps.loop import tps_step
from tps_cofolding.evaluation.tps.opes_steer_rn import opes_steer_log_rn
from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig
from tps_cofolding.evaluation.tps.replica_exchange import (
    ReplicaState,
    ScaledExploreBias,
    replica_total_bias,
)
from tps_cofolding.evaluation.tps.studies.oneopes import validate_opes_steer_campaign
from tps_cofolding.physics.bias.composite_kernel_expanded import CompositeOpesBias
from tps_cofolding.physics.bias.opes_expanded_score_pt import TorchOPESExpandedScorePT
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.tilt import joint_tempering_log_weight_from_sums

from tests.test_composite_kernel_expanded_loop import (
    _SuffixKernel,
    _cv_fn,
    _score_tempered_path,
)
from tests.test_composite_oneopes_exchange import (
    _cv_fn as _ex_cv_fn,
    _hot_composite,
    _path as _ex_path,
)
from tests.test_opes_steer_tube import _opes_with_kernels, _xyz_mean_cv
from tests.test_tps_loop import _always_reactive


def _plain_kernel() -> TorchOPESBias:
    return TorchOPESBias(
        ndim=2,
        kbt=2.5,
        barrier=50.0,
        biasfactor=10.0,
        pace=1,
        explore=True,
        fixed_sigma=[0.05, 0.02],
        device="cpu",
    )


@pytest.mark.parametrize("wrapper", ["plain", "scaled", "composite"])
def test_lambda_zero_does_not_attach_guide(wrapper: str) -> None:
    kernel = _SuffixKernel(suffix_linear=1.0, suffix_quadratic=2.0)
    current = _score_tempered_path(linear=1.0, quadratic=2.0)
    inner = _plain_kernel()
    if wrapper == "plain":
        bias = inner
    elif wrapper == "scaled":
        bias = ScaledExploreBias(inner=inner, bias_scale=0.4)
    else:
        bias = CompositeOpesBias(
            kernel=inner,
            multithermal=None,
            cv_names=("a", "b"),
            score_scale=0.8,
            noise_scale=1.0,
        )
    tps_step(
        kernel,
        current,
        bias,
        _cv_fn,
        shoot_index=1,
        reactivity_fn=_always_reactive,
        mc_step=1,
        rng=random.Random(0),
        opes_steer_lambda=0.0,
    )
    assert kernel.last_guide_fn is None


def test_cv_tempering_steer_uses_inner_kernel() -> None:
    kernel = _plain_kernel()
    scaled = ScaledExploreBias(inner=kernel, bias_scale=0.25)
    steer, ndim, full = resolve_steer_bias(scaled)
    assert steer is kernel
    assert ndim == 2
    assert full is scaled
    suffix = _SuffixKernel(suffix_linear=1.0, suffix_quadratic=2.0)
    tps_step(
        suffix,
        _score_tempered_path(linear=1.0, quadratic=2.0),
        scaled,
        _cv_fn,
        shoot_index=1,
        reactivity_fn=_always_reactive,
        mc_step=1,
        rng=random.Random(1),
        opes_steer_lambda=0.5,
    )
    assert suffix.last_guide_fn is not None


def test_path_girsanov_unchanged_by_steer_rn() -> None:
    path = _score_tempered_path(linear=2.0, quadratic=4.0, n_steps=3)
    sums_before = path.stat_sums()
    assert sums_before is not None
    log_w_before = float(
        joint_tempering_log_weight_from_sums(
            sums_before, score_scale=0.7, noise_scale=1.1,
        ),
    )
    bias = _opes_with_kernels()
    opes_steer_log_rn(
        path,
        bias,
        _xyz_mean_cv,
        lambda_t=1.0,
        shoot_index=0,
        noise_scale=1.0,
    )
    assert path.stat_sums() == sums_before
    log_w_after = float(
        joint_tempering_log_weight_from_sums(
            path.stat_sums(), score_scale=0.7, noise_scale=1.1,
        ),
    )
    assert log_w_after == pytest.approx(log_w_before)


def test_composite_exchange_bias_is_kernel_plus_multithermal() -> None:
    cold = _hot_composite(score_scale=1.0)
    hot = _hot_composite(score_scale=0.5)
    left_rep = ReplicaState(
        config=ReplicaConfig(kbt=1.0, score_scale=1.0),
        path=_ex_path(linear=1.0, quadratic=2.0, x=0.2),
        cv_committed=torch.tensor([0.2]),
        explore_bias=cold,
    )
    right_rep = ReplicaState(
        config=ReplicaConfig(kbt=1.0, score_scale=0.5),
        path=_ex_path(linear=3.0, quadratic=4.0, x=0.8),
        cv_committed=torch.tensor([0.8]),
        explore_bias=hot,
    )
    v_left = replica_total_bias(
        left_rep, left_rep.path.terminal, cv_fn=_ex_cv_fn, path=left_rep.path,
    )
    v_right = replica_total_bias(
        right_rep, right_rep.path.terminal, cv_fn=_ex_cv_fn, path=right_rep.path,
    )
    assert math.isfinite(float(v_left))
    assert math.isfinite(float(v_right))
    steer_l, _, _ = resolve_steer_bias(cold)
    steer_r, _, _ = resolve_steer_bias(hot)
    assert steer_l is cold.kernel
    assert steer_r is hot.kernel


def test_validate_opes_steer_allows_composite_and_warns_expanded() -> None:
    validate_opes_steer_campaign(
        bias_method="opes_composite",
        opes_steer_lambda=0.5,
        integrator="stochastic_heun",
    )
    validate_opes_steer_campaign(
        bias_method="opes_explore",
        opes_steer_lambda=1.0,
        integrator="stochastic_heun",
    )
    validate_opes_steer_campaign(
        bias_method="opes_expanded_score_pt",
        opes_steer_lambda=0.5,
        integrator="stochastic_heun",
    )
    validate_opes_steer_campaign(
        bias_method="opes_composite",
        opes_steer_lambda=0.0,
        integrator="euler",
    )
    with pytest.raises(ValueError, match="stochastic_heun"):
        validate_opes_steer_campaign(
            bias_method="opes_explore",
            opes_steer_lambda=0.5,
            integrator="euler",
        )


def test_expanded_resolve_stays_path_level() -> None:
    expanded = TorchOPESExpandedScorePT(
        kbt=2.5,
        score_scales=(1.0, 0.8),
        noise_scales=(1.0, 1.0),
        pace=1,
        device="cpu",
    )
    steer, ndim, full = resolve_steer_bias(expanded)
    assert steer is None
    assert ndim is None
    assert full is expanded

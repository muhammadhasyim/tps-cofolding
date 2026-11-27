"""Tests for OPES-Expanded on the score-tempering ladder (TPS-OPES-PT)."""

from __future__ import annotations

import math

import pytest
import torch

from tps_cofolding.enhanced.from_campaign import build_bias
from tps_cofolding.enhanced.composite.expanded_ladder import TorchOPESExpandedScorePT
from tps_cofolding.enhanced.tempering.path_weight import PathStatSums, joint_tempering_log_weight_from_sums

_KBT = 2.4943398


def _sums(eps_quadratic: float, linear: float, quadratic: float, noise_dof: float) -> PathStatSums:
    return PathStatSums(
        eps_quadratic=eps_quadratic,
        linear=linear,
        quadratic=quadratic,
        noise_dof=noise_dof,
    )


def _make_ladder() -> tuple[list[float], list[float]]:
    # gamma descending from 1.0 (base/reference rung, r=0), c fixed at 1.0
    # (pure score tempering), matching the FES-survey ladder convention.
    score_scales = [1.0, 0.97, 0.94, 0.91]
    noise_scales = [1.0, 1.0, 1.0, 1.0]
    return score_scales, noise_scales


def _initialize_bias(
    bias: TorchOPESExpandedScorePT,
    sums_list: list[PathStatSums],
    *,
    pace: int | None = None,
) -> None:
    pace = int(pace if pace is not None else bias.pace)
    bias.observation_steps = len(sums_list)
    step = 0
    if bias.observation_steps != 1:
        step += pace
        bias.update_from_path_sums(_sums(0.0, 0.0, 0.0, 0.0), step)
    for sums in sums_list:
        step += pace
        bias.update_from_path_sums(sums, step)


def test_zero_bias_before_init() -> None:
    score_scales, noise_scales = _make_ladder()
    bias = TorchOPESExpandedScorePT(
        kbt=_KBT,
        score_scales=score_scales,
        noise_scales=noise_scales,
        pace=1,
        device="cpu",
    )
    sums = _sums(3.0, 1.0, 2.0, 30.0)
    assert bias.evaluate_from_sums(sums) == 0.0
    factor = bias.compute_acceptance_factor_from_path_sums(sums, sums)
    assert float(factor.item()) == pytest.approx(1.0)


def test_bias_finite_after_init() -> None:
    score_scales, noise_scales = _make_ladder()
    bias = TorchOPESExpandedScorePT(
        kbt=_KBT,
        score_scales=score_scales,
        noise_scales=noise_scales,
        pace=1,
        observation_steps=5,
        device="cpu",
    )
    rng = torch.Generator().manual_seed(0)
    obs = [
        _sums(
            float(torch.rand(1, generator=rng) * 5.0),
            float(torch.randn(1, generator=rng)),
            float(torch.rand(1, generator=rng) * 3.0),
            30.0,
        )
        for _ in range(5)
    ]
    _initialize_bias(bias, obs)
    assert bias.initialized
    v = bias.evaluate_from_sums(_sums(2.0, 0.5, 1.5, 30.0))
    assert v == pytest.approx(float(v))
    assert math.isfinite(v)


def test_reference_rung_has_zero_expansion_value() -> None:
    """Delta_u_0(S) = -log W_0(S) = 0 identically since rung 0 is (gamma=1, c=1)."""
    score_scales, noise_scales = _make_ladder()
    bias = TorchOPESExpandedScorePT(
        kbt=_KBT,
        score_scales=score_scales,
        noise_scales=noise_scales,
        pace=1,
        device="cpu",
    )
    sums = _sums(4.0, -1.0, 2.5, 30.0)
    ecv = bias._ecv_row(sums)
    assert float(ecv[0].item()) == pytest.approx(0.0)


def test_ecv_matches_tilt_log_weight() -> None:
    """Delta_u_r(S) = -log W_r(S) using the same primitive as path reweighting."""
    score_scales, noise_scales = _make_ladder()
    bias = TorchOPESExpandedScorePT(
        kbt=_KBT,
        score_scales=score_scales,
        noise_scales=noise_scales,
        pace=1,
        device="cpu",
    )
    sums = _sums(4.0, -1.2, 2.5, 30.0)
    ecv = bias._ecv_row(sums)
    for r, (gamma, c) in enumerate(zip(score_scales, noise_scales, strict=True)):
        log_w = joint_tempering_log_weight_from_sums(sums, score_scale=gamma, noise_scale=c)
        assert float(ecv[r].item()) == pytest.approx(-log_w, abs=1e-9)


def test_acceptance_factor_deterministic() -> None:
    score_scales, noise_scales = _make_ladder()
    bias = TorchOPESExpandedScorePT(
        kbt=2.0,
        score_scales=score_scales,
        noise_scales=noise_scales,
        pace=5,
        observation_steps=3,
        device="cpu",
    )
    obs = [_sums(1.0, 0.2, 0.5, 30.0), _sums(1.5, -0.3, 0.6, 30.0), _sums(2.0, 0.1, 0.4, 30.0)]
    _initialize_bias(bias, obs, pace=5)
    s_old = _sums(1.2, 0.0, 0.5, 30.0)
    s_new = _sums(1.8, 0.4, 0.7, 30.0)
    f1 = bias.compute_acceptance_factor_from_path_sums(s_old, s_new)
    f2 = bias.compute_acceptance_factor_from_path_sums(s_old, s_new)
    assert float(f1.item()) == pytest.approx(float(f2.item()))


def test_batch_acceptance_factor_zero_before_init() -> None:
    """Pre-init, the batched path matches the scalar path: v == 0 everywhere."""
    score_scales, noise_scales = _make_ladder()
    bias = TorchOPESExpandedScorePT(
        kbt=_KBT,
        score_scales=score_scales,
        noise_scales=noise_scales,
        pace=1,
        device="cpu",
    )
    sums_old = [_sums(1.0, 0.1, 0.4, 30.0), _sums(2.0, -0.2, 0.6, 30.0)]
    sums_new = [_sums(1.5, 0.3, 0.5, 30.0), _sums(2.5, 0.1, 0.7, 30.0)]
    factors = bias.compute_acceptance_factor_from_path_sums_batch(sums_old, sums_new)
    assert factors.shape == (2,)
    assert torch.allclose(factors, torch.ones(2, dtype=factors.dtype))


def test_batch_acceptance_factor_matches_scalar_calls() -> None:
    """The batched path must be numerically identical to N scalar calls."""
    score_scales, noise_scales = _make_ladder()
    bias = TorchOPESExpandedScorePT(
        kbt=_KBT,
        score_scales=score_scales,
        noise_scales=noise_scales,
        pace=1,
        observation_steps=4,
        device="cpu",
    )
    obs = [
        _sums(1.0, 0.2, 0.5, 30.0),
        _sums(1.5, -0.3, 0.6, 30.0),
        _sums(2.0, 0.1, 0.4, 30.0),
        _sums(2.5, 0.4, 0.9, 30.0),
    ]
    _initialize_bias(bias, obs)

    sums_old = [_sums(1.2, 0.0, 0.5, 30.0), _sums(0.8, 0.2, 0.3, 30.0), _sums(3.0, -0.5, 1.1, 30.0)]
    sums_new = [_sums(1.8, 0.4, 0.7, 30.0), _sums(1.1, -0.1, 0.4, 30.0), _sums(2.2, 0.6, 0.8, 30.0)]

    batch_factors = bias.compute_acceptance_factor_from_path_sums_batch(sums_old, sums_new)
    scalar_factors = torch.stack(
        [
            bias.compute_acceptance_factor_from_path_sums(s_old, s_new).reshape(())
            for s_old, s_new in zip(sums_old, sums_new, strict=True)
        ],
    )
    assert torch.allclose(batch_factors, scalar_factors, atol=1e-12)


def test_batch_acceptance_factor_rejects_mismatched_lengths() -> None:
    score_scales, noise_scales = _make_ladder()
    bias = TorchOPESExpandedScorePT(
        kbt=_KBT,
        score_scales=score_scales,
        noise_scales=noise_scales,
        device="cpu",
    )
    with pytest.raises(ValueError, match="length"):
        bias.compute_acceptance_factor_from_path_sums_batch(
            [_sums(1.0, 0.0, 0.5, 30.0)],
            [_sums(1.0, 0.0, 0.5, 30.0), _sums(2.0, 0.0, 0.6, 30.0)],
        )


def test_evaluate_from_sums_batch_matches_scalar_calls() -> None:
    score_scales, noise_scales = _make_ladder()
    bias = TorchOPESExpandedScorePT(
        kbt=_KBT,
        score_scales=score_scales,
        noise_scales=noise_scales,
        pace=1,
        observation_steps=3,
        device="cpu",
    )
    obs = [_sums(1.0, 0.1, 0.4, 30.0), _sums(1.4, -0.2, 0.6, 30.0), _sums(1.8, 0.3, 0.5, 30.0)]
    _initialize_bias(bias, obs)

    sums_batch = [_sums(2.0, 0.5, 0.7, 30.0), _sums(2.4, -0.4, 0.9, 30.0)]
    batch_v = bias.evaluate_from_sums_batch(sums_batch)
    scalar_v = torch.tensor([bias.evaluate_from_sums(s) for s in sums_batch], dtype=batch_v.dtype)
    assert torch.allclose(batch_v, scalar_v, atol=1e-12)


def test_first_update_skipped_when_obs_gt_one() -> None:
    score_scales, noise_scales = _make_ladder()
    bias = TorchOPESExpandedScorePT(
        kbt=2.0,
        score_scales=score_scales,
        noise_scales=noise_scales,
        pace=1,
        observation_steps=3,
        device="cpu",
    )
    bias.update_from_path_sums(_sums(1.0, 0.0, 0.5, 30.0), 1)
    assert not bias.initialized
    assert bias._obs_counter == 0


def test_delta_f_moves_from_zero_as_observations_accumulate() -> None:
    score_scales, noise_scales = _make_ladder()
    bias = TorchOPESExpandedScorePT(
        kbt=_KBT,
        score_scales=score_scales,
        noise_scales=noise_scales,
        pace=1,
        observation_steps=1,
        device="cpu",
    )
    bias.update_from_path_sums(_sums(3.0, 1.5, 2.0, 30.0), 1)
    assert bias.initialized
    delta_f_after_init = bias.delta_f.clone()
    for step, sums in enumerate(
        [
            _sums(2.5, -0.8, 1.6, 30.0),
            _sums(1.9, 0.3, 1.1, 30.0),
            _sums(2.2, 1.1, 1.9, 30.0),
        ],
        start=2,
    ):
        bias.update_from_path_sums(sums, step)
    assert not torch.allclose(bias.delta_f, delta_f_after_init)
    assert torch.isfinite(bias.delta_f).all()


def test_update_batch_matches_sequential_updates() -> None:
    """A batch of B simultaneous observations is equivalent to B sequential ticks."""
    score_scales, noise_scales = _make_ladder()
    obs = [_sums(1.0, 0.1, 0.4, 30.0), _sums(1.4, -0.2, 0.6, 30.0), _sums(1.8, 0.3, 0.5, 30.0)]

    bias_seq = TorchOPESExpandedScorePT(
        kbt=_KBT,
        score_scales=score_scales,
        noise_scales=noise_scales,
        pace=1,
        observation_steps=3,
        device="cpu",
    )
    _initialize_bias(bias_seq, obs)
    post_init = [_sums(2.0, 0.5, 0.7, 30.0), _sums(2.4, -0.4, 0.9, 30.0)]
    for step, sums in enumerate(post_init, start=5):
        bias_seq.update_from_path_sums(sums, step)

    bias_batch = TorchOPESExpandedScorePT(
        kbt=_KBT,
        score_scales=score_scales,
        noise_scales=noise_scales,
        pace=1,
        observation_steps=3,
        device="cpu",
    )
    _initialize_bias(bias_batch, obs)
    bias_batch.update_batch_from_path_sums(post_init, 5)

    assert torch.allclose(bias_seq.delta_f, bias_batch.delta_f, atol=1e-10)
    assert bias_seq.counter == bias_batch.counter


def test_reject_score_scale_noise_scale_length_mismatch() -> None:
    with pytest.raises(ValueError, match="same length"):
        TorchOPESExpandedScorePT(
            kbt=_KBT,
            score_scales=[1.0, 0.9],
            noise_scales=[1.0],
            device="cpu",
        )


def test_reject_ladder_without_reference_rung() -> None:
    with pytest.raises(ValueError, match="reference replica"):
        TorchOPESExpandedScorePT(
            kbt=_KBT,
            score_scales=[0.97, 0.94],
            noise_scales=[1.0, 1.0],
            device="cpu",
        )


def test_state_dict_roundtrip() -> None:
    score_scales, noise_scales = _make_ladder()
    bias = TorchOPESExpandedScorePT(
        kbt=_KBT,
        score_scales=score_scales,
        noise_scales=noise_scales,
        pace=2,
        observation_steps=2,
        device="cpu",
    )
    _initialize_bias(bias, [_sums(1.0, 0.2, 0.5, 30.0), _sums(1.6, -0.1, 0.7, 30.0)], pace=2)
    bias.update_from_path_sums(_sums(2.0, 0.3, 0.6, 30.0), 6)

    restored = TorchOPESExpandedScorePT.from_state_dict(bias.state_dict(), device="cpu")
    assert restored.initialized
    assert torch.allclose(restored.delta_f, bias.delta_f)
    assert restored.rct == pytest.approx(bias.rct)
    assert restored.counter == bias.counter
    sums = _sums(1.7, 0.4, 0.6, 30.0)
    assert restored.evaluate_from_sums(sums) == pytest.approx(bias.evaluate_from_sums(sums))


def test_factory_builds_torch_opes_expanded_score_pt() -> None:
    score_scales, noise_scales = _make_ladder()
    bias = build_bias(
        (),
        engine="torch",
        method="opes_expanded_score_pt",
        kbt=_KBT,
        pace=2,
        params={
            "score_scales": score_scales,
            "noise_scales": noise_scales,
            "observation_steps": 50,
        },
        device="cpu",
    )
    assert isinstance(bias, TorchOPESExpandedScorePT)
    assert bias.pace == 2
    assert bias.observation_steps == 50
    assert bias.n_lambdas == len(score_scales)


def test_factory_requires_ladder_params() -> None:
    with pytest.raises(ValueError, match="score_scales"):
        build_bias(
            (),
            engine="torch",
            method="opes_expanded_score_pt",
            kbt=_KBT,
            params={},
            device="cpu",
        )

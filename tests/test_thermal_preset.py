"""``preset: thermal``: the rung knob is a temperature factor.

``beta_scale`` means ``T = T0 / beta_scale``. It is turned into the internal
drift multiplier the samplers and weights already use when the YAML is
parsed, so nothing downstream can sample at one shift and reweight at another.
"""

from __future__ import annotations

import math

import pytest

from tps_cofolding.evaluation.tps.oneopes_checkpoint import (
    _deserialize_replica_config,
    _serialize_replica_config,
)
from tps_cofolding.evaluation.tps.replica_config import (
    ReplicaExchangeConfig,
    resolved_replica_ladder,
    validate_joint_tempering_config,
    validate_mw_config,
    validate_score_tempering_config,
)
from tps_cofolding.evaluation.tps.tempering_theory import (
    beta_from_drift_multiplier,
    continuum_temperature,
)
from tps_cofolding.physics.tilt import drift_shift_scale

KBT = 2.4943398


def _ladder(*rungs: dict, **block) -> ReplicaExchangeConfig:
    return ReplicaExchangeConfig.from_dict(
        {"preset": "thermal", "configs": [{"kbt": KBT, **r} for r in rungs], **block},
    )


def test_beta_scale_becomes_the_internal_drift_multiplier() -> None:
    cfg = _ladder({}, {"beta_scale": 0.7})
    base, hot = cfg.replicas
    assert (base.score_scale, base.noise_scale, base.beta_scale) == (1.0, 1.0, 1.0)
    assert hot.score_scale == pytest.approx(0.85)
    assert hot.noise_scale == 1.0
    assert hot.beta_scale == 0.7
    assert hot.tempering_params == pytest.approx((0.85, 1.0))


def test_a_thermal_rung_reads_one_over_beta() -> None:
    hot = _ladder({}, {"beta_scale": 0.7}).replicas[1]
    gamma, c = hot.tempering_params
    shift = drift_shift_scale(score_scale=gamma, noise_scale=c)
    assert continuum_temperature(shift, c) == pytest.approx(1.0 / 0.7)
    assert beta_from_drift_multiplier(hot.score_scale) == pytest.approx(0.7)


def test_thermal_rungs_at_fixed_variance_run_as_the_score_preset() -> None:
    cfg = _ladder({}, {"beta_scale": 0.7})
    assert cfg.preset == "score"
    assert cfg.parametrization == "thermal"
    assert all(rep.tempering_mode == "score" for rep in cfg.replicas)
    validate_score_tempering_config(cfg)


def test_thermal_rungs_with_scaled_noise_run_as_the_joint_preset() -> None:
    c = 1.1
    cfg = _ladder({}, {"beta_scale": 0.7, "noise_scale": c})
    hot = cfg.replicas[1]
    assert cfg.preset == "joint"
    assert hot.tempering_mode == "joint"
    assert hot.score_scale == pytest.approx((1 + c * c * 0.7) / (2 * c * c))
    gamma, noise = hot.tempering_params
    shift = drift_shift_scale(score_scale=gamma, noise_scale=noise)
    assert continuum_temperature(shift, noise) == pytest.approx(1.0 / 0.7)
    validate_joint_tempering_config(cfg)


def test_the_noise_preset_is_the_shift_free_thermal_rung() -> None:
    beta = 0.8
    hot = _ladder({}, {"beta_scale": beta, "noise_scale": 1 / math.sqrt(beta)}).replicas[1]
    gamma, c = hot.tempering_params
    assert drift_shift_scale(score_scale=gamma, noise_scale=c) == pytest.approx(0.0, abs=1e-12)


def test_multiple_walker_layout_keeps_the_thermal_rungs() -> None:
    cfg = _ladder({"n_walkers": 4}, {"beta_scale": 0.9}, {"beta_scale": 0.8}, mode="mw")
    assert cfg.is_mw
    assert [r.score_scale for r in cfg.replicas] == pytest.approx([1.0, 0.95, 0.9])
    validate_mw_config(cfg)


def test_cooling_rungs_are_allowed() -> None:
    cold = _ladder({}, {"beta_scale": 1.25}).replicas[1]
    assert cold.score_scale == pytest.approx(1.125)


@pytest.mark.parametrize(
    ("block", "message"),
    [
        (
            {"preset": "thermal", "configs": [{"kbt": KBT}, {"kbt": KBT, "score_scale": 0.9}]},
            "score_scale",
        ),
        (
            {
                "preset": "thermal",
                "configs": [{"kbt": KBT}, {"kbt": KBT, "beta_scale": 0.7, "score_scale": 0.85}],
            },
            "score_scale",
        ),
        (
            {"preset": "score", "configs": [{"kbt": KBT}, {"kbt": KBT, "beta_scale": 0.7}]},
            "beta_scale",
        ),
        (
            {"mode": "mw", "configs": [{"kbt": KBT}, {"kbt": KBT, "beta_scale": 0.7}]},
            "beta_scale",
        ),
        (
            {"preset": "thermal", "configs": [{"kbt": KBT}, {"kbt": KBT, "beta_scale": 0.0}]},
            "beta",
        ),
    ],
)
def test_ambiguous_or_invalid_knobs_are_rejected(block: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ReplicaExchangeConfig.from_dict(block)


def test_legacy_presets_parse_exactly_as_before() -> None:
    cfg = ReplicaExchangeConfig.from_dict(
        {"preset": "score", "configs": [{"kbt": KBT}, {"kbt": KBT, "score_scale": 0.85}]},
    )
    assert cfg.parametrization == "legacy"
    assert cfg.preset == "score"
    assert cfg.replicas[1].score_scale == 0.85
    assert cfg.replicas[1].beta_scale is None


def test_resolved_ladder_records_both_readings_of_a_rung() -> None:
    thermal = resolved_replica_ladder(_ladder({}, {"beta_scale": 0.7}).replicas)
    assert thermal[1]["gamma"] == pytest.approx(0.85)
    assert thermal[1]["beta_scale"] == pytest.approx(0.7)
    assert thermal[0]["beta_scale"] == pytest.approx(1.0)
    legacy = resolved_replica_ladder(
        ReplicaExchangeConfig.from_dict(
            {"preset": "score", "configs": [{"kbt": KBT}, {"kbt": KBT, "score_scale": 0.85}]},
        ).replicas,
    )
    assert legacy[1]["gamma"] == pytest.approx(0.85)
    assert legacy[1]["beta_scale"] is None


def test_checkpoint_keeps_the_temperature_factor_of_a_rung() -> None:
    hot = _ladder({}, {"beta_scale": 0.7}).replicas[1]
    restored = _deserialize_replica_config(_serialize_replica_config(hot))
    assert restored.beta_scale == 0.7
    assert restored.score_scale == pytest.approx(0.85)
    assert restored.tempering_mode == "score"

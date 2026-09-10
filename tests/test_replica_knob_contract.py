"""Paper replica knobs: (γ, c, a_i, n_i) plus flatten family, not named modes."""

from __future__ import annotations

import math

import pytest

from tps_cofolding.evaluation.tps.replica_config import (
    ReplicaConfig,
    ReplicaExchangeConfig,
    normalize_tempering_preset,
    replica_configs_from_campaign,
    resolve_tempering_params,
)
from tps_cofolding.evaluation.tps.studies.oneopes import DEFAULT_INTEGRATOR


def _rung(**kwargs: object) -> dict[str, object]:
    row: dict[str, object] = {"kbt": 1.0}
    row.update(kwargs)
    return row


def test_normalize_presets_and_aliases() -> None:
    assert normalize_tempering_preset("score") == "score"
    assert normalize_tempering_preset("score_tempering") == "score"
    assert normalize_tempering_preset("noise") == "noise"
    assert normalize_tempering_preset("noise_tempering_edm") == "noise"
    assert normalize_tempering_preset("joint") == "joint"
    assert normalize_tempering_preset("joint_tempering") == "joint"
    assert normalize_tempering_preset("mw") is None
    assert normalize_tempering_preset("cv_tempering") is None
    assert normalize_tempering_preset(None) is None


@pytest.mark.parametrize("name", ["fdt_tempering", "cv_umbrella"])
def test_removed_modes_are_rejected(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        normalize_tempering_preset(name)


def test_score_preset_is_gamma_c_one() -> None:
    cfg = ReplicaConfig(kbt=1.0, score_scale=0.8, noise_scale=1.4)
    assert resolve_tempering_params(cfg, mode="score") == (0.8, 1.0)
    assert resolve_tempering_params(cfg, mode="score_tempering") == (0.8, 1.0)


def test_noise_preset_is_zero_drift_shift() -> None:
    cfg = ReplicaConfig(kbt=1.0, noise_scale=1.2)
    gamma, c = resolve_tempering_params(cfg, mode="noise")
    assert c == pytest.approx(1.2)
    assert gamma == pytest.approx(1.0 / (1.2 * 1.2))


def test_joint_preset_reads_both_knobs() -> None:
    cfg = ReplicaConfig(kbt=1.0, score_scale=0.9, noise_scale=1.1)
    assert resolve_tempering_params(cfg, mode="joint") == (0.9, 1.1)
    assert resolve_tempering_params(cfg, mode="joint_tempering") == (0.9, 1.1)


def test_parser_accepts_preset_and_n_walkers_without_mw_mode() -> None:
    block = {
        "preset": "score",
        "bias_sharing": "global",
        "exchange_interval": 1,
        "configs": [
            _rung(score_scale=1.0, n_walkers=4),
            _rung(score_scale=0.9, n_walkers=1),
        ],
    }
    cfg = ReplicaExchangeConfig.from_dict(block)
    assert cfg.preset == "score"
    assert cfg.bias_sharing == "global"
    assert cfg.n_slots == 5
    assert cfg.has_multi_walkers
    assert cfg.replicas[0].n_walkers == 4


def test_old_mode_alias_sets_preset() -> None:
    cfg = replica_configs_from_campaign(
        {
            "replicas": {
                "mode": "score_tempering",
                "configs": [_rung(score_scale=1.0), _rung(score_scale=0.85)],
            }
        }
    )
    assert cfg.preset == "score"


def test_fdt_campaign_is_rejected() -> None:
    with pytest.raises(ValueError, match="noise"):
        ReplicaExchangeConfig.from_dict(
            {
                "mode": "fdt_tempering",
                "configs": [_rung(temperature_scale=1.0), _rung(temperature_scale=2.0)],
            }
        )


def test_cv_umbrella_campaign_is_rejected() -> None:
    with pytest.raises(ValueError, match="cv_umbrella"):
        ReplicaExchangeConfig.from_dict(
            {
                "mode": "cv_umbrella",
                "configs": [
                    _rung(umbrella_center=0.0, umbrella_kappa=10.0),
                    _rung(umbrella_center=1.0, umbrella_kappa=10.0),
                ],
            }
        )


def test_default_integrator_is_stochastic_heun() -> None:
    assert DEFAULT_INTEGRATOR == "stochastic_heun"


def test_bias_method_composite_alias() -> None:
    from tps_cofolding.physics.bias.factory import BiasConfig

    cfg = BiasConfig.from_dict({"method": "opes_composite_score_pt", "cvs": ["s"]})
    assert cfg.method == "opes_composite"


def test_score_drift_shift_from_paper_m() -> None:
    from tps_cofolding.physics.tilt import drift_shift_scale

    gamma, c = resolve_tempering_params(
        ReplicaConfig(kbt=1.0, score_scale=0.7), mode="score"
    )
    assert drift_shift_scale(score_scale=gamma, noise_scale=c) == pytest.approx(0.7 - 1.0)
    gamma_n, c_n = resolve_tempering_params(
        ReplicaConfig(kbt=1.0, noise_scale=math.sqrt(2.0)), mode="noise"
    )
    assert drift_shift_scale(score_scale=gamma_n, noise_scale=c_n) == pytest.approx(0.0)

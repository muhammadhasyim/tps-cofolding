"""Campaign validation for the unbiased arm (``bias.method: none``).

The unbiased arm of the five-method ablation is produced by taking a biased
campaign YAML and switching ``bias.method`` to ``none``. That is exactly the
edit that leaves composite/expanded machinery behind in ``bias.params``, and a
run that silently ignores it would be filed in the ablation table under the
wrong method. These tests pin the failure.
"""

from __future__ import annotations

import logging

import pytest

from tps_cofolding.evaluation.tps.replica_config import replica_configs_from_campaign
from tps_cofolding.evaluation.tps.studies.oneopes import validate_no_bias_campaign

KBT = 2.5


def _ladder(gammas: tuple[float, ...], *, n_walkers: int = 1):
    """MW replica config with one rung per ``gamma``."""
    return replica_configs_from_campaign(
        {
            "replicas": {
                "mode": "mw",
                "exchange_interval": 1,
                "bias_sharing": "global",
                "configs": [
                    {"kbt": KBT, "score_scale": g, "n_walkers": n_walkers}
                    for g in gammas
                ],
            },
        },
    )


def test_a_single_untempered_rung_is_accepted() -> None:
    """The shape the ablation's IID arm actually has: one rung, 148 walkers."""
    validate_no_bias_campaign(
        _ladder((1.0,), n_walkers=148), bias_method="none", bias_params={},
    )


def test_a_biased_method_is_not_checked() -> None:
    """The validator is a no-op for every other method, params and all."""
    validate_no_bias_campaign(
        _ladder((1.0, 0.9)),
        bias_method="opes_composite",
        bias_params={"kernel_method": "opes_explore"},
    )


@pytest.mark.parametrize(
    "param",
    [
        "score_scales",
        "noise_scales",
        "kernel_method",
        "multithermal_temp_max",
        "multithermal_start_replica",
    ],
)
def test_composite_and_expanded_params_are_rejected(param: str) -> None:
    """Left-over composite/expanded knobs mean the method switch was incomplete."""
    with pytest.raises(ValueError, match="bias.method: none"):
        validate_no_bias_campaign(
            _ladder((1.0,), n_walkers=148),
            bias_method="none",
            bias_params={param: [1.0] if param.endswith("scales") else 1.0},
        )


def test_the_rejection_names_the_offending_parameter() -> None:
    """So the fix is obvious from the message alone."""
    with pytest.raises(ValueError, match="kernel_method"):
        validate_no_bias_campaign(
            _ladder((1.0,)),
            bias_method="none",
            bias_params={"kernel_method": "opes_explore"},
        )


def test_a_tempered_ladder_warns_rather_than_raising(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Unbiased path parallel tempering is a real sampler, just not this arm.

    Every rung regenerates independently under ``none``, so the ladder and its
    exchange sweep buy nothing -- but the result is still correctly distributed,
    so this is a waste to flag, not an error to refuse.
    """
    with caplog.at_level(logging.WARNING):
        validate_no_bias_campaign(
            _ladder((1.0, 0.9, 0.8)), bias_method="none", bias_params={},
        )
    assert any("bias.method: none" in r.message for r in caplog.records)


def test_a_single_rung_does_not_warn(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        validate_no_bias_campaign(
            _ladder((1.0,), n_walkers=148), bias_method="none", bias_params={},
        )
    assert not [r for r in caplog.records if "bias.method: none" in r.message]


def test_repeated_rungs_at_gamma_one_do_not_warn(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Several rungs all at gamma=1 are replicas, not a tempering ladder."""
    with caplog.at_level(logging.WARNING):
        validate_no_bias_campaign(
            _ladder((1.0, 1.0, 1.0)), bias_method="none", bias_params={},
        )
    assert not [r for r in caplog.records if "bias.method: none" in r.message]

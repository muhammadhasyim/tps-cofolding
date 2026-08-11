"""The resolved ladder is not recoverable from the YAML knobs alone.

``fdt_tempering`` and ``noise_tempering_edm`` each drive both ``gamma`` and
``c`` from a single knob, so ``score_scale`` as written in the config is not
the ``gamma`` that was sampled. Analysis code that reads ``score_scale``
directly silently reweights against the wrong rung, which is why the resolved
pair is recorded alongside the samples.
"""

from __future__ import annotations

import math

import pytest

from tps_cofolding.evaluation.tps.replica_config import (
    ReplicaConfig,
    resolved_replica_ladder,
)


def test_fdt_ladder_reports_the_sampled_pair_not_the_yaml_knob() -> None:
    rungs = [
        ReplicaConfig(kbt=1.0, temperature_scale=1.0),
        ReplicaConfig(kbt=1.0, temperature_scale=1.44),
    ]
    ladder = resolved_replica_ladder(rungs, mode="fdt_tempering")

    assert [r["replica_idx"] for r in ladder] == [0, 1]
    assert ladder[0]["gamma"] == pytest.approx(1.0)
    assert ladder[0]["c"] == pytest.approx(1.0)
    assert ladder[1]["gamma"] == pytest.approx(1.0 / 1.44)
    assert ladder[1]["c"] == pytest.approx(1.2)
    # score_scale stays at its default while gamma moves: the point of the test.
    assert all(r.score_scale == 1.0 for r in rungs)


def test_noise_tempering_resolves_gamma_to_one_over_c_squared() -> None:
    ladder = resolved_replica_ladder(
        [ReplicaConfig(kbt=1.0, noise_scale=1.05)], mode="noise_tempering_edm",
    )
    assert ladder[0]["gamma"] == pytest.approx(1.0 / 1.05**2)
    assert ladder[0]["c"] == pytest.approx(1.05)


def test_score_tempering_keeps_variance_fixed() -> None:
    ladder = resolved_replica_ladder(
        [ReplicaConfig(kbt=1.0, score_scale=0.85)], mode="score_tempering",
    )
    assert ladder[0]["gamma"] == pytest.approx(0.85)
    assert ladder[0]["c"] == 1.0


def test_bias_scale_and_kbt_ride_along() -> None:
    """A rung's bias multiplier is part of its target, so it belongs here."""
    ladder = resolved_replica_ladder(
        [ReplicaConfig(kbt=2.5, bias_scale=0.4, score_scale=0.9)],
        mode="score_tempering",
    )
    assert ladder[0]["bias_scale"] == pytest.approx(0.4)
    assert ladder[0]["kbt"] == pytest.approx(2.5)


def test_mode_defaults_to_each_rung_stamp() -> None:
    rung = ReplicaConfig(kbt=1.0, temperature_scale=4.0, tempering_mode="fdt_tempering")
    ladder = resolved_replica_ladder([rung])
    assert ladder[0]["c"] == pytest.approx(2.0)


def test_ladder_entries_are_json_ready() -> None:
    ladder = resolved_replica_ladder(
        [ReplicaConfig(kbt=1.0, temperature_scale=2.0)], mode="fdt_tempering",
    )
    entry = ladder[0]
    assert isinstance(entry["replica_idx"], int)
    assert all(
        isinstance(entry[key], float) and math.isfinite(entry[key])
        for key in ("gamma", "c", "bias_scale", "kbt")
    )


def test_empty_ladder_is_empty() -> None:
    assert resolved_replica_ladder([], mode="fdt_tempering") == []

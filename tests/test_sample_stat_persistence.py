"""Sufficient statistics must survive checkpoint and CV-dump round trips.

A multi-state estimator can only rescore a sample at a rung other than the one
that produced it if ``(E, L, Q, D)`` reach the analysis stage. Everything here
guards that pipe, and guards that older checkpoints without the fields still
load.
"""

from __future__ import annotations

import json

import pytest

from tps_cofolding.evaluation.tps.oneopes_checkpoint import (
    OneOPESProgress,
    OneOPESRunState,
    pack_run_state_payload,
    unpack_run_state_payload,
)
from tps_cofolding.evaluation.tps.oneopes_fes import (
    PATH_STAT_FIELDS,
    Replica0Sample,
    ReplicaCVSample,
    filter_replica_samples,
)
from tps_cofolding.physics.tilt import (
    PathStatSums,
    joint_tempering_log_weight_from_sums,
)

STATS = {
    "path_eps_quadratic": 312.5,
    "path_score_linear": -4.25,
    "path_score_quadratic": 17.75,
    "path_noise_dof": 480.0,
}


def _replica_row(**overrides: object) -> ReplicaCVSample:
    kwargs = {
        "replica_idx": 2,
        "mc_step": 40,
        "cv": (1.5, -0.5),
        "explore_bias_kbt": 0.75,
        "log_path_weight": -1.25,
        **STATS,
    }
    kwargs.update(overrides)
    return ReplicaCVSample(**kwargs)  # type: ignore[arg-type]


def test_row_exposes_stat_sums() -> None:
    sums = _replica_row().stat_sums
    assert sums == PathStatSums(
        eps_quadratic=312.5, linear=-4.25, quadratic=17.75, noise_dof=480.0,
    )


def test_row_without_stats_reports_none() -> None:
    row = ReplicaCVSample(replica_idx=0, mc_step=1, cv=(0.0,), explore_bias_kbt=0.0)
    assert row.stat_sums is None


def test_partial_stats_still_serve_the_fixed_variance_ladder() -> None:
    """Score-tempering runs record only ``(L, Q)``; that is enough at ``c = 1``."""
    row = ReplicaCVSample(
        replica_idx=0,
        mc_step=1,
        cv=(0.0,),
        explore_bias_kbt=0.0,
        path_score_linear=-4.25,
        path_score_quadratic=17.75,
    )
    sums = row.stat_sums
    assert sums is not None
    assert sums.eps_quadratic == 0.0
    assert joint_tempering_log_weight_from_sums(sums, score_scale=0.8) != 0.0


def test_replica0_sample_promotes_its_stats() -> None:
    promoted = filter_replica_samples(
        [
            Replica0Sample(
                mc_step=7, cv=(0.25,), explore_bias_kbt=1.0, **STATS,  # type: ignore[arg-type]
            ),
        ],
    )
    assert len(promoted) == 1
    assert promoted[0].stat_sums == _replica_row().stat_sums


def test_dict_rows_parse_stats() -> None:
    row = {
        "replica_idx": 1,
        "mc_step": 3,
        "cv": [0.5],
        "explore_bias_kbt": 0.1,
        **STATS,
    }
    parsed = filter_replica_samples([row])[0]
    for name, value in STATS.items():
        assert getattr(parsed, name) == pytest.approx(value)


def test_dict_rows_without_stats_stay_loadable() -> None:
    """Old CV dumps predate these fields and must not start raising."""
    parsed = filter_replica_samples(
        [{"replica_idx": 0, "mc_step": 3, "cv": [0.5], "explore_bias_kbt": 0.1}],
    )[0]
    assert all(getattr(parsed, name) is None for name in PATH_STAT_FIELDS)
    assert parsed.stat_sums is None


# --- checkpoint round trip ------------------------------------------------


def _run_state(
    replica0: list[Replica0Sample], all_rows: list[ReplicaCVSample],
) -> OneOPESRunState:
    return OneOPESRunState(
        replicas=[],
        completed_round=1,
        exchange_round=1,
        replica0_terminals=[],
        replica0_samples=replica0,
        all_replica_samples=all_rows,
        progress=OneOPESProgress(
            n_shoot=0,
            n_shoot_accepted=0,
            n_exchange=0,
            n_exchange_accepted=0,
            per_replica=[],
        ),
    )


def test_checkpoint_round_trip_preserves_stats() -> None:
    run_state = _run_state(
        [Replica0Sample(mc_step=1, cv=(0.5,), explore_bias_kbt=0.2, **STATS)],  # type: ignore[arg-type]
        [_replica_row()],
    )
    payload = pack_run_state_payload(run_state)
    restored, _ = unpack_run_state_payload(json.loads(json.dumps(payload, default=float)))

    for name, value in STATS.items():
        assert getattr(restored.replica0_samples[0], name) == pytest.approx(value)
        assert getattr(restored.all_replica_samples[0], name) == pytest.approx(value)


def test_checkpoint_omits_absent_stats() -> None:
    """Runs that record nothing should not bloat every checkpoint with nulls."""
    run_state = _run_state(
        [Replica0Sample(mc_step=1, cv=(0.5,), explore_bias_kbt=0.2)], [],
    )
    payload = pack_run_state_payload(run_state)
    stored = payload["replica0_samples"][0]
    assert not any(name in stored for name in PATH_STAT_FIELDS)

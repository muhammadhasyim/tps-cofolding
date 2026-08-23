"""Prefix-span MBAR QC: cut list and a 2-rung end-to-end sweep."""

from __future__ import annotations

from pathlib import Path

from scripts.sweep_replica_span_fes_qc import (
    replica_span_cuts,
    sweep_replica_span_qc,
)
from tests.scripts.test_mbar_fes_from_checkpoints import _write_run


def test_replica_span_cuts_are_inclusive_prefixes() -> None:
    assert replica_span_cuts(1) == [0]
    assert replica_span_cuts(4) == [0, 1, 2, 3]
    assert replica_span_cuts(5, stride=2) == [0, 2, 4]


def test_sweep_reports_every_prefix_on_a_two_rung_run(tmp_path: Path) -> None:
    run = _write_run(tmp_path)
    payload = sweep_replica_span_qc(
        run,
        cv_index=0,
        sigma=0.2,
        grid_min=-2.0,
        grid_max=2.0,
        quadratic=1.0,
        burnin_fraction=0.0,
    )
    cuts = payload["cuts"]
    assert [c["max_replica"] for c in cuts] == [0, 1]
    assert cuts[0]["cut_label"] == "r0-only"
    assert cuts[0]["n_replicas"] == 1
    assert cuts[0]["mbar_overlap_min"] == 1.0
    assert cuts[1]["n_replicas"] == 2
    assert 0.0 < cuts[0]["mbar_ess_over_n"] <= 1.0
    assert 0.0 < cuts[1]["mbar_ess_over_n"] <= 1.0
    assert cuts[0]["fes_rmse_vs_r0"] == 0.0

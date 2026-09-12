"""The end-of-run pooled FES must actually be written.

``run_oneopes_study`` wraps its end-of-run FES writer in a broad ``except``
that only warns, so anything wrong inside it -- including a plain programming
error -- leaves the run reporting success with no FES on disk. The existing
study smoke test asserts only that ``oneopes_summary.json`` appears, which is
written after that block regardless. These tests pin the artifact itself and
the journal plumbing the composite estimators need.
"""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import patch

from tps_cofolding.evaluation.tps.replica_exchange import OneOPESResult
from tps_cofolding.evaluation.tps.studies.oneopes import (
    _composite_fes_kwargs,
    load_campaign_yaml,
    run_oneopes_study,
)

from tests.conftest import require_repo_path
from tests.test_replica_exchange import MockBias
from tests.test_tps_loop import LoopFakeKernel, _terminal_x_cv


def _run_study(tmp_path: Path) -> dict:
    """Two rounds of the checked-in chignolin campaign against fake kernels."""
    campaign = load_campaign_yaml(
        require_repo_path("data/campaigns/studies/oneopes_chignolin.yaml"),
    )
    campaign.setdefault("study", {})["checkpoint"] = {"enabled": False}
    explore = MockBias(scale=0.0)

    def _fake_build_bias(cfg, **kwargs):
        method = cfg.get("method") if isinstance(cfg, dict) else cfg.method
        if method == "opes_explore":
            return explore
        return MockBias(scale=0.0)

    with patch(
        "tps_cofolding.evaluation.tps.studies.oneopes.build_bias_from_config",
        side_effect=_fake_build_bias,
    ), patch(
        "tps_cofolding.physics.bias.plumed_composite.build_oneopes_plumed_bias",
        side_effect=lambda *a, **k: explore,
    ):
        return run_oneopes_study(
            campaign,
            kernel=LoopFakeKernel(),
            cv_fn=_terminal_x_cv,
            n_rounds=2,
            output_dir=tmp_path,
            device="cpu",
        )


def test_end_of_run_fes_reweighting_does_not_fail(
    tmp_path: Path,
    caplog,
) -> None:
    """The run must not swallow a failure in its own FES writer.

    The warning text was the only signal a real cell emitted, so assert on its
    absence rather than on the summary, which is written either way.
    """
    with caplog.at_level(logging.WARNING):
        summary = _run_study(tmp_path)
    failures = [
        rec.getMessage()
        for rec in caplog.records
        if "FES reweighting failed" in rec.getMessage()
    ]
    assert not failures, failures
    assert "fes_failure" not in summary


def test_a_failed_fes_is_recorded_in_the_summary(tmp_path: Path) -> None:
    """A swallowed FES failure has to leave a trace the checker can read.

    The write stays non-fatal -- the sampling is checkpointed and every
    estimator can be rebuilt from the CV dump -- so the summary is the only
    place a downstream consumer can learn the run finished without one.
    """
    with patch(
        "tps_cofolding.evaluation.tps.studies.oneopes._write_pooled_fes_estimators",
        side_effect=RuntimeError("grid is degenerate"),
    ):
        summary = _run_study(tmp_path)
    assert summary["fes_failure"] == "RuntimeError: grid is degenerate"
    assert "replica0_fes" not in summary


def test_end_of_run_writes_a_pooled_fes(tmp_path: Path) -> None:
    """At least one pooled FES estimator lands in the run root."""
    _run_study(tmp_path)
    written = sorted(p.name for p in tmp_path.glob("*fes*"))
    assert written, sorted(p.name for p in tmp_path.iterdir())


def test_result_carries_the_journals_the_composite_estimators_need() -> None:
    """``_composite_fes_kwargs`` must find the journals on a run result.

    The checkpoint writer passes the live run state, which owns both journals.
    The end-of-run writer only has the result, so the result has to carry them
    too -- otherwise the composite and multithermal leaves would silently fall
    back to ``None`` at the one point the full run is available.
    """
    result = OneOPESResult(
        replicas=(),
        replica0_terminals=[],
        stats=[],
        explore_bias=None,
    )
    kwargs = _composite_fes_kwargs(result)
    assert "deposit_journal" in kwargs
    assert "multithermal_journal" in kwargs
    # Present and list-valued, not merely absent-and-therefore-None.
    assert isinstance(result.deposit_journal, list)
    assert isinstance(result.multithermal_journal, list)

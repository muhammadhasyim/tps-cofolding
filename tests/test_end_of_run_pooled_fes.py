"""The result of a run carries the journals that the composite estimators of the end-of-run landscape need."""

from __future__ import annotations

from tps_cofolding.tps.state import OneOPESResult
from tps_cofolding.io.landscape_files import _composite_fes_kwargs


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

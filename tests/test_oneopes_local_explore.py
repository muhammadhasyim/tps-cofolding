"""Score-tempering may use per-replica local Explore (and aux CVs)."""

from __future__ import annotations

import pytest

from tps_cofolding.evaluation.tps.studies.oneopes import (
    score_tempering_uses_local_explore,
)


def test_score_tempering_stays_shared_without_flag_or_aux() -> None:
    assert score_tempering_uses_local_explore(aux_cvs=(), explore_params={}) is False


def test_score_tempering_local_explore_flag() -> None:
    assert score_tempering_uses_local_explore(
        aux_cvs=(),
        explore_params={"local_explore": True},
    ) is True


def test_score_tempering_aux_cvs_force_local_explore() -> None:
    assert score_tempering_uses_local_explore(
        aux_cvs=("rg",),
        explore_params={},
    ) is True

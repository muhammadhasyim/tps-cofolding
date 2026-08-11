"""Watchdog mode routing for the score and variance showcase trees.

The two showcase tracks run side by side: score tempering under ``sp_*`` in
``outputs/showcase_prod`` and variance (FDT) tempering under ``sp_nt_*`` in
``outputs/showcase_noise_prod``. The watchdog resubmits stalled cells, so it
has to tell the tracks apart exactly. Substring matching does not: ``sp_`` is a
prefix of ``sp_nt_`` and every noise job name contains its score counterpart's
model and target, which would make each track look permanently queued to the
other and silently suppress real resubmits.

DeCAF cells are deliberately absent. Those jobs were cancelled, and a watchdog
that still knew about them would resubmit them on the next tick.
"""

from __future__ import annotations

import pytest

from scripts.showcase_watchdog_status import (
    MODE_CONFIGS,
    cells_for_mode,
    is_job_queued,
    job_name,
    resolve_mode,
)


def test_both_tracks_are_configured() -> None:
    assert set(MODE_CONFIGS) == {"prod", "noise"}


def test_default_mode_is_the_score_track() -> None:
    assert resolve_mode(None).name == "prod"
    assert resolve_mode("").name == "prod"


def test_unknown_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown watchdog mode"):
        resolve_mode("decaf")


def test_tracks_use_separate_trees_and_prefixes() -> None:
    prod = resolve_mode("prod")
    noise = resolve_mode("noise")
    assert prod.tree == "outputs/showcase_prod"
    assert noise.tree == "outputs/showcase_noise_prod"
    assert prod.job_prefix == "sp"
    assert noise.job_prefix == "sp_nt"
    assert prod.submit_script != noise.submit_script
    assert "noise" in noise.submit_script


@pytest.mark.parametrize("mode", ["prod", "noise"])
def test_each_track_covers_ten_cells(mode: str) -> None:
    cells = cells_for_mode(resolve_mode(mode))
    assert len(cells) == 10
    assert {c.model for c in cells} == {"boltz2", "confornet_phi"}


@pytest.mark.parametrize("mode", ["prod", "noise"])
def test_no_track_resubmits_decaf(mode: str) -> None:
    """DeCAF was cancelled on purpose; the watchdog must not revive it."""
    cells = cells_for_mode(resolve_mode(mode))
    assert all(c.model != "decaf" for c in cells)


@pytest.mark.parametrize("mode", ["prod", "noise"])
def test_cell_paths_stay_inside_their_own_tree(mode: str) -> None:
    cfg = resolve_mode(mode)
    for cell in cells_for_mode(cfg):
        assert cell.path.startswith(cfg.tree + "/")


# --- exact job-name matching ---------------------------------------------


def test_job_names_are_prefixed_per_track() -> None:
    assert job_name(resolve_mode("prod"), "boltz2", "chignolin") == "sp_boltz2_chignolin"
    assert (
        job_name(resolve_mode("noise"), "boltz2", "chignolin")
        == "sp_nt_boltz2_chignolin"
    )


def test_noise_job_does_not_mark_the_score_cell_queued() -> None:
    """The bug this guards: sp_ is a prefix of sp_nt_."""
    queued = ["sp_nt_boltz2_chignolin"]
    assert is_job_queued(queued, resolve_mode("prod"), "boltz2", "chignolin") is False
    assert is_job_queued(queued, resolve_mode("noise"), "boltz2", "chignolin") is True


def test_score_job_does_not_mark_the_noise_cell_queued() -> None:
    queued = ["sp_boltz2_chignolin"]
    assert is_job_queued(queued, resolve_mode("noise"), "boltz2", "chignolin") is False
    assert is_job_queued(queued, resolve_mode("prod"), "boltz2", "chignolin") is True


def test_a_different_target_does_not_count_as_queued() -> None:
    queued = ["sp_boltz2_cryptic"]
    assert is_job_queued(queued, resolve_mode("prod"), "boltz2", "chignolin") is False


def test_confornet_phi_is_matched_exactly() -> None:
    """``confornet_phi`` must not be satisfied by a bare ``confornet`` job."""
    assert (
        is_job_queued(
            ["sp_confornet_chignolin"], resolve_mode("prod"), "confornet_phi", "chignolin",
        )
        is False
    )
    assert (
        is_job_queued(
            ["sp_confornet_phi_chignolin"],
            resolve_mode("prod"),
            "confornet_phi",
            "chignolin",
        )
        is True
    )


def test_empty_queue_means_nothing_is_queued() -> None:
    assert is_job_queued([], resolve_mode("noise"), "boltz2", "mek1") is False

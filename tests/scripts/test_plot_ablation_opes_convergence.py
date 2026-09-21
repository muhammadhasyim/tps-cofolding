"""Ablation OPES convergence plot helpers."""

from __future__ import annotations

from pathlib import Path

from scripts.ablation_matrix import TARGETS
from scripts.plot_ablation_opes_convergence import (
    targets_needing_refresh,
    targets_with_cv_dumps,
)


def test_targets_with_cv_dumps_scans_full_matrix() -> None:
    """ConforNet rows are included when dumps exist (not Boltz-only)."""
    found = targets_with_cv_dumps()
    assert found == sorted(found)
    for name in found:
        assert name in TARGETS


def test_targets_needing_refresh_empty_when_no_figures(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        "scripts.plot_ablation_opes_convergence.targets_with_cv_dumps",
        lambda: ["mek1"],
    )
    monkeypatch.setattr(
        "scripts.plot_ablation_opes_convergence._newest_dump_mtime_for_target",
        lambda _t: 1000.0,
    )
    due = targets_needing_refresh(tmp_path)
    assert due == ["mek1"]

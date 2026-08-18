"""r0 occupancy / CV-span comparison for the OneOPES-like probe."""

from __future__ import annotations

from scripts.compare_oneopes_like_r0 import compare_r0, summarize_r0


def _dump(*pairs: tuple[int, float]) -> dict:
    return {
        "samples": [
            {"replica_idx": idx, "cv": [cv, 0.0]} for idx, cv in pairs
        ],
    }


def test_summarize_r0_ignores_other_replicas() -> None:
    dump = _dump((0, 2.5), (0, 9.0), (7, 20.0))
    out = summarize_r0(dump, grid_min=2.5, grid_max=9.0, n_bins=20)
    assert out["n_r0"] == 2
    assert out["r0_occupancy"] == 0.10
    assert out["cv0_span"] == 6.5


def test_compare_r0_reports_occupancy_delta() -> None:
    probe = _dump((0, 2.5), (0, 5.0), (0, 9.0))
    baseline = _dump((0, 5.5), (0, 6.0))
    summary = compare_r0(probe, baseline, grid_min=2.5, grid_max=9.0, n_bins=20)
    assert summary["occupancy_delta"] > 0.0
    assert summary["probe"]["cv0_span"] > summary["baseline"]["cv0_span"]

"""Unit tests for the cross-method MBAR atlas gallery (`scripts.analysis.eftu_pooled_mbar.gallery`).

Covers:
1. Display-class assignment on a synthetic grid (`unexplored`, `explored, probability unresolved`, `resolved`),
   shifted `-ln p` with global resolved minimum = 0, and 98th percentile colour scale cap.
2. `‡` transition-state marker placement ONLY at saddles listed in `pair_summary.json -> saddles.projected_saddles`
   (no crest marker when unconfirmed, and "no saddle resolved" annotation on the profile panel).
3. AMBER and AMARO profile offset to the MINIMUM over the string (not the first point), gap when < 3 frames,
   and Pearson correlation reporting when both exist.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

# gallery.py draws with EF-Tu figure modules that are not in git; a clean checkout (CI) skips these tests.
pytest.importorskip("scripts.paper.eftu_biochemical_figure")

from scripts.analysis.eftu_pooled_mbar.gallery import (
    CLASS_EXPLORED_UNRESOLVED,
    CLASS_RESOLVED,
    CLASS_UNEXPLORED,
    classify_landscape_grid,
    compute_pearson_r,
    evaluate_amber_along_string,
    make_row_data_mbar,
    offset_profile_to_minimum,
    postprocess_mbar_row_figure,
    sanitize_wording,
)


def test_display_class_assignment_synthetic_grid() -> None:
    """Verify the three display classes (>=4-bin explored_unresolved filter), global resolved min=0 shift, and cap=16."""
    # 4x4 synthetic grid
    F_unmasked = np.array(
        [
            [5.0, 8.0, 12.0, 29.3],
            [6.0, 15.0, 22.0, 35.0],
            [10.0, 18.0, 20.0, 24.0],
            [np.nan, np.nan, np.nan, np.nan],
        ],
        dtype=np.float64,
    )
    all_replica_counts = np.array(
        [
            [100, 80, 50, 40],   # Row 0: all sampled & resolved
            [60, 25, 10, 5],     # Row 1: col 0,1 resolved; col 2,3 explored_unresolved (connected to (2,2),(2,3) -> 4 bins)
            [12, 0, 8, 4],       # Row 2: col 0 is an isolated 1-bin speck (<4 bins -> stays unexplored); col 2,3 connected
            [0, 0, 0, 0],        # Row 3: all unexplored
        ],
        dtype=np.float64,
    )
    ess = np.array(
        [
            [50.0, 40.0, 25.0, 20.0],
            [30.0, 12.0, 10.0, 3.2],   # (1, 3) has ESS < 5 -> explored_unresolved
            [8.0, 0.0, 3.0, 2.0],      # (2, 2), (2, 3) have ESS < 5 -> explored_unresolved (4-bin component with (1,2),(1,3))
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    total_err = np.array(
        [
            [0.2, 0.3, 0.5, 1.1],
            [0.4, 0.9, 2.5, 0.8],      # (1, 2) has total_err = 2.5 > max_unc(2.0) -> explored_unresolved
            [3.1, 99.0, 2.8, 1.2],     # (2, 0) has total_err = 3.1 > 2.0 but is isolated 1-bin speck -> stays unexplored
            [99.0, 99.0, 99.0, 99.0],
        ],
        dtype=np.float64,
    )

    res = classify_landscape_grid(
        F_unmasked=F_unmasked,
        total_err=total_err,
        ess=ess,
        all_replica_counts=all_replica_counts,
        max_unc=2.0,
        min_ess=5.0,
        min_unresolved_bins=4,
    )

    classes = res["classes"]
    # Resolved bins: (0,0), (0,1), (0,2), (0,3), (1,0), (1,1)
    expected_resolved = {(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1)}
    # Connected explored-unresolved component of 4 bins: (1,2), (1,3), (2,2), (2,3)
    expected_unresolved = {(1, 2), (1, 3), (2, 2), (2, 3)}
    # Unexplored bins (including isolated 1-bin speck at (2,0)): (2,0), (2,1), (3,0), (3,1), (3,2), (3,3)
    expected_unexplored = {(2, 0), (2, 1), (3, 0), (3, 1), (3, 2), (3, 3)}

    for i in range(4):
        for j in range(4):
            if (i, j) in expected_resolved:
                assert classes[i, j] == CLASS_RESOLVED, f"Expected resolved at {(i, j)}"
            elif (i, j) in expected_unresolved:
                assert classes[i, j] == CLASS_EXPLORED_UNRESOLVED, f"Expected explored_unresolved at {(i, j)}"
            else:
                assert (i, j) in expected_unexplored
                assert classes[i, j] == CLASS_UNEXPLORED, f"Expected unexplored at {(i, j)}"

    # Global resolved minimum shifted to 0 (min in resolved is F_unmasked[0,0] = 5.0)
    F_res = res["F_resolved"]
    assert np.isclose(np.nanmin(F_res), 0.0)
    assert np.isclose(F_res[0, 0], 0.0)
    assert np.isclose(F_res[0, 3], 24.3)
    assert np.all(np.isnan(F_res[~res["resolved_mask"]]))

    # Cap saturates at fixed 16.0 with ticks 0/4/8/12/16
    assert res["cap"] == 16.0
    assert res["colorbar_ticks"] == [0, 4, 8, 12, 16]
    assert res["colorbar_label"] == r"$-\ln p$"


def test_saddle_placement_only_at_confirmed_saddles() -> None:
    """Verify ‡ is placed ONLY at saddles in `saddles.projected_saddles`, and unconfirmed crests produce no marker."""
    frame_stub = {
        "frame_id": "apo/iid/r0001_w000",
        "method": "iid",
        "round": 1,
        "walker": 0,
        "all_persisted_cvs": {"dom_1exm": 2.0, "sw1_1exm": 3.0},
    }
    surface = {
        "xe": np.linspace(0.0, 10.0, 11),
        "ye": np.linspace(0.0, 10.0, 11),
        "F": np.zeros((10, 10), dtype=np.float64),
        "sup": np.ones((10, 10), dtype=bool),
        "ess": np.full((10, 10), 20.0, dtype=np.float64),
        "raw_counts": np.full((10, 10), 10.0, dtype=np.float64),
    }

    bp_confirmed = {
        "pair_key": "S1__S2",
        "from": 1,
        "to": 2,
        "connected": True,
        "primary_path": {
            "rank": 1,
            "path_id": "S1__S2_rank1",
            "from": 1,
            "to": 2,
            "valid": True,
            "string_xy": [[2.0, 2.0], [5.0, 5.0], [8.0, 8.0]],
            "F": [0.0, 9.2, 4.0],
            "s": [0.0, 0.5, 1.0],
            "plateaus": [],
            "transition_states": [],
            "bottleneck_crest": {"F": 9.2, "xy": [5.0, 5.0], "representative_frame": frame_stub},
        },
        "alternative_paths": [],
    }
    ps_with_saddle = {
        "condition": "apo",
        "pair_id": "dom_1exm__sw1_1exm",
        "cv_x": {"cv_id": "dom_1exm", "label": "dom I RMSD (Å)"},
        "cv_y": {"cv_id": "sw1_1exm", "label": "sw1 RMSD (Å)"},
        "basins": {
            "n_resolved_basins": 2,
            "states": [
                {"id": 1, "label": "S1", "F": 0.0, "xy": [2.0, 2.0], "population_basin": 0.9, "representative_frame": frame_stub},
                {"id": 2, "label": "S2", "F": 4.0, "xy": [8.0, 8.0], "population_basin": 0.1, "representative_frame": frame_stub},
            ],
        },
        "saddles": {
            "n_projected_saddles": 1,
            "projected_saddles": [
                {
                    "saddle_id": "T1-2-0",
                    "from": 1,
                    "to": 2,
                    "path_rank": 1,
                    "F": 9.2,
                    "xy": [5.0, 5.0],
                    "height_above": {"1": 9.2, "2": 5.2},
                    "representative_frame": frame_stub,
                }
            ],
        },
        "pathways": {"basin_pairs": [bp_confirmed]},
        "weighting_provenance": {"cells": [{"method": "pooled", "condition": "apo"}]},
        "support_and_coverage": {"supported_fraction": 1.0},
    }

    # Case A: confirmed saddle present -> T1-2-0 mark of kind "ts" is created
    row_with = make_row_data_mbar(ps_with_saddle, surface)
    assert row_with["has_confirmed_saddle"] is True
    assert "T1-2-0" in row_with["marks"]
    assert row_with["marks"]["T1-2-0"]["kind"] == "ts"
    assert all(m["kind"] in ("state", "ts") for m in row_with["marks"].values())

    # Case B: no confirmed saddle in saddles.projected_saddles -> NO crest/intermediate marker created
    ps_no_saddle = {
        **ps_with_saddle,
        "saddles": {"n_projected_saddles": 0, "projected_saddles": []},
    }
    row_without = make_row_data_mbar(
        ps_no_saddle,
        surface,
        unresolved_basins=[{"xy": [3.0, 7.0], "F_unmasked": 11.0, "total_err": 2.8, "depth": 9.0, "label": "explored basin, population unresolved"}],
    )
    assert row_without["has_confirmed_saddle"] is False
    assert set(row_without["marks"].keys()) == {"S1", "S2"}
    assert all(m["kind"] == "state" for m in row_without["marks"].values())
    assert not any(k.startswith("K") or k.startswith("T") for k in row_without["marks"])

    # Verify postprocess_mbar_row_figure writes "no saddle resolved" and "unresolved" open circle
    fig = plt.figure(figsize=(6.75, 2.48))
    try:
        ax_land = fig.add_axes([0.05, 0.15, 0.25, 0.7])
        ax_land._eftu_panel_kind = "landscape"
        ax_prob = fig.add_axes([0.7, 0.6, 0.25, 0.3])
        ax_prob._eftu_panel_kind = "probability_lnp"
        ax_amber = fig.add_axes([0.7, 0.15, 0.25, 0.3])
        ax_amber._eftu_panel_kind = "energy_amber"
        postprocess_mbar_row_figure(
            fig,
            row_without,
            {"protein_amber": {"has_data": False}, "assembly_amber": {"has_data": False}},
        )
        prob_texts = [t.get_text() for t in ax_prob.texts]
        land_texts = [t.get_text() for t in ax_land.texts]
        amber_texts = [t.get_text() for t in ax_amber.texts]
        assert "no saddle resolved" in prob_texts
        assert "unresolved" in land_texts
        assert "AMBER pending" in amber_texts
    finally:
        plt.close(fig)


def test_profile_offset_to_minimum_and_amber_string_evaluation() -> None:
    """Verify profiles along a string are offset to their MINIMUM over the string, not the first point."""
    med_raw = np.array([120.0, 40.0, -50.0, np.nan, 10.0], dtype=np.float64)
    q1_raw = np.array([100.0, 20.0, -75.0, np.nan, -5.0], dtype=np.float64)
    q3_raw = np.array([140.0, 60.0, -30.0, np.nan, 25.0], dtype=np.float64)

    med, q1, q3, ref = offset_profile_to_minimum(med_raw, q1_raw, q3_raw)
    assert ref == -50.0
    assert np.isclose(np.nanmin(med), 0.0)
    assert np.isclose(med[0], 170.0)  # First point is +170 above minimum, NOT 0
    assert np.isclose(med[2], 0.0)    # Minimum is 0
    assert np.isclose(q1[2], -25.0)
    assert np.isclose(q3[2], 20.0)
    assert np.isnan(med[3])

    # Test evaluate_amber_along_string with synthetic shard JSONL records
    s_coords = np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64)
    # Image 0: 4 ok frames -> median(-100, -90, -80, -70) = -85
    # Image 1: 2 ok frames (<3) -> gap (NaN)
    # Image 2: 3 ok frames -> median(-200, -185, -170) = -185 (minimum along string -> becomes 0.0)
    # Image 3: 3 ok frames + 1 failed frame -> median(-150, -135, -120) = -135 (-> becomes +50.0)
    records = [
        {"method": "iid", "row": 1, "sources": ["dom_1exm__sw1_1exm:S1__S2_rank1:0"], "protein_amber": {"status": "ok", "total": -100.0}},
        {"method": "iid", "row": 2, "sources": ["dom_1exm__sw1_1exm:S1__S2_rank1:0"], "protein_amber": {"status": "ok", "total": -90.0}},
        {"method": "iid", "row": 3, "sources": ["dom_1exm__sw1_1exm:S1__S2_rank1:0"], "protein_amber": {"status": "ok", "total": -80.0}},
        {"method": "iid", "row": 4, "sources": ["dom_1exm__sw1_1exm:S1__S2_rank1:0"], "protein_amber": {"status": "ok", "total": -70.0}},
        {"method": "iid", "row": 5, "sources": ["dom_1exm__sw1_1exm:S1__S2_rank1:1"], "protein_amber": {"status": "ok", "total": -110.0}},
        {"method": "iid", "row": 6, "sources": ["dom_1exm__sw1_1exm:S1__S2_rank1:1"], "protein_amber": {"status": "ok", "total": -120.0}},
        {"method": "iid", "row": 7, "sources": ["dom_1exm__sw1_1exm:S1__S2_rank1:2"], "protein_amber": {"status": "ok", "total": -200.0}},
        {"method": "iid", "row": 8, "sources": ["dom_1exm__sw1_1exm:S1__S2_rank1:2"], "protein_amber": {"status": "ok", "total": -185.0}},
        {"method": "iid", "row": 9, "sources": ["dom_1exm__sw1_1exm:S1__S2_rank1:2"], "protein_amber": {"status": "ok", "total": -170.0}},
        {"method": "iid", "row": 10, "sources": ["dom_1exm__sw1_1exm:S1__S2_rank1:3"], "protein_amber": {"status": "ok", "total": -150.0}},
        {"method": "iid", "row": 11, "sources": ["dom_1exm__sw1_1exm:S1__S2_rank1:3"], "protein_amber": {"status": "ok", "total": -135.0}},
        {"method": "iid", "row": 12, "sources": ["dom_1exm__sw1_1exm:S1__S2_rank1:3"], "protein_amber": {"status": "ok", "total": -120.0}},
        {"method": "iid", "row": 13, "sources": ["dom_1exm__sw1_1exm:S1__S2_rank1:3"], "protein_amber": {"status": "error", "total": -9999.0}},
    ]
    eval_res = evaluate_amber_along_string(
        cond="apo",
        pair_id="dom_1exm__sw1_1exm",
        path_id="S1__S2_rank1",
        s_coords=s_coords,
        records=records,
    )
    p_amb = eval_res["protein_amber"]
    assert p_amb["has_data"] is True
    assert np.isclose(p_amb["med"][0], 100.0)
    assert np.isnan(p_amb["med"][1])  # < 3 frames -> gap
    assert np.isclose(p_amb["med"][2], 0.0)   # minimum over string is 0
    assert np.isclose(p_amb["med"][3], 50.0)

    # Pearson correlation with a matching AMARO curve
    amaro_med = np.array([200.0, 50.0, 0.0, 100.0], dtype=np.float64)
    r = compute_pearson_r(amaro_med, p_amb["med"])
    assert r is not None and np.isclose(r, 1.0)

    # Wording sanitization check
    assert sanitize_wording("tempering rung 3 free energy") == "tempering replica 3 −ln p"


def test_render_hash_follows_the_c5_gate(tmp_path, monkeypatch) -> None:
    """A page drawn before the gate passed must not be reused after it, even when no shard file changed."""
    import scripts.analysis.eftu_pooled_mbar.gallery as G

    pair = tmp_path / "pair"
    pair.mkdir()
    (pair / "pair_summary.json").write_text("{}")
    monkeypatch.setattr(G, "amber_c5_status", lambda cond: (False, "AMBER pending", set()))
    before = G.pair_input_hash(pair, "gdp", tmp_path)
    monkeypatch.setattr(G, "amber_c5_status", lambda cond: (True, "", set()))
    assert G.pair_input_hash(pair, "gdp", tmp_path) != before

"""Tests for model_fes campaign spec resolution."""

from __future__ import annotations

from scripts.eval_oneopes_model_cv_fes import _model_fes_spec_from_campaign


def test_model_fes_spec_uses_campaign_block_without_benchmark_default() -> None:
    campaign = {
        "system": {"benchmark": "pilot"},
        "study": {
            "fes": {
                "model_fes": {
                    "tempering_mode": "score_tempering",
                    "profiles_1d": [
                        {
                            "cv": "rmsd_to_dfg_in",
                            "grid_min": 0.0,
                            "grid_max": 1.5,
                            "n_bins": 50,
                            "sigma": 0.02,
                        },
                    ],
                    "profiles_2d": [
                        {
                            "cvs": ["rmsd_to_dfg_in", "rmsd_to_dfg_out"],
                            "grid_min": [0.0, 0.0],
                            "grid_max": [1.5, 1.5],
                            "n_bins": [40, 40],
                            "sigma": [0.02, 0.02],
                            "label": "dfg_plane",
                        },
                    ],
                },
            },
        },
    }
    spec = _model_fes_spec_from_campaign(campaign)
    assert spec["tempering_mode"] == "score_tempering"
    assert spec["profiles_1d"][0]["cv"] == "rmsd_to_dfg_in"
    assert spec["profiles_2d"][0]["label"] == "dfg_plane"

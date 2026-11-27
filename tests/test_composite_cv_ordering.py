"""Tests for composite CV name ordering (bias CVs + wall-only CVs)."""

from __future__ import annotations

from tps_cofolding.enhanced.from_campaign import BiasConfig, composite_cv_names_for_bias


def test_composite_cv_names_for_bias_preserves_order_and_appends_wall_only() -> None:
    cfg = BiasConfig.from_dict(
        {
            "cvs": ["funnel_proj", "funnel_radial"],
            "walls": [
                {"cv": "funnel_wall", "at": 0.0, "kappa": 100.0, "kind": "upper"},
                {"cv": "funnel_radial", "at": 1.0, "kappa": 50.0, "kind": "lower"},
            ],
        },
    )
    assert composite_cv_names_for_bias(cfg) == (
        "funnel_proj",
        "funnel_radial",
        "funnel_wall",
    )


def test_composite_cv_names_for_bias_no_walls_returns_bias_cvs() -> None:
    cfg = BiasConfig.from_dict({"cvs": ["rg", "rmsd"]})
    assert composite_cv_names_for_bias(cfg) == ("rg", "rmsd")

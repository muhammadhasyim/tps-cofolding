"""Tests for named-CV model-law FES diagnostics from OneOPES dump samples."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tps_cofolding.evaluation.tps.model_cv_fes import (
    compute_model_fes_1d,
    compute_model_fes_2d,
    resolve_cv_column,
    stored_cv_names_from_campaign,
)
from tps_cofolding.evaluation.tps.oneopes_fes import ReplicaCVSample
def test_resolve_cv_column_by_name() -> None:
    names = ["funnel_proj", "funnel_radial", "funnel_wall", "ligand_pocket_dist"]
    assert resolve_cv_column("ligand_pocket_dist", names, sample_cv_len=4) == 3


def test_resolve_cv_column_unknown_raises() -> None:
    with pytest.raises(KeyError, match="ligand_phi"):
        resolve_cv_column("ligand_phi", ["funnel_proj", "funnel_radial"], sample_cv_len=2)


def test_stored_cv_names_from_campaign_includes_walls_and_dump() -> None:
    campaign = {
        "bias": {
            "cvs": ["funnel_proj", "funnel_radial"],
            "walls": [{"cv": "funnel_wall", "at": 0.0, "kappa": 1.0, "kind": "upper"}],
        },
        "study": {
            "fes": {
                "dump_cvs": [
                    "funnel_proj",
                    "funnel_radial",
                    "ligand_pocket_dist",
                    "ligand_phi",
                ],
            },
        },
    }
    names = stored_cv_names_from_campaign(campaign)
    assert names == [
        "funnel_proj",
        "funnel_radial",
        "funnel_wall",
        "ligand_pocket_dist",
        "ligand_phi",
    ]


def _synthetic_trypsin_samples(n: int = 80) -> list[ReplicaCVSample]:
    rng = np.random.default_rng(0)
    rows: list[ReplicaCVSample] = []
    for i in range(n):
        # Bound pocket near 0.4 nm / contacts~20; unbound near 1.8 nm / contacts~2.
        unbound = i % 5 == 0
        dist = float(rng.normal(1.8 if unbound else 0.4, 0.08))
        phi = float(rng.uniform(-math.pi, math.pi))
        contacts = float(rng.normal(2.0 if unbound else 20.0, 1.5))
        rows.append(
            ReplicaCVSample(
                replica_idx=int(i % 4),
                mc_step=50 * (i + 1),
                cv=(0.5, 0.2, 0.0, dist, contacts, 0.3, phi),
                explore_bias_kbt=float(rng.normal(0.0, 0.5)),
                log_path_weight=0.0,
                replica_score_scale=1.0,
                tempering_mode="score_tempering",
            ),
        )
    return rows


def test_compute_model_fes_1d_distance() -> None:
    names = [
        "funnel_proj",
        "funnel_radial",
        "funnel_wall",
        "ligand_pocket_dist",
        "ligand_contacts",
        "ligand_rmsd",
        "ligand_phi",
    ]
    out = compute_model_fes_1d(
        _synthetic_trypsin_samples(),
        cv_name="ligand_pocket_dist",
        stored_cv_names=names,
        kbt=2.4943398,
        grid_min=0.0,
        grid_max=2.5,
        n_bins=40,
        sigma=0.08,
        burnin_fraction=0.0,
        tempering_mode="score_tempering",
    )
    assert out["cv_name"] == "ligand_pocket_dist"
    assert out["diagnostic_only"] is True
    assert len(out["grid"]) == 40
    assert len(out["fes_kbt"]) == 40
    # Density-floor masking may NaN empty bins; occupied cells stay finite.
    assert np.isfinite(out["fes_kbt"]).any()
    assert float(np.nanmax(out["fes_kbt"])) <= 20.0 + 1e-6
    assert out["effective_sample_size"] > 1.0


def test_compute_model_fes_2d_distance_phi() -> None:
    names = [
        "funnel_proj",
        "funnel_radial",
        "funnel_wall",
        "ligand_pocket_dist",
        "ligand_contacts",
        "ligand_rmsd",
        "ligand_phi",
    ]
    out = compute_model_fes_2d(
        _synthetic_trypsin_samples(),
        cv_x="ligand_pocket_dist",
        cv_y="ligand_phi",
        stored_cv_names=names,
        kbt=2.4943398,
        grid_min=(0.0, -math.pi),
        grid_max=(2.5, math.pi),
        n_bins=(24, 24),
        sigma=(0.1, 0.3),
        period=(None, 2.0 * math.pi),
        burnin_fraction=0.0,
        tempering_mode="score_tempering",
    )
    assert out["cv_x"] == "ligand_pocket_dist"
    assert out["cv_y"] == "ligand_phi"
    assert np.asarray(out["fes_kbt"]).shape == (24, 24)
    assert out["diagnostic_only"] is True


"""Tests for named-CV model-law FES diagnostics from OneOPES dump samples."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tps_cofolding.io.cv_columns import resolve_cv_column, stored_cv_names_from_campaign
from tps_cofolding.tps.samples import ReplicaCVSample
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



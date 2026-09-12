"""Tests for OneOPES multi-CV diagnostic dump."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tps_cofolding.evaluation.tps.oneopes_cv_dump import (
    compute_all_replicas_cv_dump,
    compute_replica0_cv_dump,
    parse_dump_cvs,
    resolve_dump_cv_indices,
    stored_replica0_cv_names,
    try_write_all_replicas_cv_dump,
    validate_dump_cvs_known,
    write_replica0_cv_dump_json,
    write_replica0_cv_dump_png,
)
from tps_cofolding.evaluation.tps.oneopes_fes import Replica0Sample, ReplicaCVSample


def test_stored_replica0_cv_names_phi_psi_bias() -> None:
    assert stored_replica0_cv_names(["phi", "psi"], (), dump_cvs=["phi", "psi"]) == [
        "phi",
        "psi",
    ]


def test_stored_replica0_cv_names_bias_subset_of_dump() -> None:
    assert stored_replica0_cv_names(["psi"], (), dump_cvs=["phi", "psi"]) == [
        "psi",
        "phi",
    ]


def test_stored_replica0_cv_names_with_aux() -> None:
    assert stored_replica0_cv_names(
        ["psi"],
        ["d1"],
        dump_cvs=["phi", "psi"],
    ) == ["psi", "phi", "d1"]


def test_parse_dump_cvs_requires_two() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        parse_dump_cvs({"dump_cvs": ["psi"]})
    assert parse_dump_cvs({}) == ()
    assert parse_dump_cvs({"dump_cvs": ["phi", "psi"]}) == ("phi", "psi")


def test_validate_dump_cvs_unknown_raises() -> None:
    with pytest.raises(ValueError, match="unknown CV"):
        validate_dump_cvs_known(
            ["rg", "not_a_cv"],
            bias_cvs=["rmsd"],
            aux_names=(),
            benchmark="chignolin",
        )


def test_validate_dump_cvs_allows_pose_extras_for_trypsin() -> None:
    validate_dump_cvs_known(
        [
            "funnel_proj",
            "funnel_radial",
            "ligand_pocket_dist",
            "ligand_contacts",
            "ligand_rmsd",
            "ligand_theta",
            "ligand_phi",
        ],
        bias_cvs=["funnel_proj", "funnel_radial"],
        aux_names=(),
        benchmark="trypsin",
    )


def test_validate_dump_cvs_allows_ligand_orientation_for_mdd() -> None:
    validate_dump_cvs_known(
        [
            "ligand_pocket_dist",
            "ligand_contacts",
            "ligand_rmsd",
            "ligand_theta",
            "ligand_phi",
        ],
        bias_cvs=["ligand_pocket_dist", "ligand_contacts"],
        aux_names=(),
        benchmark="mdd",
    )


def test_validate_dump_cvs_allows_structural_extras_for_chignolin() -> None:
    validate_dump_cvs_known(
        [
            "d_asp3n_gly7o",
            "d_asp3n_thr8o",
            "rmsd",
            "rg",
            "end_to_end",
            "native_contacts",
        ],
        bias_cvs=["d_asp3n_gly7o", "d_asp3n_thr8o"],
        aux_names=(),
        benchmark="chignolin",
    )


def test_compute_replica0_cv_dump_uses_first_two_plot_axes() -> None:
    samples = [
        Replica0Sample(
            mc_step=i,
            cv=(0.5 + 0.01 * i, 0.2, 1.0 + 0.01 * i, 3.0, 0.4, 0.1),
            explore_bias_kbt=0.0,
        )
        for i in range(30)
    ]
    out = compute_replica0_cv_dump(
        samples,
        dump_cvs=[
            "funnel_proj",
            "funnel_radial",
            "ligand_pocket_dist",
            "ligand_contacts",
            "ligand_rmsd",
            "ligand_phi",
        ],
        stored_cv_names=[
            "funnel_proj",
            "funnel_radial",
            "ligand_pocket_dist",
            "ligand_contacts",
            "ligand_rmsd",
            "ligand_phi",
        ],
        sigma=[0.05, 0.05],
        grid_min=[0.0, 0.0],
        grid_max=[2.0, 1.0],
        n_bins=[16, 12],
        burnin_fraction=0.0,
    )
    assert out["dump_cvs"][:2] == ["funnel_proj", "funnel_radial"]
    assert out["plot_cvs"] == ["funnel_proj", "funnel_radial"]
    assert np.asarray(out["density"]).shape == (12, 16)


def test_resolve_dump_cv_indices_order() -> None:
    assert resolve_dump_cv_indices(["phi", "psi"], ["psi", "phi"]) == [1, 0]


def test_compute_replica0_cv_dump_shapes(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    samples = [
        Replica0Sample(
            mc_step=i,
            cv=(float(psi), float(phi)),
            explore_bias_kbt=0.1 * float(i % 3),
        )
        for i, (psi, phi) in enumerate(
            zip(rng.normal(0.0, 0.8, 40), rng.normal(0.5, 0.6, 40), strict=True),
        )
    ]
    out = compute_replica0_cv_dump(
        samples,
        dump_cvs=["phi", "psi"],
        stored_cv_names=["psi", "phi"],
        sigma=[0.2, 0.2],
        grid_min=[-3.0, -3.0],
        grid_max=[3.0, 3.0],
        n_bins=[20, 24],
        burnin_fraction=0.1,
        period=[6.283185307179586, 6.283185307179586],
    )
    assert out["diagnostic_only"] is True
    assert out["dump_cvs"] == ["phi", "psi"]
    assert out["density"].shape == (24, 20)
    assert out["fes_kbt"].shape == (24, 20)
    assert out["n_samples"] == 36
    assert out["n_total"] == 40
    assert out["effective_sample_size"] > 0.0
    assert np.isfinite(out["fes_kbt"]).all()
    assert not np.allclose(out["fes_kbt"], 0.0)

    json_path = tmp_path / "replica0_cv_dump.json"
    png_path = tmp_path / "replica0_cv_dump.png"
    write_replica0_cv_dump_json(json_path, out)
    write_replica0_cv_dump_png(png_path, out)
    assert json_path.is_file()
    assert png_path.is_file()
    assert png_path.stat().st_size > 0


def test_stored_names_psi_only_unchanged() -> None:
    """Non-regression: no dump_cvs keeps prior leading+aux behavior."""
    assert stored_replica0_cv_names(["psi"], ()) == ["psi"]


def test_compute_all_replicas_cv_dump_pooled_and_per_replica(tmp_path: Path) -> None:
    rows = [
        ReplicaCVSample(replica_idx=r, mc_step=i, cv=(float(i) * 0.1, float(r)), explore_bias_kbt=0.1)
        for r in range(3)
        for i in range(20)
    ]
    out = compute_all_replicas_cv_dump(
        rows,
        dump_cvs=["phi", "psi"],
        stored_cv_names=["phi", "psi"],
        sigma=[0.2, 0.2],
        burnin_fraction=0.1,
    )
    assert out["scope"] == "all_replicas"
    assert out["n_replicas"] == 3
    assert out["n_samples_pooled"] == 54
    assert set(out["per_replica_n_samples"].keys()) == {"0", "1", "2"}
    assert sum(int(v) for v in out["per_replica_n_samples"].values()) == 54
    assert len(out["samples"]) == 60
    assert "0" in out["per_replica_density"]

    payload = try_write_all_replicas_cv_dump(
        rows,
        out_json=tmp_path / "all_replicas_cv_dump.json",
        dump_cvs=["phi", "psi"],
        stored_cv_names=["phi", "psi"],
        fes_cfg={"burnin_fraction": 0.1},
    )
    assert payload is not None
    assert (tmp_path / "all_replicas_cv_dump.json").is_file()


def test_all_replicas_cv_dump_records_its_own_pooling_inputs(tmp_path: Path) -> None:
    """The dump must say which pooling policy applies to it.

    ``resolve_pooling_policy`` needs ``tempering_mode`` *and* ``bias_sharing``.
    The dump recorded only the first, so anything reconstructing the policy
    from the artifact alone fell through to the ``global`` default. For a
    ``per_group`` ladder the valid estimator is ``opes_r0``, and pooling
    globally instead hands every rung equal mass -- a wrong FES rather than a
    noisy one, and nothing in the output would look wrong. Post-hoc
    reweighting is the whole point of this file, so it has to carry the key.
    """
    rows = [
        ReplicaCVSample(
            replica_idx=r,
            mc_step=i,
            cv=(float(i) * 0.1, float(r)),
            explore_bias_kbt=0.1,
        )
        for r in range(3)
        for i in range(20)
    ]
    payload = compute_all_replicas_cv_dump(
        rows,
        dump_cvs=["phi", "psi"],
        stored_cv_names=["phi", "psi"],
        sigma=[0.2, 0.2],
        burnin_fraction=0.1,
        tempering_mode="score",
        bias_sharing="per_group",
    )
    assert payload["bias_sharing"] == "per_group"
    assert payload["tempering_mode"] == "score"

    out_json = tmp_path / "all_replicas_cv_dump.json"
    written = try_write_all_replicas_cv_dump(
        rows,
        out_json=out_json,
        dump_cvs=["phi", "psi"],
        stored_cv_names=["phi", "psi"],
        fes_cfg={"burnin_fraction": 0.1},
        tempering_mode="score",
        bias_sharing="per_group",
    )
    assert written is not None
    # It has to survive the round trip to disk, since that is where every
    # post-hoc consumer reads it from.
    assert json.loads(out_json.read_text())["bias_sharing"] == "per_group"


def test_all_replicas_cv_dump_omits_bias_sharing_rather_than_guessing() -> None:
    """An unknown sharing mode must read as unknown, not as ``global``.

    A default here would be indistinguishable from a run that really was
    global, which is the failure this key exists to prevent.
    """
    rows = [
        ReplicaCVSample(
            replica_idx=r, mc_step=i, cv=(float(i) * 0.1, float(r)), explore_bias_kbt=0.1,
        )
        for r in range(2)
        for i in range(10)
    ]
    payload = compute_all_replicas_cv_dump(
        rows,
        dump_cvs=["phi", "psi"],
        stored_cv_names=["phi", "psi"],
        sigma=[0.2, 0.2],
        burnin_fraction=0.1,
    )
    assert "bias_sharing" in payload
    assert payload["bias_sharing"] is None


def test_all_replicas_cv_dump_is_written_for_a_single_rung(tmp_path: Path) -> None:
    """A one-rung run still gets the dump, because the rows are the point.

    The unbiased and single-rung TPS-OPES arms of the ablation matrix carry one
    rung and many walkers. Their per-sample rows are what post-hoc reweighting
    and the convergence gate read -- ``replica0_cv_dump.json`` stores only
    densities, and with no bias there is no deposit journal either -- so
    skipping the dump would leave those arms with no raw samples on disk at all.
    Pooling one rung is the identity, so nothing is misreported.
    """
    rows = [
        ReplicaCVSample(
            replica_idx=0,
            walker_idx=w,
            mc_step=i,
            cv=(float(i) * 0.1, float(w)),
            explore_bias_kbt=0.0,
        )
        for w in range(4)
        for i in range(20)
    ]
    out_json = tmp_path / "all_replicas_cv_dump.json"
    payload = try_write_all_replicas_cv_dump(
        rows,
        out_json=out_json,
        dump_cvs=["phi", "psi"],
        stored_cv_names=["phi", "psi"],
        fes_cfg={"burnin_fraction": 0.1},
    )
    assert payload is not None
    assert out_json.is_file()
    # The payload counts rungs from the rows, so a single-rung dump says so.
    assert payload["n_replicas"] == 1
    assert len(payload["samples"]) == len(rows)


def test_try_write_all_replicas_cv_dump_skips_when_there_is_nothing_to_write() -> None:
    """No samples, or fewer than the two CVs the 2-D density needs."""
    assert (
        try_write_all_replicas_cv_dump(
            [],
            out_json=Path("unused.json"),
            dump_cvs=["phi", "psi"],
            stored_cv_names=["phi", "psi"],
            fes_cfg={},
        )
        is None
    )
    rows = [
        ReplicaCVSample(replica_idx=0, mc_step=i, cv=(float(i),), explore_bias_kbt=0.0)
        for i in range(5)
    ]
    assert (
        try_write_all_replicas_cv_dump(
            rows,
            out_json=Path("unused.json"),
            dump_cvs=["phi"],
            stored_cv_names=["phi"],
            fes_cfg={},
        )
        is None
    )
    assert stored_replica0_cv_names(["psi"], ["d1"]) == ["psi", "d1"]

"""Tests for MDD free energy landscape estimation."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from tps_cofolding.evaluation.fes_histogram import compute_fes_1d, compute_fes_2d
from tps_cofolding.evaluation.mdd_fes import (
    compute_ligand_rmsd_after_superposition,
    compute_protein_ligand_contacts,
    compute_rg_ca,
    estimate_target_fes,
)


def test_compute_fes_1d_bimodal_has_two_minima() -> None:
    rng = np.random.default_rng(0)
    samples = np.concatenate(
        [rng.normal(-2.0, 0.35, 5000), rng.normal(2.0, 0.35, 5000)]
    )
    centres, fes = compute_fes_1d(samples, n_bins=40, kbt=1.0)
    finite = np.isfinite(fes)
    assert finite.sum() >= 10
    low_bins = centres[finite][fes[finite] < 0.5]
    assert np.any(low_bins < -0.5)
    assert np.any(low_bins > 0.5)


def test_compute_pli_cvs_on_synthetic_trajectory() -> None:
    import mdtraj as md

    top = md.Topology()
    prot_chain = top.add_chain()
    for _ in range(4):
        res = top.add_residue("ALA", prot_chain)
        top.add_atom("CA", md.element.carbon, res)

    lig_chain = top.add_chain()
    lig_res = top.add_residue("LIG", lig_chain)
    top.add_atom("C1", md.element.carbon, lig_res)
    top.add_atom("C2", md.element.carbon, lig_res)

    xyz = np.zeros((10, 6, 3), dtype=np.float32)
    for frame in range(10):
        xyz[frame, :4, 0] = np.linspace(0.0, 0.05 * frame, 4)
        xyz[frame, 4:, 0] = 1.0 + 0.1 * frame
    traj = md.Trajectory(xyz=xyz, topology=top)

    rg = compute_rg_ca(traj)
    assert rg.shape == (10,)
    rmsd = compute_ligand_rmsd_after_superposition(traj)
    assert rmsd.shape == (10,)
    assert rmsd[0] == pytest.approx(0.0, abs=1e-6)
    contacts = compute_protein_ligand_contacts(traj, cutoff_nm=0.5)
    assert contacts.shape == (10,)
    assert contacts[0] >= 0.0


def test_native_holo_cv_values_synthetic(tmp_path: Path) -> None:
    import mdtraj as md

    from tps_cofolding.data.mdd_catalog import LigandSpec, MddTarget
    from tps_cofolding.evaluation.mdd_fes import native_holo_cv_values

    top = md.Topology()
    prot_chain = top.add_chain()
    for _ in range(6):
        res = top.add_residue("ALA", prot_chain)
        top.add_atom("CA", md.element.carbon, res)

    lig_chain = top.add_chain()
    lig_res = top.add_residue("LIG", lig_chain)
    top.add_atom("C1", md.element.carbon, lig_res)
    top.add_atom("C2", md.element.carbon, lig_res)

    xyz = np.zeros((1, 8, 3), dtype=np.float32)
    xyz[0, 4:, 0] = 1.2
    traj = md.Trajectory(xyz=xyz, topology=top)
    traj.save_pdb(str(tmp_path / "demo.pdb"))

    target = MddTarget(
        name="demo",
        complex_dir=".",
        gro_path=".",
        pdb_path="demo.pdb",
        n_chains=2,
        n_res=6,
        n_ligands=1,
        chain_sequences={"A": "AAAAAA"},
        ligands=[LigandSpec(chain_id="B", resname="LIG")],
        trajectories=[],
    )

    with patch("tps_cofolding.evaluation.mdd_fes.find_target", return_value=target):
        rmsd_nm, n_contacts = native_holo_cv_values(
            "demo",
            ("ligand_rmsd", "ligand_contacts"),
            repo_root=tmp_path,
            structures_dir=".",
        )
    assert rmsd_nm == pytest.approx(0.0, abs=1e-6)
    assert 0.0 <= n_contacts < 10_000


def test_native_holo_cv_values_2nq6_when_data_present() -> None:
    from tps_cofolding.evaluation.mdd_fes import native_holo_cv_values

    repo = Path(__file__).resolve().parents[1]
    zenodo = repo / "data" / "external" / "mdd_zenodo" / "extracted"
    if not zenodo.is_dir() or not any(zenodo.iterdir()):
        pytest.skip("MDD Zenodo archive not downloaded")

    rmsd_nm, n_contacts = native_holo_cv_values(
        "2nq6",
        ("ligand_rmsd", "ligand_contacts"),
        repo_root=repo,
    )
    assert rmsd_nm == pytest.approx(0.0, abs=1e-5)
    assert 0.0 < n_contacts < 500


def test_estimate_target_fes_writes_artifacts(tmp_path: Path) -> None:
    from tps_cofolding.data.mdd_catalog import LigandSpec, MddTarget, TrajectoryRef
    from tps_cofolding.evaluation.fes_smoothing import compute_multimethod_fes
    from tps_cofolding.evaluation.mdd_fes import TargetCvSamples, TargetFesResult, save_fes_artifacts

    samples = TargetCvSamples(
        target_name="demo",
        rg=np.linspace(0.5, 1.0, 200),
        ligand_rmsd=np.linspace(0.0, 0.3, 200),
        ligand_contacts=np.linspace(0.0, 20.0, 200),
        n_frames=200,
        n_trajectories=1,
    )
    x_vals = samples.ligand_rmsd
    y_vals = samples.ligand_contacts
    bundle = compute_multimethod_fes(
        x_vals,
        y_vals,
        n_bins=20,
        kbt=1.0,
        methods=("histogram", "kde", "gpr"),
    )
    result = TargetFesResult(
        target_name="demo",
        cv_x="ligand_rmsd",
        cv_y="ligand_contacts",
        x_centres=bundle.x_centres,
        y_centres=bundle.y_centres,
        fes_2d=bundle.fes_2d,
        fes_x=bundle.fes_x,
        fes_y=bundle.fes_y,
        kbt=1.0,
        n_frames=200,
        fes_2d_kde=bundle.fes_2d_kde,
        fes_x_kde=bundle.fes_x_kde,
        fes_y_kde=bundle.fes_y_kde,
        fes_2d_gpr=bundle.fes_2d_gpr,
        fes_x_gpr=bundle.fes_x_gpr,
        fes_y_gpr=bundle.fes_y_gpr,
        fes_2d_gpr_std=bundle.fes_2d_gpr_std,
        fes_x_gpr_std=bundle.fes_x_gpr_std,
        fes_y_gpr_std=bundle.fes_y_gpr_std,
        methods=bundle.methods,
    )
    save_fes_artifacts(result, tmp_path, samples=samples, bundle=bundle)
    assert (tmp_path / "fes_ligand_rmsd_ligand_contacts.npz").is_file()
    assert (tmp_path / "fes_ligand_rmsd_ligand_contacts.png").is_file()
    assert (tmp_path / "fes_ligand_rmsd_ligand_contacts_compare.png").is_file()
    data = np.load(tmp_path / "fes_ligand_rmsd_ligand_contacts.npz")
    assert "fes_2d_kde" in data
    assert "fes_2d_gpr" in data
    assert "fes_2d_gpr_std" in data


def test_estimate_target_fes_from_catalog_when_zenodo_present(tmp_path: Path) -> None:
    from tps_cofolding.data.mdd_catalog import build_catalog

    repo = Path(__file__).resolve().parents[1]
    zenodo = repo / "data" / "external" / "mdd_zenodo" / "extracted"
    if not zenodo.is_dir() or not any(zenodo.iterdir()):
        pytest.skip("MDD Zenodo archive not downloaded")

    targets = [t for t in build_catalog(repo_root=repo, write_pdbs=False) if t.trajectories]
    if not targets:
        pytest.skip("No MDD trajectories on disk")
    target = targets[0]
    traj_path = repo / target.trajectories[0].path
    if not traj_path.is_file() or traj_path.stat().st_size == 0:
        pytest.skip("Trajectory file missing or empty")

    result = estimate_target_fes(
        target,
        repo_root=repo,
        output_dir=tmp_path,
        stride=50,
        max_frames_per_traj=100,
        n_bins=20,
    )
    assert result.n_frames > 0


def test_native_boltz_cv_values_self_rmsd_zero() -> None:
    from tps_cofolding.evaluation.mdd_fes import native_boltz_cv_values

    native = np.random.default_rng(0).normal(size=(100, 3))
    with patch(
        "tps_cofolding.evaluation.asbs_sampler_evaluator.compute_generated_cv_samples",
        return_value={"ligand_rmsd": np.array([0.0]), "ligand_contacts": np.array([42.0])},
    ):
        rmsd_nm, n_contacts = native_boltz_cv_values(
            native,
            ("ligand_rmsd", "ligand_contacts"),
            topo_npz="/fake/topo.npz",
        )
    assert rmsd_nm == pytest.approx(0.0, abs=1e-12)
    assert n_contacts == pytest.approx(42.0)


def test_save_fes_artifacts_persists_cv_reference(tmp_path: Path) -> None:
    from tps_cofolding.evaluation.mdd_fes import TargetFesResult, save_fes_artifacts

    result = TargetFesResult(
        target_name="demo",
        cv_x="ligand_rmsd",
        cv_y="ligand_contacts",
        x_centres=np.linspace(1.0, 1.5, 5),
        y_centres=np.linspace(100.0, 200.0, 5),
        fes_2d=np.zeros((5, 5)),
        fes_x=np.zeros(5),
        fes_y=np.zeros(5),
        kbt=1.0,
        n_frames=10,
    )
    save_fes_artifacts(result, tmp_path, cv_reference="boltz_x1")
    data = np.load(tmp_path / "fes_ligand_rmsd_ligand_contacts.npz", allow_pickle=True)
    assert str(data["cv_reference"]) == "boltz_x1"


REPO = Path(__file__).resolve().parents[1]
MDD_PREP = REPO / "cache/boltz_prep/mdd"
MDD_X1 = REPO / "cache/bm_targets/mdd/1a9u_native_x1.npz"


@pytest.mark.skipif(
    not MDD_PREP.joinpath("boltz_prep_1a9u/processed/all_atom_inventory.pkl").is_file(),
    reason="1a9u MDD boltz prep cache missing",
)
@pytest.mark.skipif(not MDD_X1.is_file(), reason="1a9u native X1 cache missing")
def test_native_boltz_cv_values_1a9u_when_data_present() -> None:
    from tps_cofolding.evaluation.mdd_fes import (
        native_boltz_cv_values,
        resolve_mdd_boltz_topology,
    )

    zenodo = REPO / "data" / "external" / "mdd_zenodo" / "extracted"
    if not zenodo.is_dir() or not any(zenodo.iterdir()):
        pytest.skip("MDD Zenodo archive not downloaded")

    _bundle, topo_npz, native_ang = resolve_mdd_boltz_topology("1a9u", repo_root=REPO)
    rmsd_nm, n_contacts = native_boltz_cv_values(
        native_ang,
        ("ligand_rmsd", "ligand_contacts"),
        topo_npz=topo_npz,
    )
    assert rmsd_nm == pytest.approx(0.0, abs=1e-4)
    assert n_contacts >= 0.0


@pytest.mark.skipif(
    not MDD_PREP.joinpath("boltz_prep_1a9u/processed/all_atom_inventory.pkl").is_file(),
    reason="1a9u MDD boltz prep cache missing",
)
def test_collect_target_cvs_boltz_x1_vs_mdtraj_mismatch_1a9u() -> None:
    from tps_cofolding.data.mdd_catalog import find_target
    from tps_cofolding.evaluation.mdd_fes import collect_target_cvs, collect_target_cvs_boltz_x1

    zenodo = REPO / "data" / "external" / "mdd_zenodo" / "extracted"
    if not zenodo.is_dir() or not any(zenodo.iterdir()):
        pytest.skip("MDD Zenodo archive not downloaded")

    target = find_target("1a9u", repo_root=REPO)
    mdtraj_samples = collect_target_cvs(
        target,
        repo_root=REPO,
        stride=100,
        max_frames_per_traj=20,
    )
    boltz_samples = collect_target_cvs_boltz_x1(
        target,
        repo_root=REPO,
        stride=100,
        max_frames_per_traj=20,
    )
    assert boltz_samples.n_frames > 0
    assert np.all(np.isfinite(boltz_samples.ligand_rmsd))
    assert np.all(boltz_samples.ligand_contacts >= 0.0)
    assert float(np.median(boltz_samples.ligand_rmsd)) > float(np.median(mdtraj_samples.ligand_rmsd))

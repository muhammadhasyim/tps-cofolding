"""Tests for GB99dms free energy landscape estimation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tps_cofolding.evaluation.fes_histogram import compute_fes_1d, compute_fes_2d
from tps_cofolding.evaluation.gb99dms_fes import (
    collect_target_cvs,
    compute_rg_ca,
    compute_rmsd_ca,
    estimate_target_fes,
    resolve_repo_path,
)
from tps_cofolding.data.gb99dms_catalog import build_catalog


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _gb99dms_structures_available() -> bool:
    root = _repo_root()
    structures = root / "third_party" / "GB99dms" / "structures"
    return structures.is_dir() and any(structures.rglob("*.pdb"))


def test_compute_fes_1d_bimodal_has_two_minima() -> None:
    rng = np.random.default_rng(0)
    samples = np.concatenate(
        [rng.normal(-2.0, 0.35, 5000), rng.normal(2.0, 0.35, 5000)]
    )
    centres, fes = compute_fes_1d(samples, n_bins=40, kbt=1.0)
    finite = np.isfinite(fes)
    assert finite.sum() >= 10
    # Two low-free-energy regions near ±2
    low_bins = centres[finite][fes[finite] < 0.5]
    assert np.any(low_bins < -0.5)
    assert np.any(low_bins > 0.5)


def test_compute_fes_2d_single_well_minimum_near_origin() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(0.0, 0.5, 4000)
    y = rng.normal(0.0, 0.5, 4000)
    x_centres, y_centres, fes = compute_fes_2d(x, y, n_bins_x=25, n_bins_y=25, kbt=1.0)
    iy, ix = np.unravel_index(np.nanargmin(fes), fes.shape)
    assert abs(x_centres[ix]) < 0.4
    assert abs(y_centres[iy]) < 0.4


def test_compute_rg_ca_and_rmsd_ca_on_synthetic_trajectory() -> None:
    import mdtraj as md

    top = md.Topology()
    chain = top.add_chain()
    for _ in range(5):
        res = top.add_residue("ALA", chain)
        top.add_atom("CA", md.element.carbon, res)
    xyz = np.zeros((20, 5, 3), dtype=np.float32)
    for frame in range(20):
        xyz[frame, :, 0] = np.linspace(0.0, 0.4 * frame, 5)
    traj = md.Trajectory(xyz=xyz, topology=top)
    rg = compute_rg_ca(traj)
    assert rg.shape == (20,)
    assert np.all(rg >= 0.0)
    rmsd = compute_rmsd_ca(traj, reference_frame=0)
    assert rmsd.shape == (20,)
    assert rmsd[0] == pytest.approx(0.0, abs=1e-6)


def test_collect_target_cvs_from_catalog_when_zenodo_present() -> None:
    if not _gb99dms_structures_available():
        pytest.skip("third_party/GB99dms structures not checked out")
    targets = build_catalog(repo_root=_repo_root())
    trp = next(t for t in targets if t.name == "trp_cage_conf1")
    if not trp.trajectories:
        pytest.skip("Zenodo trajectories not downloaded")
    repo = _repo_root()
    cvs = collect_target_cvs(
        trp,
        repo_root=repo,
        stride=50,
        max_frames_per_traj=200,
    )
    assert cvs.rg.shape[0] == cvs.rmsd.shape[0]
    assert cvs.rg.shape[0] > 0
    assert np.all(np.isfinite(cvs.rg))
    assert np.all(np.isfinite(cvs.rmsd))


def test_estimate_target_fes_writes_artifacts(tmp_path: Path) -> None:
    if not _gb99dms_structures_available():
        pytest.skip("third_party/GB99dms structures not checked out")
    targets = build_catalog(repo_root=_repo_root())
    trp = next(t for t in targets if t.name == "trp_cage_conf1")
    if not trp.trajectories:
        pytest.skip("Zenodo trajectories not downloaded")
    result = estimate_target_fes(
        trp,
        repo_root=_repo_root(),
        output_dir=tmp_path,
        stride=100,
        max_frames_per_traj=100,
        n_bins=20,
    )
    assert (tmp_path / "fes_rg_rmsd.npz").is_file()
    assert (tmp_path / "fes_rg_rmsd.png").is_file()
    assert (tmp_path / "fes_rg_rmsd_compare.png").is_file()
    data = np.load(tmp_path / "fes_rg_rmsd.npz")
    assert "fes_2d_kde" in data
    assert "fes_2d_gpr" in data
    assert result.fes_2d.shape[0] > 0


def test_resolve_repo_path() -> None:
    repo = _repo_root()
    rel = "third_party/GB99dms/README.md"
    resolved = resolve_repo_path(rel, repo_root=repo)
    if not resolved.is_file():
        pytest.skip("third_party/GB99dms not checked out")
    assert resolved.is_file()

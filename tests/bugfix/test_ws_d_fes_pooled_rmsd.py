"""Workstream D bugfix tests for gb99dms_fes.py and mdd_fes.py pooled RMSD."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import mdtraj as md
import numpy as np
import pytest

from tps_cofolding.data.mdd_catalog import LigandSpec, MddTarget, TrajectoryRef
from tps_cofolding.evaluation import gb99dms_fes, mdd_fes


def _ca_topology(n_ca: int = 4) -> md.Topology:
    top = md.Topology()
    chain = top.add_chain()
    for _ in range(n_ca):
        res = top.add_residue("ALA", chain)
        top.add_atom("CA", md.element.carbon, res)
    return top


def _minimal_traj(n_frames: int = 3) -> md.Trajectory:
    top = _ca_topology()
    xyz = np.random.default_rng(0).random((n_frames, top.n_atoms, 3)).astype(np.float32)
    return md.Trajectory(xyz=xyz, topology=top)


def test_gb99dms_collect_target_cvs_threads_global_ca_reference() -> None:
    """Second trajectory RMSD must use frame-0 CA from the first trajectory."""
    traj_a = _minimal_traj()
    traj_b = _minimal_traj()
    target = SimpleNamespace(
        name="demo",
        trajectories=[
            TrajectoryRef(kind="xtc", path="a.xtc", topology="top.pdb"),
            TrajectoryRef(kind="xtc", path="b.xtc", topology="top.pdb"),
        ],
    )
    captured_refs: list[object | None] = []

    def _track_rmsd(traj, *, reference_frame=0, reference_ca_traj=None):
        captured_refs.append(reference_ca_traj)
        return np.zeros(traj.n_frames, dtype=np.float64)

    with patch(
        "tps_cofolding.evaluation.gb99dms_fes.load_trajectory",
        side_effect=[traj_a, traj_b],
    ), patch(
        "tps_cofolding.evaluation.gb99dms_fes.compute_rg_ca",
        return_value=np.zeros(traj_a.n_frames),
    ), patch(
        "tps_cofolding.evaluation.gb99dms_fes.compute_rmsd_ca",
        side_effect=_track_rmsd,
    ):
        gb99dms_fes.collect_target_cvs(target)

    assert len(captured_refs) == 2
    assert captured_refs[0] is not None
    assert captured_refs[1] is captured_refs[0]


def test_mdd_collect_target_cvs_threads_global_trajectory_reference() -> None:
    """Second trajectory ligand RMSD must use frame 0 of the first trajectory."""
    traj_a = _minimal_traj()
    traj_b = _minimal_traj()
    target = MddTarget(
        name="demo",
        complex_dir=".",
        gro_path=".",
        pdb_path="demo.pdb",
        n_chains=2,
        n_res=4,
        n_ligands=1,
        chain_sequences={"A": "AAAA"},
        ligands=[LigandSpec(chain_id="B", resname="LIG")],
        trajectories=[
            TrajectoryRef(kind="xtc", path="a.xtc", topology="top.pdb"),
            TrajectoryRef(kind="xtc", path="b.xtc", topology="top.pdb"),
        ],
    )
    captured_refs: list[object | None] = []

    def _track_lig_rmsd(traj, *, reference_frame=0, reference_traj=None):
        captured_refs.append(reference_traj)
        return np.zeros(traj.n_frames, dtype=np.float64)

    with patch(
        "tps_cofolding.evaluation.mdd_fes.load_trajectory",
        side_effect=[traj_a, traj_b],
    ), patch(
        "tps_cofolding.evaluation.mdd_fes.compute_rg_ca",
        return_value=np.zeros(traj_a.n_frames),
    ), patch(
        "tps_cofolding.evaluation.mdd_fes.compute_protein_ligand_contacts",
        return_value=np.zeros(traj_a.n_frames),
    ), patch(
        "tps_cofolding.evaluation.mdd_fes.compute_ligand_rmsd_after_superposition",
        side_effect=_track_lig_rmsd,
    ):
        mdd_fes.collect_target_cvs(target)

    assert len(captured_refs) == 2
    assert captured_refs[0] is not None
    assert captured_refs[1] is captured_refs[0]

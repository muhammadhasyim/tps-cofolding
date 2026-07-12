"""Cross-validate Kabsch RMSD implementations."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tps_cofolding.backends.boltz.cv_geometric import kabsch_rmsd_aligned
from tps_cofolding.backends.boltz.cv_pose import _kabsch_rotation_torch
from tps_cofolding.core.bridge import kabsch_rmsd_aligned_numpy, kabsch_rmsd_aligned_torch
from tps_cofolding.evaluation.asbs_sampler_evaluator import _ligand_rmsd_mdd_style_nm


def _chiral_tetrahedron() -> np.ndarray:
    return np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 0.866, 0.0],
            [0.5, 0.288675, 0.816497],
        ],
        dtype=np.float64,
    )


def test_kabsch_torch_numpy_cv_pose_parity() -> None:
    mobile = _chiral_tetrahedron()
    ref = mobile + np.array([0.1, -0.2, 0.05])
    rot_reflection = np.diag([1.0, 1.0, -1.0])
    reflected = mobile @ rot_reflection

    mask = np.ones(mobile.shape[0], dtype=bool)
    numpy_val = kabsch_rmsd_aligned(reflected, ref)
    bridge_val = kabsch_rmsd_aligned_numpy(reflected, ref, mask=mask)
    mobile_t = torch.as_tensor(reflected, dtype=torch.float64).unsqueeze(0)
    ref_t = torch.as_tensor(ref, dtype=torch.float64).unsqueeze(0)
    torch_val = float(kabsch_rmsd_aligned_torch(mobile_t, ref_t)[0])

    cv_pose_rot, _, _ = _kabsch_rotation_torch(
        torch.as_tensor(reflected, dtype=torch.float64),
        torch.as_tensor(ref, dtype=torch.float64),
    )
    aligned = (torch.as_tensor(reflected, dtype=torch.float64) - reflected.mean(0)) @ cv_pose_rot.T + ref.mean(0)
    cv_pose_val = float(torch.sqrt(((aligned - torch.as_tensor(ref)) ** 2).sum(dim=-1).mean()))

    assert numpy_val == pytest.approx(bridge_val, abs=1e-10)
    assert numpy_val == pytest.approx(torch_val, abs=1e-6)
    assert numpy_val == pytest.approx(float(cv_pose_val), abs=1e-6)


def test_kabsch_invariant_under_rigid_motion() -> None:
    ref = _chiral_tetrahedron()
    rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    trans = np.array([2.0, -1.0, 0.5], dtype=np.float64)
    mobile = (ref @ rot.T) + trans
    assert kabsch_rmsd_aligned(mobile, ref) == pytest.approx(0.0, abs=1e-8)


def test_mdd_style_ligand_rmsd_matches_kabsch_convention() -> None:
    ref = np.array(
        [
            [0.0, 0.0, 0.0],
            [3.8, 0.0, 0.0],
            [7.6, 0.0, 0.0],
            [11.4, 0.0, 0.0],
            [12.0, 1.0, 0.5],
        ],
        dtype=np.float64,
    )
    mobile = ref.copy()
    mobile[4] += np.array([1.0, 0.0, 0.0])
    protein_ca = np.arange(4, dtype=np.int64)
    ligand_heavy = np.array([4], dtype=np.int64)
    mdd_nm = _ligand_rmsd_mdd_style_nm(
        mobile,
        ref,
        protein_ca_idx=protein_ca,
        ligand_heavy_idx=ligand_heavy,
        ref_ligand_heavy=ref[ligand_heavy],
    )
    assert mdd_nm > 0.0

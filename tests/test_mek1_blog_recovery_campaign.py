"""The ligand pose collective variables are in nm on the path of a run.

Runs scale ``ligand_rmsd`` and ``ligand_pocket_dist`` from Å to nm (``scale_distance_to_nm=True``), so kernel widths
written in Å are given in campaigns as their nm equivalents.
"""

from __future__ import annotations

from tps_cofolding.cvs.registry import _ANGSTROM_TO_NM, _NM_DISTANCE_CV_TYPES


# 0.03 Å kernel width on pose CVs after the study-path 0.1 Å→nm scale.
POSE_SIGMA_NM = 0.03 * _ANGSTROM_TO_NM
POSE_SIGMA_MIN_NM = 0.01 * _ANGSTROM_TO_NM


def test_ligand_pose_cvs_are_nm_on_the_oneopes_study_path() -> None:
    assert _ANGSTROM_TO_NM == 0.1
    assert "ligand_rmsd" in _NM_DISTANCE_CV_TYPES
    assert "ligand_pocket_dist" in _NM_DISTANCE_CV_TYPES
    assert POSE_SIGMA_NM == 0.003
    assert POSE_SIGMA_MIN_NM == 0.001

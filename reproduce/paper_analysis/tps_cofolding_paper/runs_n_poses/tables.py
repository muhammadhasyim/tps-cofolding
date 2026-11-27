"""What is particular to the three Runs N' Poses complexes in the spreading of their score.

The complexes are those of the landscape table (``rnp_8a3a``, ``rnp_8cjg``, ``rnp_8c3u``), sampled by one cell
each. Their plane is (similarity to the training poses, ligand RMSD to the crystal); the similarity is the stored
column ``sucos_shape_pocket_qcov``, the product of the shape term of the nearest training pose and that pose's
pocket coverage.
"""
from __future__ import annotations

__all__ = ["COLUMNS", "FINAL_STATES", "TARGETS"]

#: The complexes, by their name in the index of all cells.
TARGETS = ("rnp_8a3a", "rnp_8cjg", "rnp_8c3u")

#: Stored columns of a cell that the score is rebuilt from.
COLUMNS = {"score": "sucos_shape_pocket_qcov", "rmsd": "ligand_rmsd_xtal", "coverage": "pocket_qcov",
           "reference": "sucos_ref", "shape": "sucos_shape"}

#: Where the spreading changes which states a landscape has (by the name its products carry). For 8A3A the states
#: with keys S1, S2 and S3 are three levels of the score of one pose, the crystal pose: they become state 1, the
#: pose turned by 26 degrees (key S4) becomes state 2, and no string is left between the two levels. ``states``
#: maps the key of each final state to its number, ``merged`` the keys that are levels of another state.
FINAL_STATES: dict[str, dict] = {
    "rnp_8a3a_kyr": {"states": {"S1": "1", "S4": "2"}, "merged": {"S2": "S1", "S3": "S1"}, "strings": False},
}

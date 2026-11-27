"""What is particular to the paper in the audit of ligand handedness: which ligands, which centres, which cells."""
from __future__ import annotations

__all__ = ["AURODOX", "CENSUS"]

#: The antibiotic of the EF-Tu complex: its chemical component, the cell of independent generation whose draws
#: are audited (below the tree of EF-Tu cells), every how many stored draws one is taken, its crystal copy among
#: the fetched crystal references (the ligand of 1HA3, in the atom order of the model's structures) and the plane
#: whose representative structures are audited as well.
AURODOX = {
    "ligand": "MAU",
    "target": "eftu_aurodox",
    "method": "iid",
    "stride": 25,
    "reference": ("eftu_switch", "eftu_aurodox_mau_1HA3.npz"),
    "reference_array": "lig_ref",
    "plane": "aurodox-antibiotic",
}

#: The Runs N' Poses ligands with one stereocentre that the model generates in both configurations: per target
#: (as in the index of all cells) the atom name of the centre, the configuration of the crystal ligand, and the
#: configuration that the representative of state 1 carries (its sign is the one counted as that label). The
#: states are told apart by the ligand RMSD to the crystal at the ridges of the landscape, the cuts of
#: :data:`tps_cofolding_paper.landscapes.REGIONS`.
CENSUS = {
    "rnp_8cjg": {"centre": "C02", "reference": "S", "state_1": "R"},
    "rnp_8c3u": {"centre": "C10", "reference": "S", "state_1": "R"},
}

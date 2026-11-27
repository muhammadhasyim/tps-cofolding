"""p38alpha with SB203580 and 4-FPP (``p38_sb2_gg5``).

The plane is the one of the two-site cell ``p38_sb2_gg5``: both collective variables belong to 4-FPP (CCD code GG5),
the ligand with two crystal sites in 2P5A, scored against

- ``ligand_rmsd_xtal`` (x): copy B of 2P5A, the ATP site, and
- ``ligand_rmsd_site2_xtal`` (y): copy C of 2P5A, the lipid pocket.

SB203580 (SB2) sits in the ATP site in every state of the route and is only carried along by the force field. Each
CV is the symmetry-corrected heavy-atom RMSD of GG5 to its crystal pose after a Kabsch fit of the binding-site
backbone (the crystal-pose collective variable of ``tps_cofolding.cvs.crystal_pose``, softmin temperature 0.1 Å).
The string is the route 1 -> T1-3-0 -> 3 of ``p38_sb2_gg5.json``: 4-FPP leaves the lipid pocket by 13 Å.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from tps_cofolding.adiabatic_mapping import cvs as CV
from tps_cofolding.forcefields.structure import read_heavy_atoms, residue_names
from tps_cofolding_paper.adiabatic_mapping.systems import System, matching_refs, state_structures, string_of
from tps_cofolding_paper.settings import PaperPaths

RMSD_SOFTMIN_TAU_A = 0.1
N_PROT = 2833
LIGAND_NAMES = ("SB2", "GG5")


def make_rmsd_cv(ref_npz: Path):
    """Differentiable ``f(x (n, 3) Å) -> Å``: symmetry-corrected ligand RMSD to the crystal copy of ``ref_npz``."""
    z = np.load(ref_npz, allow_pickle=False)
    site_idx = torch.as_tensor(np.asarray(z["site_idx"], dtype=np.int64))
    site_ref = torch.as_tensor(np.asarray(z["site_ref"], dtype=np.float64))
    lig_idx = torch.as_tensor(np.asarray(z["lig_idx"], dtype=np.int64))
    lig_ref_perms = torch.as_tensor(np.asarray(z["lig_ref"], dtype=np.float64)[np.asarray(z["perms"], dtype=np.int64)])

    def f(x: torch.Tensor) -> torch.Tensor:
        mobile = x[site_idx]
        target = site_ref.to(device=x.device, dtype=x.dtype)
        c_m, c_t = mobile.mean(dim=0), target.mean(dim=0)
        p, q = mobile - c_m, target - c_t
        u, _, vh = torch.linalg.svd(p.T @ q)
        d = torch.linalg.det(vh.T @ u.T).sign()
        one, zero = torch.ones((), dtype=x.dtype, device=x.device), torch.zeros((), dtype=x.dtype, device=x.device)
        corr = torch.stack([torch.stack([one, zero, zero]), torch.stack([zero, one, zero]), torch.stack([zero, zero, d])])
        rot = vh.T @ corr @ u.T
        lig = (x[lig_idx] - c_m) @ rot.T + c_t
        msd = (lig.unsqueeze(0) - lig_ref_perms.to(device=x.device, dtype=x.dtype)).square().sum(dim=-1).mean(dim=-1)
        rmsd = torch.sqrt(msd + 1e-12)
        w = torch.softmax(-rmsd / RMSD_SOFTMIN_TAU_A, dim=-1)
        return (w * rmsd).sum(dim=-1)

    return f, np.asarray(z["lig_idx"], dtype=np.int64)


def p38_sb2_gg5(paths: PaperPaths) -> System:
    """p38alpha–SB203580–4-FPP from state 1 to state 3 (both small molecules are in the force field)."""
    LS = paths.landscape_dir
    tpl = LS / "structures/p38_sb2_gg5_S1.cif"
    atoms, x1 = read_heavy_atoms(tpl)
    names = residue_names(tpl)
    f_x, lig_x = make_rmsd_cv(paths.xtal_ref("twosite_p38_sb2_gg5", "reference_copy_B.npz"))  # ATP site
    f_y, lig_y = make_rmsd_cv(paths.xtal_ref("twosite_p38_sb2_gg5", "reference_copy_C.npz"))  # lipid pocket
    gg5 = np.flatnonzero(np.array(names) == "GG5")
    if not (np.array_equal(gg5, lig_x) and np.array_equal(gg5, lig_y)):
        raise ValueError("4-FPP heavy-atom slots of the template do not match the crystal references")
    if [n for n in names[N_PROT:] if n not in LIGAND_NAMES] or len(names) != 2878:
        raise ValueError("unexpected template: protein then SB2 then GG5 expected")
    cv = CV.make_cvs([f_x, f_y])
    path = string_of(LS / "p38_sb2_gg5.json", [(1, 3)])
    doc = json.load((LS / "p38_sb2_gg5.json").open())
    ts = next(e for e in doc["edges"] if str(e["from"]) == "1" and str(e["to"]) == "3")["transition_states"][0]["k"]
    refs = matching_refs(state_structures(paths, "p38_sb2_gg5"), atoms, cv)
    return System(
        name="p38_sb2_gg5",
        template=tpl,
        atoms=atoms,
        cv=cv,
        cv_names=["4-FPP RMSD to ATP-site pose (Å)", "4-FPP RMSD to lipid-pocket pose (Å)"],
        path=path,
        marks={"1": 0, "T": int(ts), "3": len(path) - 1},
        medoid=x1,
        pool=paths.pool("matrix_cells", "p38_sb2_gg5"),
        refs=refs,
        ligand="GG5",
        backends=("amber",),
    )

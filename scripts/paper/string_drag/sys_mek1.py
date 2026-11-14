"""System builder for the MAP2K1–FZC complex (mek1, PDB 7XLP) for string dragging."""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import torch

from scripts.paper.string_drag import cvs as CV
from scripts.paper.string_drag.systems import CELLS, INS, LS, REPO, _string, read_cif

XTAL_REF_NPZ = REPO / "cache/xtal_refs/hero_mek1_fzc_7xlp/reference.npz"
NATIVE_HEAVY_NPZ = REPO / "cache/bm_targets/hero/mek1_fzc_7xlp_bound_heavy_native_x1.npz"
POCKET_RADIUS_A = 6.0
RMSD_SOFTMIN_TAU_A = 0.1


def make_mek1_cv_funcs(atoms: list[tuple[int, str, str, str]]):
    """Build differentiable PyTorch CV callables ``(f_x, f_y)`` in Å for heavy-atom coords ``(n, 3)``.

    - ``f_x`` (``ligand_rmsd_xtal``): symmetry-corrected heavy-atom RMSD (Å) of FZC to the 7XLP crystal
      pose after proper Kabsch superposition of the binding-site backbone (N, CA, C, O of resolved
      receptor residues within 4.0 Å of the crystal ligand), combined across ligand graph automorphisms
      with a softmin of temperature ``0.1 Å`` (matching ``XtalPoseEvaluator._rmsd``).
    - ``f_y`` (``ligand_pocket_dist``): Euclidean distance (Å) between the unweighted centroid of ligand
      heavy atoms and the unweighted centroid of pocket Cα atoms (protein residues with at least one
      heavy atom within 6.0 Å of any ligand heavy atom in the bound native reference ``X_1*``, matching
      ``PoseCVIndexer`` + ``_ligand_pocket_distance_from_coords`` before ``cv_registry``'s 0.1 nm scaling).
    """
    z_xtal = np.load(XTAL_REF_NPZ, allow_pickle=False)
    site_idx = np.asarray(z_xtal["site_idx"], dtype=np.int64)
    site_ref = np.asarray(z_xtal["site_ref"], dtype=np.float64)
    lig_idx = np.asarray(z_xtal["lig_idx"], dtype=np.int64)
    lig_ref = np.asarray(z_xtal["lig_ref"], dtype=np.float64)
    perms = np.asarray(z_xtal["perms"], dtype=np.int64)

    z_nat = np.load(NATIVE_HEAVY_NPZ, allow_pickle=False)
    ref_coords = np.asarray(z_nat["x1"], dtype=np.float64)
    if ref_coords.ndim == 3:
        ref_coords = ref_coords[0]

    prot_idx = np.asarray([i for i, a in enumerate(atoms) if a[1] != "LIG"], dtype=np.int64)
    lig_heavy_idx = np.asarray([i for i, a in enumerate(atoms) if a[1] == "LIG"], dtype=np.int64)
    if not np.array_equal(lig_heavy_idx, lig_idx):
        raise ValueError("Ligand heavy-atom indices from template CIF do not match crystal reference.")

    diff = ref_coords[prot_idx, None, :] - ref_coords[None, lig_heavy_idx, :]
    d2_min = np.einsum("ijk,ijk->ij", diff, diff).min(axis=1)
    touching_res = {atoms[int(i)][0] for i in prot_idx[d2_min <= POCKET_RADIUS_A * POCKET_RADIUS_A]}
    pocket_ca_idx = np.asarray(
        [i for i, a in enumerate(atoms) if a[1] != "LIG" and a[0] in touching_res and a[2] == "CA"],
        dtype=np.int64,
    )

    site_idx_t = torch.as_tensor(site_idx, dtype=torch.long)
    site_ref_t = torch.as_tensor(site_ref, dtype=torch.float64)
    lig_idx_t = torch.as_tensor(lig_idx, dtype=torch.long)
    lig_ref_perms_t = torch.as_tensor(lig_ref[perms], dtype=torch.float64)  # (P, m, 3)
    pocket_ca_t = torch.as_tensor(pocket_ca_idx, dtype=torch.long)

    def f_x(x: torch.Tensor) -> torch.Tensor:
        mobile = x[site_idx_t]
        target = site_ref_t.to(device=x.device, dtype=x.dtype)
        c_m = mobile.mean(dim=0)
        c_t = target.mean(dim=0)
        p = mobile - c_m
        q = target - c_t
        h = p.T @ q
        u, _, vh = torch.linalg.svd(h)
        d = torch.linalg.det(vh.T @ u.T).sign()
        one = torch.ones((), dtype=x.dtype, device=x.device)
        zero = torch.zeros((), dtype=x.dtype, device=x.device)
        corr = torch.stack([
            torch.stack([one, zero, zero]),
            torch.stack([zero, one, zero]),
            torch.stack([zero, zero, d]),
        ])
        rot = vh.T @ corr @ u.T
        lig_aligned = (x[lig_idx_t] - c_m) @ rot.T + c_t
        ref_p = lig_ref_perms_t.to(device=x.device, dtype=x.dtype)
        msd = (lig_aligned.unsqueeze(0) - ref_p).square().sum(dim=-1).mean(dim=-1)
        rmsd = torch.sqrt(msd + 1e-12)
        w = torch.softmax(-rmsd / RMSD_SOFTMIN_TAU_A, dim=-1)
        return (w * rmsd).sum(dim=-1)

    def f_y(x: torch.Tensor) -> torch.Tensor:
        lig_com = x[lig_idx_t].mean(dim=0)
        site_com = x[pocket_ca_t].mean(dim=0)
        return torch.linalg.norm(lig_com - site_com)

    return f_x, f_y


def mek1() -> dict:
    """System builder for MAP2K1–FZC (mek1) matching the contract of ``systems.chignolin``."""
    tpl = LS / "structures/mek1_S1.cif"
    atoms, x1 = read_cif(tpl)
    f_x, f_y = make_mek1_cv_funcs(atoms)
    cv = CV.make_cvs([f_x, f_y])
    path = _string("mek1", [(1, 2)])
    refs = []
    for f in sorted(glob.glob(str(LS / "structures/mek1_*.cif"))) + sorted(glob.glob(str(INS / "mek1_*.cif"))):
        a, x = read_cif(f)
        if a == atoms:
            refs.append((Path(f).stem, cv(x)[0], x))
    pool = sorted(glob.glob(str(CELLS / "mek1/iid/checkpoints/step_*/structures/r000_w*.cif")))
    return {
        "name": "mek1",
        "template": tpl,
        "atoms": atoms,
        "cv": cv,
        "cv_names": ["Ligand crystal RMSD (Å)", "Ligand–pocket Cα distance (Å)"],
        "path": path,
        "marks": {"1": 0, "2": len(path) - 1},
        "medoid": x1,
        "pool": pool,
        "refs": refs,
        "ligand": "FZC",
        "backends": ("amber",),
    }

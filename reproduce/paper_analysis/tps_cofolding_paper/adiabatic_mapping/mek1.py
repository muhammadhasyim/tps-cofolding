"""MAP2K1 with the inhibitor FZC (PDB 7XLP): the ligand's RMSD to its crystal pose against its distance from the pocket."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from tps_cofolding.adiabatic_mapping import cvs as CV
from tps_cofolding.forcefields.structure import read_heavy_atoms
from tps_cofolding_paper.adiabatic_mapping.systems import System, matching_refs, state_structures, string_of
from tps_cofolding_paper.settings import PaperPaths

POCKET_RADIUS_A = 6.0
RMSD_SOFTMIN_TAU_A = 0.1


def make_mek1_cv_funcs(atoms: list[tuple[int, str, str, str]], xtal_ref_npz: Path, native_heavy_npz: Path):
    """Build differentiable PyTorch CV callables ``(f_x, f_y)`` in Å for heavy-atom coords ``(n, 3)``.

    - ``f_x`` (``ligand_rmsd_xtal``): symmetry-corrected heavy-atom RMSD (Å) of FZC to the 7XLP crystal
      pose after proper Kabsch superposition of the binding-site backbone (N, CA, C, O of resolved
      receptor residues within 4.0 Å of the crystal ligand), combined across ligand graph automorphisms
      with a softmin of temperature ``0.1 Å`` (as the sampler's crystal-pose collective variable).
    - ``f_y`` (``ligand_pocket_dist``): Euclidean distance (Å) between the unweighted centroid of ligand
      heavy atoms and the unweighted centroid of pocket Cα atoms (protein residues with at least one
      heavy atom within 6.0 Å of any ligand heavy atom in the bound native reference structure, as the
      sampler's pocket-distance collective variable, here in Å).

    ``xtal_ref_npz``: the crystal reference of the complex (binding-site and ligand atoms, automorphisms);
    ``native_heavy_npz``: the heavy atoms of the bound native structure in the model's order.
    """
    z_xtal = np.load(xtal_ref_npz, allow_pickle=False)
    site_idx = np.asarray(z_xtal["site_idx"], dtype=np.int64)
    site_ref = np.asarray(z_xtal["site_ref"], dtype=np.float64)
    lig_idx = np.asarray(z_xtal["lig_idx"], dtype=np.int64)
    lig_ref = np.asarray(z_xtal["lig_ref"], dtype=np.float64)
    perms = np.asarray(z_xtal["perms"], dtype=np.int64)

    z_nat = np.load(native_heavy_npz, allow_pickle=False)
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


def mek1(paths: PaperPaths) -> System:
    """MAP2K1–FZC from state 1 (the crystal pose) to state 2 of its landscape."""
    LS = paths.landscape_dir
    tpl = LS / "structures/mek1_S1.cif"
    atoms, x1 = read_heavy_atoms(tpl)
    f_x, f_y = make_mek1_cv_funcs(atoms, paths.xtal_ref("hero_mek1_fzc_7xlp", "reference.npz"),
                                  paths.bm_target("hero", "mek1_fzc_7xlp_bound_heavy_native_x1.npz"))
    cv = CV.make_cvs([f_x, f_y])
    path = string_of(LS / "mek1.json", [(1, 2)])
    refs = matching_refs(state_structures(paths, "mek1"), atoms, cv)
    return System(
        name="mek1",
        template=tpl,
        atoms=atoms,
        cv=cv,
        cv_names=["Ligand crystal RMSD (Å)", "Ligand–pocket Cα distance (Å)"],
        path=path,
        marks={"1": 0, "2": len(path) - 1},
        medoid=x1,
        pool=paths.pool("matrix_cells", "mek1"),
        refs=refs,
        ligand="FZC",
        backends=("amber",),
    )

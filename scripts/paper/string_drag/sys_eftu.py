"""System builder for nucleotide-free EF-Tu (target 'cryptic') for string-drag calculations."""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import torch

from scripts.paper.string_drag import cvs as CV
from scripts.paper.string_drag.systems import CELLS, INS, LS, REPO, _string, read_cif

APO_REF_NPZ = REPO / "cache/bm_targets/pilot/cryptic_apo_native_x1.npz"

# G-domain core residues (residues 6..198 inclusive; 193 C-alpha atoms) used for Kabsch superposition.
G_DOMAIN_RES = tuple(range(6, 199))

# 30 aurodox/kirromycin cryptic-pocket residues used to measure C-alpha RMSD after G-domain alignment.
POCKET_RES = (
    91, 95, 115, 116, 119, 120, 122, 123, 124, 125,
    158, 159, 160, 319, 321, 323, 324, 325, 326, 341,
    342, 343, 383, 384, 385, 387, 392, 394, 395, 396,
)

# Boltz atom-window block size; live sampler coordinates for cryptic (3,127 heavy atoms) are padded to 3,136.
WINDOW_ATOMS = 32


def kabsch_align_measure_rmsd(
    x: torch.Tensor,
    ref: torch.Tensor,
    align_idx: torch.Tensor,
    measure_idx: torch.Tensor,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Differentiable Kabsch RMSD (in Å): superpose on align_idx, evaluate RMSD on measure_idx."""
    x_aln = x.index_select(0, align_idx)
    r_aln = ref.index_select(0, align_idx)
    c_x = x_aln.mean(dim=0)
    c_r = r_aln.mean(dim=0)
    p = x_aln - c_x
    q = r_aln - c_r
    h = p.T @ q
    u, _s, vh = torch.linalg.svd(h)
    v = vh.T
    ut = u.T
    d = torch.sign(torch.linalg.det(v @ ut))
    d = torch.where(d == 0, torch.ones_like(d), d)
    ones = torch.ones_like(d)
    rot = (v * torch.stack([ones, ones, d])) @ ut

    x_meas = x.index_select(0, measure_idx)
    r_meas = ref.index_select(0, measure_idx)
    aligned_meas = (x_meas - c_x) @ rot.T + c_r
    msd = ((aligned_meas - r_meas).pow(2).sum(dim=-1)).mean()
    return torch.sqrt(msd + eps)


def rmsd_to_apo_cv(atoms: list[tuple[int, str, str, str]], ref_coords: np.ndarray | None = None):
    """Build differentiable f_x(x) -> scalar Tensor (Å) for cryptic 'rmsd_to_apo'."""
    if ref_coords is None:
        with np.load(APO_REF_NPZ) as data:
            ref_arr = np.asarray(data["x1"], dtype=np.float64)
            if ref_arr.ndim == 3:
                ref_arr = ref_arr[0]
    else:
        ref_arr = np.asarray(ref_coords, dtype=np.float64)

    if ref_arr.shape != (len(atoms), 3):
        raise ValueError(f"Expected reference shape {(len(atoms), 3)}, got {ref_arr.shape}")

    g_set = set(G_DOMAIN_RES)
    p_set = set(POCKET_RES)
    align_indices = [i for i, (res_num, _res_name, atom_name, _elem) in enumerate(atoms) if atom_name == "CA" and res_num in g_set]
    measure_indices = [i for i, (res_num, _res_name, atom_name, _elem) in enumerate(atoms) if atom_name == "CA" and res_num in p_set]

    if len(align_indices) != len(G_DOMAIN_RES):
        raise ValueError(f"Expected {len(G_DOMAIN_RES)} G-domain CA atoms, found {len(align_indices)}")
    if len(measure_indices) != len(POCKET_RES):
        raise ValueError(f"Expected {len(POCKET_RES)} pocket CA atoms, found {len(measure_indices)}")

    ref_t = torch.tensor(ref_arr, dtype=torch.float64)
    align_idx = torch.tensor(align_indices, dtype=torch.long)
    measure_idx = torch.tensor(measure_indices, dtype=torch.long)

    def f(x: torch.Tensor) -> torch.Tensor:
        return kabsch_align_measure_rmsd(
            x,
            ref_t.to(device=x.device, dtype=x.dtype),
            align_idx.to(device=x.device),
            measure_idx.to(device=x.device),
        )

    return f


def rg_cv(n_atoms: int, window_padded: bool = True):
    """Build differentiable f_y(x) -> scalar Tensor (Å) for cryptic heavy-atom radius of gyration.

    In the live sampler (`_kernel_build.py` for benchmark 'pilot'), `radius_of_gyration_from_coords`
    is called without `atom_mask` on the centered window-padded coordinate tensor of length
    `n_pad = ((n_atoms - 1) // 32 + 1) * 32 = 3136` (where the 9 trailing padded rows are at the
    origin, matching the centered real-atom centroid). Thus the sampler's stored `rg` divides the
    sum of squared distances from the heavy-atom centroid by `n_pad = 3136` rather than `3127`.
    """
    denom = float(((n_atoms - 1) // WINDOW_ATOMS + 1) * WINDOW_ATOMS) if window_padded else float(n_atoms)

    def f(x: torch.Tensor) -> torch.Tensor:
        c = x.mean(dim=0)
        sq = (x - c).pow(2).sum(dim=-1).sum() / denom
        return torch.sqrt(sq + 1e-12)

    return f


def eftu_apo() -> dict:
    """System builder for nucleotide-free EF-Tu ('cryptic'), matching the contract of `systems.chignolin()`."""
    tpl = LS / "structures/cryptic_S1.cif"
    atoms, x1 = read_cif(tpl)
    cv = CV.make_cvs([rmsd_to_apo_cv(atoms), rg_cv(len(atoms), window_padded=True)])
    path = _string("cryptic", [(1, 2), (2, 3)])
    refs = []
    for f in sorted(glob.glob(str(LS / "structures/cryptic_*.cif"))) + sorted(glob.glob(str(INS / "cryptic_*.cif"))):
        a, x = read_cif(f)
        if [q[2] for q in a] == [q[2] for q in atoms]:
            refs.append((Path(f).stem, cv(x)[0], x))
    pool = sorted(glob.glob(str(CELLS / "cryptic/iid/checkpoints/step_*/structures/r000_w*.cif")))
    return {
        "name": "eftu_apo",
        "template": tpl,
        "atoms": atoms,
        "cv": cv,
        "cv_names": ["Pocket Cα RMSD to apo (Å)", "Radius of gyration (Å)"],
        "path": path,
        "marks": {"1": 0, "2": 59, "3": len(path) - 1},
        "medoid": x1,
        "pool": pool,
        "refs": refs,
        "ligand": None,
        "backends": ("amber", "amaro"),
    }

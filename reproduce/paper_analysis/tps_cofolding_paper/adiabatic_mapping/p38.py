"""Ligand-free p38α (``p38_apo``, the Tyr35 gate) along its string.

The two collective variables held are the sampler's own pocket-opening CVs (here in Å, as the string is stored):
- ``rmsd_to_lipid_open`` (x-axis): heavy-atom RMSD (Å) of the C-lobe lipid-pocket lining residues to the
  lipid-open reference (``bm_targets/twosite/p38_lipid_open_native_x1.npz``) after Kabsch superposition on the
  C-lobe frame.
- ``rmsd_to_atp_holo`` (y-axis): heavy-atom RMSD (Å) of the ATP-site lining residues to the ATP-site holo reference
  (``bm_targets/twosite/p38_atp_holo_native_x1.npz``) after Kabsch superposition on the N-lobe/hinge frame.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from tps_cofolding.adiabatic_mapping import cvs as CV
from tps_cofolding.forcefields.structure import read_heavy_atoms
from tps_cofolding_paper.adiabatic_mapping.systems import System, matching_refs, state_structures, string_of
from tps_cofolding_paper.settings import PaperPaths


def template(paths: PaperPaths) -> Path:
    return paths.landscape_dir / "structures/p38_apo_S1.cif"


#: Model residue numbers (UniProt - 3) for the two pocket-opening RMSD CVs, as in the run definitions of the
#: ligand-free p38α cells (``reproduce/campaigns/p38_two_site``).
LIPID_ALIGN_RESIDUES: tuple[tuple[int, int], ...] = (
    (110, 185),
    (200, 226),
    (260, 285),
    (296, 320),
)
LIPID_MEASURE_RESIDUES: tuple[int, ...] = (
    188, 189, 194, 195, 229, 233, 239, 243, 246, 247, 248, 256, 288, 289, 290, 291, 293,
)

ATP_ALIGN_RESIDUES: tuple[tuple[int, int], ...] = (
    (10, 28),
    (38, 47),
    (52, 70),
    (74, 80),
    (85, 100),
    (108, 160),
)
ATP_MEASURE_RESIDUES: tuple[int, ...] = (
    32, 35, 48, 50, 72, 81, 83, 101, 102, 103, 104, 105, 106, 165,
)

#: Model residue number of Tyr35 (UniProt Q16539 Tyr35 = model residue 32, offset +3).
TYR35_MODEL_RESIDUE = 32


def _residue_selection_indices(
    atoms: list[tuple[int, str, str, str]],
    align_ranges: tuple[tuple[int, int], ...],
    measure_residues: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return 1D long index tensors ``(align_idx, measure_idx)`` for heavy atoms in the given residue sets."""
    resnum = np.array([int(a[0]) for a in atoms], dtype=np.int64)
    align_mask = np.zeros(len(atoms), dtype=bool)
    for lo, hi in align_ranges:
        align_mask |= (resnum >= lo) & (resnum <= hi)
    measure_mask = np.isin(resnum, measure_residues)
    align_idx = torch.as_tensor(np.flatnonzero(align_mask), dtype=torch.long)
    measure_idx = torch.as_tensor(np.flatnonzero(measure_mask), dtype=torch.long)
    if align_idx.numel() < 3 or measure_idx.numel() < 1:
        raise ValueError(
            f"Selection requires >=3 align atoms and >=1 measure atom; got {align_idx.numel()}, {measure_idx.numel()}"
        )
    return align_idx, measure_idx


def _make_align_measure_rmsd_cv(
    ref_coords_ang: np.ndarray,
    align_idx: torch.Tensor,
    measure_idx: torch.Tensor,
):
    """Build a differentiable PyTorch callable ``x (n, 3) Å -> scalar RMSD (Å)``.

    Superposes ``x[align_idx]`` onto ``ref[align_idx]`` via Kabsch SVD (with proper
    reflection handling det(R) = +1) and computes the heavy-atom RMSD on ``measure_idx``.
    The same quantity as ``tps_cofolding.cvs.alignment.kabsch_rmsd_align_measure_torch``, in Å.
    """
    ref_t = torch.as_tensor(np.asarray(ref_coords_ang, dtype=np.float64), dtype=torch.float64)
    a_idx = align_idx.to(dtype=torch.long)
    m_idx = measure_idx.to(dtype=torch.long)

    ref_align = ref_t.index_select(0, a_idx)
    ref_centre = ref_align.mean(dim=0)
    ref_align_c = ref_align - ref_centre
    ref_measure_c = ref_t.index_select(0, m_idx) - ref_centre

    def cv_fn(x: torch.Tensor) -> torch.Tensor:
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x, dtype=torch.float64)
        ya0 = ref_align_c.to(device=x.device, dtype=x.dtype)
        ym0 = ref_measure_c.to(device=x.device, dtype=x.dtype)
        ai = a_idx.to(device=x.device)
        mi = m_idx.to(device=x.device)

        xa = x.index_select(0, ai)
        xc = xa.mean(dim=0)
        xa0 = xa - xc

        h = xa0.T @ ya0
        u, _, vh = torch.linalg.svd(h)
        det = torch.linalg.det(vh.T @ u.T)
        d = torch.where(det < 0.0, -torch.ones_like(det), torch.ones_like(det))
        s = torch.stack([torch.ones_like(d), torch.ones_like(d), d])
        rot_row = (u * s) @ vh

        xm_aligned_c = (x.index_select(0, mi) - xc) @ rot_row
        diff = xm_aligned_c - ym0
        return torch.sqrt((diff * diff).sum(dim=-1).mean())

    return cv_fn


@lru_cache(maxsize=1)
def _cached_template_and_fns(paths: PaperPaths):
    atoms, x1 = read_heavy_atoms(template(paths))
    ref_lipid = np.load(paths.bm_target("twosite", "p38_lipid_open_native_x1.npz"))["x1"][0].astype(np.float64)
    ref_atp = np.load(paths.bm_target("twosite", "p38_atp_holo_native_x1.npz"))["x1"][0].astype(np.float64)
    if ref_lipid.shape != x1.shape or ref_atp.shape != x1.shape:
        raise ValueError(
            f"Reference shapes {ref_lipid.shape}, {ref_atp.shape} do not match template {x1.shape}"
        )

    lipid_align_idx, lipid_measure_idx = _residue_selection_indices(
        atoms, LIPID_ALIGN_RESIDUES, LIPID_MEASURE_RESIDUES
    )
    atp_align_idx, atp_measure_idx = _residue_selection_indices(
        atoms, ATP_ALIGN_RESIDUES, ATP_MEASURE_RESIDUES
    )

    f_lipid = _make_align_measure_rmsd_cv(ref_lipid, lipid_align_idx, lipid_measure_idx)
    f_atp = _make_align_measure_rmsd_cv(ref_atp, atp_align_idx, atp_measure_idx)

    ix = {(a[0], a[2]): i for i, a in enumerate(atoms)}
    chi1_quad = tuple(ix[(TYR35_MODEL_RESIDUE, name)] for name in ("N", "CA", "CB", "CG"))
    return atoms, x1, f_lipid, f_atp, chi1_quad


def rmsd_to_lipid_open(x: torch.Tensor, paths: PaperPaths) -> torch.Tensor:
    """Differentiable ``rmsd_to_lipid_open`` CV in Å for heavy-atom coordinates ``x`` (n, 3)."""
    _, _, f_lipid, _, _ = _cached_template_and_fns(paths)
    return f_lipid(x)


def rmsd_to_atp_holo(x: torch.Tensor, paths: PaperPaths) -> torch.Tensor:
    """Differentiable ``rmsd_to_atp_holo`` CV in Å for heavy-atom coordinates ``x`` (n, 3)."""
    _, _, _, f_atp, _ = _cached_template_and_fns(paths)
    return f_atp(x)


def tyr35_chi1(x: torch.Tensor, paths: PaperPaths) -> torch.Tensor:
    """Differentiable χ1 torsion (N-CA-CB-CG, degrees in [-180, 180]) of Tyr35 (model residue 32)."""
    if not isinstance(x, torch.Tensor):
        x = torch.as_tensor(x, dtype=torch.float64)
    _, _, _, _, (i_n, i_ca, i_cb, i_cg) = _cached_template_and_fns(paths)
    p0, p1, p2, p3 = x[i_n], x[i_ca], x[i_cb], x[i_cg]
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1n = b1 / torch.linalg.norm(b1)
    v = b0 - torch.dot(b0, b1n) * b1n
    w = b2 - torch.dot(b2, b1n) * b1n
    cos_phi = torch.dot(v, w)
    sin_phi = torch.dot(torch.linalg.cross(b1n, v), w)
    return torch.rad2deg(torch.atan2(sin_phi, cos_phi))


def p38_apo(paths: PaperPaths) -> System:
    """Ligand-free p38α from state 1 to state 2 of its landscape."""
    atoms, x1, f_lipid, f_atp, _ = _cached_template_and_fns(paths)
    cv = CV.make_cvs([f_lipid, f_atp])
    path = string_of(paths.landscape_dir / "p38_apo.json", [(1, 2)])
    refs = matching_refs(state_structures(paths, "p38_apo"), atoms, cv)
    return System(
        name="p38_apo",
        template=template(paths),
        atoms=atoms,
        cv=cv,
        cv_names=["rmsd_to_lipid_open (Å)", "rmsd_to_atp_holo (Å)"],
        path=path,
        marks={"1": 0, "2": len(path) - 1},
        medoid=x1.copy(),
        pool=paths.pool("matrix_cells", "p38_apo"),
        refs=refs,
        ligand=None,
        backends=("amber", "amaro"),
    )

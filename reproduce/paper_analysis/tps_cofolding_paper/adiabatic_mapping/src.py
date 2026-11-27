"""Src kinase (``src``): a straight line from the model's single basin to the active-like crystal.

The model's landscape on this plane has one basin and therefore no string, so the walk is not a string of the
model. It is the straight line in the plane of the sampler's two collective variables,

    rmsd_to_dfg_in    C-alpha RMSD (Å) of alphaC and the activation segment (model residues 221-240, 321-353) to 2SRC
    rmsd_to_dfg_out   the same to 1Y57

both after superposing the C-alpha atoms of the kinase core (186-220, 241-320, 354-440), exactly as in the run
definitions of the Src cells (c-Src numbering = model + 81). The line runs from
the basin, (0.59, 7.77) Å, to its mirror image, (7.77, 0.59) Å: as close to 1Y57 as the basin is to 2SRC. The two
crystals are 7.88 Å apart on these atoms, so every point of the line satisfies the triangle inequality, and the end
stops short of zero RMSD, where the gradient of an RMSD is not defined.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch

from tps_cofolding.adiabatic_mapping import cvs as CV
from tps_cofolding.forcefields.structure import read_heavy_atoms
from tps_cofolding_paper.adiabatic_mapping.systems import System
from tps_cofolding_paper.settings import PaperPaths

ALIGN = ((186, 220), (241, 320), (354, 440))
MEASURE = ((221, 240), (321, 353))
N_POINTS = 61  # 0.17 Å of the plane per step, the density of the other strings


def _ca_rmsd_cv(ref_ca: np.ndarray, align_idx: np.ndarray, measure_idx: np.ndarray, ref_align: np.ndarray, ref_measure: np.ndarray):
    """x (n, 3) Å -> C-alpha RMSD (Å) on ``measure_idx`` after the Kabsch fit of ``align_idx`` onto the reference."""
    del ref_ca
    a_idx = torch.as_tensor(align_idx, dtype=torch.long)
    m_idx = torch.as_tensor(measure_idx, dtype=torch.long)
    ra = torch.as_tensor(ref_align, dtype=torch.float64)
    centre = ra.mean(0)
    ra0 = ra - centre
    rm0 = torch.as_tensor(ref_measure, dtype=torch.float64) - centre

    def cv_fn(x: torch.Tensor) -> torch.Tensor:
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x, dtype=torch.float64)
        xa = x.index_select(0, a_idx)
        xc = xa.mean(0)
        u, _s, vh = torch.linalg.svd((xa - xc).T @ ra0.to(x.dtype))
        det = torch.linalg.det(vh.T @ u.T)
        d = torch.where(det < 0.0, -torch.ones_like(det), torch.ones_like(det))
        rot = (u * torch.stack([torch.ones_like(d), torch.ones_like(d), d])) @ vh
        diff = (x.index_select(0, m_idx) - xc) @ rot - rm0.to(x.dtype)
        return torch.sqrt((diff * diff).sum(-1).mean())

    return cv_fn


@lru_cache(maxsize=1)
def _built(paths: PaperPaths):
    atoms, x1 = read_heavy_atoms(paths.landscape_dir / "structures/kinase_S1.cif")
    z = np.load(paths.experiment_ensemble_dir / "kinase__iid.npz")  # C-alpha references of 2SRC and 1Y57
    resn = [int(r) for r in z["resn"]]
    ca_of = {int(a[0]): i for i, a in enumerate(atoms) if a[2] == "CA"}
    fns = []
    for state in ("2SRC", "1Y57"):
        ref = {r: z[f"ref_{state}"][k].astype(np.float64) for k, r in enumerate(resn) if z[f"refmask_{state}"][k]}

        def sel(spans, ref=ref):
            return [r for lo, hi in spans for r in range(lo, hi + 1) if r in ref and r in ca_of]

        al, me = sel(ALIGN), sel(MEASURE)
        fns.append(_ca_rmsd_cv(None, np.array([ca_of[r] for r in al]), np.array([ca_of[r] for r in me]),
                               np.array([ref[r] for r in al]), np.array([ref[r] for r in me])))
    return atoms, x1, fns


def path_line(start: np.ndarray, n: int = N_POINTS) -> np.ndarray:
    """The straight line from ``start`` = (a, b) to its mirror image (b, a), n points."""
    a, b = float(start[0]), float(start[1])
    w = np.linspace(0.0, 1.0, n)[:, None]
    return (1 - w) * np.array([[a, b]]) + w * np.array([[b, a]])


def src(paths: PaperPaths) -> System:
    atoms, x1, fns = _built(paths)
    cv = CV.make_cvs(fns)
    s1 = cv(x1)[0]
    path = path_line(np.array([0.59, 7.77]))
    return System(name="src", template=paths.landscape_dir / "structures/kinase_S1.cif", atoms=atoms, cv=cv,
                  cv_names=["αC and activation segment, RMSD to 2SRC (Å)", "αC and activation segment, RMSD to 1Y57 (Å)"],
                  path=path, marks={"1": 0, "1Y57": len(path) - 1}, medoid=x1.copy(),
                  pool=paths.pool("matrix_cells", "kinase"), refs=[("kinase_S1", s1, x1)], ligand=None, backends=("amber",))

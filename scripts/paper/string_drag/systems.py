"""The systems that are dragged: string, starting structures, collective variables and model reference structures."""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np

from scripts.paper.string_drag import cvs as CV

REPO = Path(__file__).resolve().parents[3]
LS = REPO / "outputs/analysis/landscape_states"
INS = REPO / "outputs/analysis/paper_insets/structures"
CELLS = REPO / "outputs/ablation_5x11_af3"


def read_cif(path):
    """Heavy atoms of a dumped mmCIF in file order: [(residue number, residue name, atom name, element)], coords (Å)."""
    import gemmi

    st = gemmi.read_structure(str(path))
    st.remove_hydrogens()
    atoms, xyz = [], []
    for ch in st[0]:
        pol = any(gemmi.find_tabulated_residue(r.name).is_amino_acid() for r in ch)
        for r in ch:
            for a in r:
                atoms.append((r.seqid.num, r.name if pol else "LIG", a.name, a.element.name))
                xyz.append(a.pos.tolist())
    return atoms, np.array(xyz)


def _string(doc: str, edges) -> np.ndarray:
    d = json.load((LS / f"{doc}.json").open())
    out = []
    for a, b in edges:
        e = next(e for e in d["edges"] if str(e["from"]) == str(a) and str(e["to"]) == str(b))
        xy = np.array(e["string_xy"])
        out.append(xy if not out else xy[1:])
    return np.concatenate(out)


def chignolin() -> dict:
    tpl = LS / "structures/chignolin_S1.cif"
    atoms, x1 = read_cif(tpl)
    ix = {(a[0], a[2]): i for i, a in enumerate(atoms)}
    cv = CV.make_cvs([CV.distance(ix[(3, "N")], ix[(7, "O")]), CV.distance(ix[(3, "N")], ix[(8, "O")])])
    path = _string("chignolin_mis", [(1, 2), (2, "M")])
    refs = []
    for f in sorted(glob.glob(str(LS / "structures/chignolin_*.cif"))) + sorted(glob.glob(str(INS / "chignolin_*.cif"))):
        a, x = read_cif(f)
        if [q[2] for q in a] == [q[2] for q in atoms]:
            refs.append((Path(f).stem, cv(x)[0], x))
    pool = sorted(glob.glob(str(CELLS / "chignolin/iid/checkpoints/step_*/structures/r000_w*.cif")))
    return {"name": "chignolin", "template": tpl, "atoms": atoms, "cv": cv, "cv_names": ["Asp3 N–Gly7 O (Å)", "Asp3 N–Thr8 O (Å)"],
            "path": path, "marks": {"1": 0, "2": 59, "m": len(path) - 1}, "medoid": x1, "pool": pool, "refs": refs,
            "ligand": None, "backends": ("amaro", "amber")}


def _lazy(module: str, func: str):
    def build() -> dict:
        import importlib

        return getattr(importlib.import_module(f"scripts.paper.string_drag.{module}"), func)()

    return build


SYSTEMS = {"chignolin": chignolin, "mek1": _lazy("sys_mek1", "mek1"), "p38_apo": _lazy("sys_p38", "p38_apo"),
           "eftu_apo": _lazy("sys_eftu", "eftu_apo")}


def starts(sysd: dict, n: int) -> list[np.ndarray]:
    """The representative structure of the first state and the n - 1 dumped structures nearest the first string point."""
    cand = []
    for f in sysd["pool"]:
        a, x = read_cif(f)
        if len(a) == len(sysd["atoms"]):
            cand.append((float(np.linalg.norm(sysd["cv"](x)[0] - sysd["path"][0])), f, x))
    cand.sort(key=lambda t: t[0])
    return [sysd["medoid"]] + [c[2] for c in cand[: n - 1]]

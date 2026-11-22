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
EX = REPO / "outputs/analysis/eftu_expanded_20261101"  # the EF-Tu planes of the paper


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


def walk(doc: Path, steps, key: str = "string_xy") -> np.ndarray:
    """One continuous walk over the edges of a landscape document: ``steps`` are (from, to) or (from, to, forward);
    an edge walked backward is reversed and the point shared by two consecutive edges is kept once. ``key`` is
    "string_xy" (the points) or "F" (the model's -ln p at those points)."""
    d = json.load(Path(doc).open())
    out = []
    for step in steps:
        a, b, fwd = (*step, True)[:3]
        e = next(e for e in d["edges"] if _same(e["from"], a) and _same(e["to"], b))
        v = np.array(e[key], dtype=float)
        v = v if fwd else v[::-1]
        out.append(v if not out else v[1:])
    return np.concatenate(out)


#: where the model's own -ln p along each dragged walk is stored (document, steps)
MODEL_F = {"chignolin": (LS / "chignolin_mis.json", [(1, 2), (2, "M")]), "mek1": (LS / "mek1.json", [(1, 2)]),
           "p38_apo": (LS / "p38_apo.json", [(1, 2)]),
           "p38_sb2_gg5": (LS / "p38_sb2_gg5.json", [(1, 3)]), "eftu_apo": (LS / "cryptic.json", [(1, 2), (2, 3)]),
           "eftu_gnp_switch": (EX / "gnp-switch.json", [(2, 3)]),
           "eftu_gdp_couple": (EX / "gdp-couple.json", [(1, 3, False), (1, 2), (2, 4)]),
           "eftu_gdp_open4": (EX / "gdp-couple.json", [(1, 3, False), (1, 2), (2, 4)]),
           "eftu_ternary": (EX / "ternary-trna.json", [(1, 2)]),
           # the aurodox route branches: one independent walk per path number of aurodox-antibiotic_route.json
           "eftu_aurodox": (EX / "aurodox-antibiotic.json", [(2, 3), (3, 4), (4, 8), (7, 8, False)]),
           "eftu_aurodox_b2": (EX / "aurodox-antibiotic.json", [(3, 5)]),
           "eftu_aurodox_b3": (EX / "aurodox-antibiotic.json", [(1, 4, False)]),
           "eftu_aurodox_b4": (EX / "aurodox-antibiotic.json", [(4, 6)]),
           "eftu_aurodox_b5": (EX / "aurodox-antibiotic.json", [(4, 10)]),
           "rnp_8a3a_kyr": (LS / "rnp_8a3a_kyr.json", [(1, 2)]), "rnp_8c3u_t9c_b1": (LS / "rnp_8c3u_t9c.json", [(1, 2)]),
           "rnp_8c3u_t9c_b2": (LS / "rnp_8c3u_t9c.json", [(1, 3)]), "rnp_8cjg_uv3": (LS / "rnp_8cjg_uv3.json", [(1, 2)])}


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


def _lazy(module: str, func: str, *args):
    def build() -> dict:
        import importlib

        return getattr(importlib.import_module(f"scripts.paper.string_drag.{module}"), func)(*args)

    return build


class _Systems(dict):
    """The builders by name; a built system also carries ``model_F``, the model's -ln p along its walk (or None)."""

    def __getitem__(self, name):
        build = super().__getitem__(name)

        def with_model_f() -> dict:
            S = build()
            if "model_F" not in S:
                S["model_F"] = None
                if name in MODEL_F:
                    doc, steps = MODEL_F[name]
                    try:
                        f = np.array([np.nan if v is None else v for v in walk_raw(doc, steps)], dtype=float)
                        S["model_F"] = f if len(f) == len(S["path"]) else None
                    except (OSError, StopIteration, KeyError):
                        pass
            return S

        return with_model_f


def walk_raw(doc: Path, steps) -> list:
    """Like ``walk`` for "F", keeping missing values (None) as they are stored."""
    d = json.load(Path(doc).open())
    out: list = []
    for step in steps:
        a, b, fwd = (*step, True)[:3]
        e = next(e for e in d["edges"] if _same(e["from"], a) and _same(e["to"], b))
        v = list(e["F"]) if fwd else list(e["F"])[::-1]
        out += v if not out else v[1:]
    return out


def _same(x, y) -> bool:
    try:
        return float(x) == float(y)
    except (TypeError, ValueError):
        return str(x) == str(y)


SYSTEMS = _Systems({"chignolin": chignolin, "mek1": _lazy("sys_mek1", "mek1"), "p38_apo": _lazy("sys_p38", "p38_apo"),
                    "p38_sb2_gg5": _lazy("sys_p38_lig", "p38_sb2_gg5"),  # 4-FPP in the lipid pocket, SB203580 in the ATP site
                    "eftu_apo": _lazy("sys_eftu", "eftu_apo"),
                    "src": _lazy("sys_src", "src"),  # a line from the single basin to 1Y57, not a model string
                    "eftu_gnp_switch": _lazy("sys_eftu_nuc", "eftu_gnp_switch"),
                    "eftu_gdp_couple": _lazy("sys_eftu_nuc", "eftu_gdp_couple"),
                    # the same string with the RMSDs to the open crystal held as well (22 Nov 2026)
                    "eftu_gdp_open4": _lazy("sys_eftu_nuc", "eftu_gdp_open4"),
                    "eftu_gdp_open4_rev": _lazy("sys_eftu_nuc", "eftu_gdp_open4_rev"),  # from the open end backwards
                    "eftu_ternary": _lazy("sys_eftu_lig", "eftu_ternary"),
                    "eftu_aurodox": _lazy("sys_eftu_lig", "eftu_aurodox", 1),
                    **{f"eftu_aurodox_b{k}": _lazy("sys_eftu_lig", "eftu_aurodox", k) for k in (2, 3, 4, 5)},
                    # Runs N' Poses: the exact score held in a band (exact_band.py, run_exact.py), 15 Nov 2026
                    **{w: _lazy("sys_rnp", "build", w) for w in ("rnp_8a3a_kyr", "rnp_8c3u_t9c_b1", "rnp_8c3u_t9c_b2", "rnp_8cjg_uv3")}})


def starts(sysd: dict, n: int) -> list[np.ndarray]:
    """The representative structure of the first state and the n - 1 dumped structures nearest the first string point.

    The ranking of the pool is kept in outputs/analysis/string_drag_20261113/<name>/starts.json (reading a few thousand
    mmCIF files takes minutes), keyed by the first string point and the size of the pool.
    """
    if sysd.get("starts_xyz") is not None:  # a system that names its own starts (structures that are in no CIF pool)
        return [np.asarray(x, dtype=float) for x in sysd["starts_xyz"][:n]]
    cache = REPO / "outputs/analysis/string_drag_20261113" / sysd["name"] / "starts.json"
    key = {"first_point": [round(float(v), 6) for v in sysd["path"][0]], "pool": len(sysd["pool"])}
    ranked = None
    if cache.exists():
        d = json.loads(cache.read_text())
        if d.get("key") == key:
            ranked = d["ranked"]
    if ranked is None:
        cand = []
        for f in sysd["pool"]:
            a, x = read_cif(f)
            if len(a) == len(sysd["atoms"]):
                cand.append((float(np.linalg.norm(sysd["cv"](x)[0] - sysd["path"][0])), f))
        cand.sort(key=lambda t: t[0])
        ranked = [[d, str(f)] for d, f in cand[:64]]
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({"key": key, "ranked": ranked}, indent=1))
    return [sysd["medoid"]] + [read_cif(f)[1] for _, f in ranked[: n - 1]]

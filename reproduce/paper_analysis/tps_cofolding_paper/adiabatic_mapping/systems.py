"""The systems that are dragged: string, starting structures, collective variables and model reference structures.

A system is built from a :class:`~tps_cofolding_paper.settings.PaperPaths`. Its string comes from a landscape
document (JSON) of the paper's analysis: ``edges`` between states, each with ``string_xy`` (the points of the string
in the plane of the two collective variables) and ``F`` (the model's landscape at those points).
"""
from __future__ import annotations

import glob
import importlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from tps_cofolding.adiabatic_mapping import cvs as CV
from tps_cofolding.forcefields.amber import AmberInputs
from tps_cofolding.forcefields.structure import read_heavy_atoms
from tps_cofolding_paper.settings import PaperPaths

#: Histidine protonation of EF-Tu (chain A, 403 residues), fixed so that every structure of every EF-Tu input is
#: scored with the same protein Hamiltonian.
EFTU_HISTIDINE_VARIANTS = {
    "9": "HID", "17": "HID", "20": "HID", "65": "HID", "74": "HID", "77": "HID",
    "83": "HID", "117": "HID", "181": "HIE", "271": "HID", "311": "HID", "329": "HID",
}


@dataclass
class System:
    """One dragged system.

    ``template``: mmCIF of the first state (topology). ``atoms``: its heavy atoms. ``cv``: heavy atoms (n, 3) Å ->
    (values, Jacobian). ``path`` (P, m): the string. ``marks``: label -> string index of the states. ``medoid``:
    the representative structure of the first state (start 0). ``pool``: files of generated structures from which
    further starts are taken. ``refs``: (label, cv values, coords) of representative model structures.
    ``ligand``: residue name of the ligand in the force field, or None for protein alone. ``backends``: the energy
    functions the system was run with. ``amber_options``: options of the AMBER system for this complex.
    ``histidines``: fixed histidine variants. ``starts_xyz``: starts given explicitly (structures that are in no
    pool). ``model_landscape``: the model's landscape along the string (set by :func:`build`).
    For the systems whose first variable is the exact score: ``target``, ``ycv`` (the smooth variable alone) and
    ``exact`` (builds the score on first use); ``band`` is True.
    """

    name: str
    template: Path
    atoms: list
    cv: Callable
    cv_names: list[str]
    path: np.ndarray
    marks: dict[str, int]
    medoid: np.ndarray
    pool: list[str]
    refs: list
    ligand: str | None
    backends: tuple[str, ...]
    amber_options: dict = field(default_factory=dict)
    histidines: dict[str, str] | None = None
    starts_xyz: list | None = None
    model_landscape: np.ndarray | None = None
    target: str | None = None
    ycv: Callable | None = None
    exact: Callable | None = None
    band: bool = False


def amber_inputs(paths: PaperPaths, system: System | None = None) -> AmberInputs:
    """Force-field inputs of the paper: the EF-Tu parameter cache and RNA residue files, the Boltz ligand
    templates, and the histidine variants of ``system``."""
    ff = paths.eftu_forcefield_dir
    return AmberInputs(ligand_templates=paths.boltz_mols, parameter_cache=ff / "ligand_ff_cache.json",
                       rna_5p_monophosphate=ff / "rna_5p_monophosphate.xml", phe_trna_ester=ff / "phe_trna_ester.xml",
                       histidine_variants=system.histidines if system is not None else None)


def energy_function(system: System, backend: str, start: np.ndarray, paths: PaperPaths, *, platform: str = "CPU",
                    device: str = "cpu"):
    """The energy function of ``system`` built on the starting structure ``start`` (n, 3) Å."""
    from tps_cofolding.forcefields.energy import AmaroEnergy, AmberEnergy

    if backend == "amber":
        return AmberEnergy(system.template, start, ligand=system.ligand, platform=platform,
                           inputs=amber_inputs(paths, system), **system.amber_options)
    if backend == "amaro":
        return AmaroEnergy(system.template, start, device=device)
    raise ValueError(f"unknown energy function {backend!r}")


# ---- strings ----------------------------------------------------------------------------------------------------


def _same(x, y) -> bool:
    try:
        return float(x) == float(y)
    except (TypeError, ValueError):
        return str(x) == str(y)


def string_of(doc: Path, edges) -> np.ndarray:
    """The strings of the edges (from, to) of a landscape document joined into one, the shared point kept once."""
    d = json.load(Path(doc).open())
    out = []
    for a, b in edges:
        e = next(e for e in d["edges"] if str(e["from"]) == str(a) and str(e["to"]) == str(b))
        xy = np.array(e["string_xy"])
        out.append(xy if not out else xy[1:])
    return np.concatenate(out)


def walk(doc: Path, steps, key: str = "string_xy") -> np.ndarray:
    """One continuous walk over the edges of a landscape document: ``steps`` are (from, to) or (from, to, forward);
    an edge walked backward is reversed and the point shared by two consecutive edges is kept once. ``key`` is
    "string_xy" (the points) or "F" (the model's landscape at those points)."""
    d = json.load(Path(doc).open())
    out = []
    for step in steps:
        a, b, fwd = (*step, True)[:3]
        e = next(e for e in d["edges"] if _same(e["from"], a) and _same(e["to"], b))
        v = np.array(e[key], dtype=float)
        v = v if fwd else v[::-1]
        out.append(v if not out else v[1:])
    return np.concatenate(out)


def walk_raw(doc: Path, steps) -> list:
    """Like :func:`walk` for "F", keeping missing values (None) as they are stored."""
    d = json.load(Path(doc).open())
    out: list = []
    for step in steps:
        a, b, fwd = (*step, True)[:3]
        e = next(e for e in d["edges"] if _same(e["from"], a) and _same(e["to"], b))
        v = list(e["F"]) if fwd else list(e["F"])[::-1]
        out += v if not out else v[1:]
    return out


def landscape_walks(paths: PaperPaths) -> dict[str, tuple[Path, list]]:
    """Where the model's landscape along each dragged walk is stored: system -> (document, steps)."""
    LS, EX = paths.landscape_dir, paths.eftu_plane_dir
    return {
        "chignolin": (LS / "chignolin_mis.json", [(1, 2), (2, "M")]), "mek1": (LS / "mek1.json", [(1, 2)]),
        "p38_apo": (LS / "p38_apo.json", [(1, 2)]),
        "p38_sb2_gg5": (LS / "p38_sb2_gg5.json", [(1, 3)]), "eftu_apo": (LS / "cryptic.json", [(1, 2), (2, 3)]),
        "eftu_gnp_switch": (EX / "gnp-switch.json", [(2, 3)]),
        "eftu_gdp_couple": (EX / "gdp-couple.json", [(1, 3, False), (1, 2), (2, 4)]),
        "eftu_gdp_open4": (EX / "gdp-couple.json", [(1, 3, False), (1, 2), (2, 4)]),
        "eftu_ternary": (EX / "ternary-trna.json", [(1, 2)]),
        # the aurodox route branches: one independent walk per path number of the route document
        "eftu_aurodox": (EX / "aurodox-antibiotic.json", [(2, 3), (3, 4), (4, 8), (7, 8, False)]),
        "eftu_aurodox_b2": (EX / "aurodox-antibiotic.json", [(3, 5)]),
        "eftu_aurodox_b3": (EX / "aurodox-antibiotic.json", [(1, 4, False)]),
        "eftu_aurodox_b4": (EX / "aurodox-antibiotic.json", [(4, 6)]),
        "eftu_aurodox_b5": (EX / "aurodox-antibiotic.json", [(4, 10)]),
        "rnp_8a3a_kyr": (LS / "rnp_8a3a_kyr.json", [(1, 2)]), "rnp_8c3u_t9c_b1": (LS / "rnp_8c3u_t9c.json", [(1, 2)]),
        "rnp_8c3u_t9c_b2": (LS / "rnp_8c3u_t9c.json", [(1, 3)]), "rnp_8cjg_uv3": (LS / "rnp_8cjg_uv3.json", [(1, 2)]),
    }


def matching_refs(files, atoms, cv, *, names_only: bool = False) -> list:
    """(file stem, cv values, coords) of the structure files whose heavy atoms are those of ``atoms`` (with
    ``names_only``: whose atom names are)."""
    refs = []
    for f in files:
        a, x = read_heavy_atoms(f)
        same = [q[2] for q in a] == [q[2] for q in atoms] if names_only else a == atoms
        if same:
            refs.append((Path(f).stem, cv(x)[0], x))
    return refs


def state_structures(paths: PaperPaths, prefix: str) -> list[str]:
    """Representative structures of a target: those of its landscape, then those drawn in the paper's insets."""
    return (sorted(glob.glob(str(paths.landscape_dir / f"structures/{prefix}_*.cif")))
            + sorted(glob.glob(str(paths.inset_dir / f"{prefix}_*.cif"))))


# ---- chignolin --------------------------------------------------------------------------------------------------


def chignolin(paths: PaperPaths) -> System:
    """Chignolin on the two hydrogen-bond distances Asp3 N-Gly7 O and Asp3 N-Thr8 O, from the native state (1)
    through state 2 to the misfolded state (M)."""
    LS = paths.landscape_dir
    tpl = LS / "structures/chignolin_S1.cif"
    atoms, x1 = read_heavy_atoms(tpl)
    ix = {(a[0], a[2]): i for i, a in enumerate(atoms)}
    cv = CV.make_cvs([CV.distance(ix[(3, "N")], ix[(7, "O")]), CV.distance(ix[(3, "N")], ix[(8, "O")])])
    path = string_of(LS / "chignolin_mis.json", [(1, 2), (2, "M")])
    refs = matching_refs(state_structures(paths, "chignolin"), atoms, cv, names_only=True)
    return System(name="chignolin", template=tpl, atoms=atoms, cv=cv, cv_names=["Asp3 N–Gly7 O (Å)", "Asp3 N–Thr8 O (Å)"],
                  path=path, marks={"1": 0, "2": 59, "m": len(path) - 1}, medoid=x1,
                  pool=paths.pool("matrix_cells", "chignolin"), refs=refs, ligand=None, backends=("amaro", "amber"))


# ---- the table --------------------------------------------------------------------------------------------------


def _lazy(module: str, func: str, *args) -> Callable[[PaperPaths], System]:
    def build_one(paths: PaperPaths) -> System:
        return getattr(importlib.import_module(f"tps_cofolding_paper.adiabatic_mapping.{module}"), func)(paths, *args)

    return build_one


SYSTEMS: dict[str, Callable[[PaperPaths], System]] = {
    "chignolin": chignolin, "mek1": _lazy("mek1", "mek1"), "p38_apo": _lazy("p38", "p38_apo"),
    "p38_sb2_gg5": _lazy("p38_ligands", "p38_sb2_gg5"),  # 4-FPP in the lipid pocket, SB203580 in the ATP site
    "eftu_apo": _lazy("eftu_apo", "eftu_apo"),
    "src": _lazy("src", "src"),  # a line from the single basin to 1Y57, not a model string
    "eftu_gnp_switch": _lazy("eftu_nucleotides", "eftu_gnp_switch"),
    "eftu_gdp_couple": _lazy("eftu_nucleotides", "eftu_gdp_couple"),
    # the same string with the RMSDs to the open crystal held as well
    "eftu_gdp_open4": _lazy("eftu_nucleotides", "eftu_gdp_open4"),
    "eftu_gdp_open4_rev": _lazy("eftu_nucleotides", "eftu_gdp_open4_rev"),  # from the open end backwards
    "eftu_ternary": _lazy("eftu_complexes", "eftu_ternary"),
    "eftu_aurodox": _lazy("eftu_complexes", "eftu_aurodox", 1),
    **{f"eftu_aurodox_b{k}": _lazy("eftu_complexes", "eftu_aurodox", k) for k in (2, 3, 4, 5)},
    # Runs N' Poses: the exact score held in a band
    **{w: _lazy("runs_n_poses", "build", w) for w in ("rnp_8a3a_kyr", "rnp_8c3u_t9c_b1", "rnp_8c3u_t9c_b2", "rnp_8cjg_uv3")},
}


def build(name: str, paths: PaperPaths) -> System:
    """The system ``name`` with the model's landscape along its walk (None where it is not stored, or where the
    stored values do not have the length of the string)."""
    S = SYSTEMS[name](paths)
    if S.model_landscape is None:
        walks = landscape_walks(paths)
        if name in walks:
            doc, steps = walks[name]
            try:
                f = np.array([np.nan if v is None else v for v in walk_raw(doc, steps)], dtype=float)
                S.model_landscape = f if len(f) == len(S.path) else None
            except (OSError, StopIteration, KeyError):
                pass
    return S


def starts(system: System, n: int, paths: PaperPaths) -> list[np.ndarray]:
    """The representative structure of the first state and the n - 1 pool structures nearest the first string point.

    The ranking of the pool is kept in ``<output>/<name>/starts.json`` (reading a few thousand mmCIF files takes
    minutes), keyed by the first string point and the size of the pool. Files are stored relative to ``runs``.
    """
    if system.starts_xyz is not None:  # a system that names its own starts (structures that are in no pool)
        return [np.asarray(x, dtype=float) for x in system.starts_xyz[:n]]
    if n <= 1:
        return [system.medoid][:n]
    cache = paths.output_dir / system.name / "starts.json"
    key = {"first_point": [round(float(v), 6) for v in system.path[0]], "pool": len(system.pool)}
    ranked = None
    if cache.exists():
        d = json.loads(cache.read_text())
        if d.get("key") == key:
            ranked = d["ranked"]
    if ranked is None:
        cand = []
        for f in system.pool:
            a, x = read_heavy_atoms(f)
            if len(a) == len(system.atoms):
                cand.append((float(np.linalg.norm(system.cv(x)[0] - system.path[0])), f))
        cand.sort(key=lambda t: t[0])
        runs = Path(paths.runs) if paths.runs is not None else None
        ranked = [[d, str(Path(f).relative_to(runs)) if runs is not None and Path(f).is_relative_to(runs) else str(f)]
                  for d, f in cand[:64]]
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({"key": key, "ranked": ranked}, indent=1))
    return [system.medoid] + [read_heavy_atoms(paths.find_structure(f))[1] for _, f in ranked[: n - 1]]

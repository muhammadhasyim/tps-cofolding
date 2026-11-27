"""Nucleotide-bound EF-Tu.

- ``eftu_gnp_switch``: EF-Tu + GppNHp (GNP) + Mg2+, plane ``gnp-switch``,
  CVs ``sw1_1tui`` (x) and ``sw1_1exm`` (y), path along edge (2, 3) from S2 to S3.
- ``eftu_gdp_couple``: EF-Tu + GDP + Mg2+, plane ``gdp-couple``,
  CVs ``dom_1exm`` (x) and ``sw1_1exm`` (y), path along route S3 -> S1 -> S2 -> S4.
- ``eftu_gdp_open4`` and ``eftu_gdp_open4_rev``: the GDP string with the two RMSDs to the open crystal 1TUI held as
  well, forwards and from the open end backwards.

1EXM is the compact (GTP-form) crystal and 1TUI the open (GDP-form) crystal of Thermus aquaticus EF-Tu.
"""
from __future__ import annotations

import glob
import json
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from tps_cofolding.adiabatic_mapping import cvs as CV
from tps_cofolding.forcefields.structure import read_heavy_atoms
from tps_cofolding_paper.adiabatic_mapping.eftu_apo import kabsch_align_measure_rmsd
from tps_cofolding_paper.adiabatic_mapping.systems import EFTU_HISTIDINE_VARIANTS, System, walk
from tps_cofolding_paper.settings import PaperPaths

#: every structure of these complexes is scored as the whole assembly, the nucleotide deprotonated as in solution
AMBER_OPTIONS = {"scope": "assembly", "nucleotide_state": "physiological"}


def ref_1exm(paths: PaperPaths) -> Path:
    return paths.bm_target("pilot", "cryptic_apo_native_x1.npz")


def ref_1tui(paths: PaperPaths) -> Path:
    return paths.bm_target("pilot", "cryptic_gdp_form_native_x1.npz")


# Residue ranges on EF-Tu Chain A (Thermus aquaticus numbering 1..403):
DOM1_RES = (1, 210)
DOM23_RES = (211, 403)
SW1_RES = (45, 61)


@lru_cache(maxsize=4)
def _load_reference_npz(npz_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load reference heavy-atom coordinates (N, 3) in Å and resolved-atom boolean mask (N,).

    As the sampler does for its reference states: ``resolved = (atom_mask > 0.5) & (||x||_2 >= 1.0)``.
    """
    with np.load(npz_path, allow_pickle=False) as data:
        coords = np.asarray(data["x1"], dtype=np.float64)
        if coords.ndim == 3:
            coords = coords[0]
        if "atom_mask" in data:
            mask = np.asarray(data["atom_mask"], dtype=np.float64)
            if mask.ndim == 2:
                mask = mask[0]
            resolved = (mask > 0.5) & (np.linalg.norm(coords, axis=1) >= 1.0)
        else:
            resolved = np.linalg.norm(coords, axis=1) >= 1.0
    return coords, resolved


def _protein_ca_indices(
    atoms: list[tuple[int, str, str, str]],
    res_range: tuple[int, int],
    resolved: np.ndarray,
) -> torch.Tensor:
    """Return 1D long tensor of resolved protein (Chain A) C-alpha indices in ``res_range`` (inclusive)."""
    r0, r1 = int(res_range[0]), int(res_range[1])
    n_ref = int(resolved.shape[0])
    idx = [
        i
        for i, (res_num, res_name, atom_name, _elem) in enumerate(atoms)
        if i < n_ref and bool(resolved[i]) and res_name != "LIG" and atom_name == "CA" and r0 <= int(res_num) <= r1
    ]
    if len(idx) < 3:
        raise ValueError(f"Expected >=3 resolved CA atoms in range {res_range}, got {len(idx)}")
    return torch.tensor(idx, dtype=torch.long)


def _make_state_rmsd_cv(
    atoms: list[tuple[int, str, str, str]],
    npz_path: Path,
    align_range: tuple[int, int],
    measure_range: tuple[int, int],
):
    """Build a differentiable PyTorch callable ``x (n, 3) Å -> scalar Cα RMSD (Å)``."""
    ref_coords, resolved = _load_reference_npz(npz_path)
    n_prot = sum(1 for a in atoms if a[1] != "LIG")
    if ref_coords.shape != (n_prot, 3):
        raise ValueError(f"Expected protein reference shape {(n_prot, 3)}, got {ref_coords.shape}")

    align_idx = _protein_ca_indices(atoms, align_range, resolved)
    measure_idx = _protein_ca_indices(atoms, measure_range, resolved)
    ref_t = torch.tensor(ref_coords, dtype=torch.float64)

    def f(x: torch.Tensor) -> torch.Tensor:
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x, dtype=torch.float64)
        return kabsch_align_measure_rmsd(
            x,
            ref_t.to(device=x.device, dtype=x.dtype),
            align_idx.to(device=x.device),
            measure_idx.to(device=x.device),
        )

    return f


def dom_1exm_cv(atoms: list[tuple[int, str, str, str]], paths: PaperPaths):
    """Domain-I (1..210) Cα RMSD to compact 1EXM (Å) after Domains II-III (211..403) Cα superposition."""
    return _make_state_rmsd_cv(atoms, ref_1exm(paths), DOM23_RES, DOM1_RES)


def sw1_1exm_cv(atoms: list[tuple[int, str, str, str]], paths: PaperPaths):
    """Switch-I (45..61) Cα RMSD to 1EXM (Å) after Domain-I (1..210) Cα superposition."""
    return _make_state_rmsd_cv(atoms, ref_1exm(paths), DOM1_RES, SW1_RES)


def sw1_1tui_cv(atoms: list[tuple[int, str, str, str]], paths: PaperPaths):
    """Switch-I (45..61) Cα RMSD to 1TUI (Å) after resolved Domain-I (1..210) Cα superposition."""
    return _make_state_rmsd_cv(atoms, ref_1tui(paths), DOM1_RES, SW1_RES)


def dom_1tui_cv(atoms: list[tuple[int, str, str, str]], paths: PaperPaths):
    """Domain-I (1..210) Cα RMSD to open 1TUI (Å) after Domains II-III (211..403) Cα superposition."""
    return _make_state_rmsd_cv(atoms, ref_1tui(paths), DOM23_RES, DOM1_RES)


def _plane_string_and_marks(paths: PaperPaths, plane: str, route_edges: list[tuple[int, int]]) -> tuple[np.ndarray, dict[str, int]]:
    """Join string edges of the plane document ``<plane>.json`` into one continuous walk.

    Drops duplicated joint points and reverses any edge walked backward (``a > b``).
    Labels states along the walk in walk order ``"1", "2", ...`` (except for single-edge
    partial routes like ``gnp-switch`` `(2, 3)` which use state IDs ``{"2": 0, "3": last}``).
    """
    doc_path = paths.eftu_plane_dir / f"{plane}.json"
    steps = [(min(a, b), max(a, b), a < b) for a, b in route_edges]
    path = walk(doc_path, steps)
    doc = json.loads(doc_path.read_text())
    by_pair = {(int(e["from"]), int(e["to"])): np.asarray(e["string_xy"], dtype=np.float64) for e in doc["edges"]}
    joint_indices: list[int] = [0]
    total_len = 0
    for k, (a, b) in enumerate(route_edges):
        seg = by_pair[(min(a, b), max(a, b))]
        total_len += len(seg) if k == 0 else len(seg) - 1
        joint_indices.append(total_len - 1)
    if plane == "gnp-switch":
        marks = {"2": joint_indices[0], "3": joint_indices[-1]}
    else:
        marks = {str(i + 1): idx for i, idx in enumerate(joint_indices)}
    return path, marks


@lru_cache(maxsize=64)
def _read_cif_cached(path_str: str):
    atoms, coords = read_heavy_atoms(path_str)
    return tuple(atoms), coords


def _collect_refs_and_pool(
    paths: PaperPaths,
    plane: str,
    cell_subdir: str,
    tpl_atoms: list[tuple[int, str, str, str]],
    cv_fn,
) -> tuple[list[tuple[str, np.ndarray, np.ndarray]], list[str]]:
    """Collect reference structures (marks/insets with matching atoms) and i.i.d. starting pool CIFs."""
    st_doc = json.loads((paths.eftu_plane_dir / f"{plane}_structures.json").read_text())
    seen: set[Path] = set()
    candidate_cifs: list[Path] = []
    for m in st_doc.get("marks", []):
        p = paths.find_structure(m["cif"])
        if p.exists() and p not in seen:
            seen.add(p)
            candidate_cifs.append(p)
    prefix = plane.split("-", 1)[0]
    for f in sorted(glob.glob(str(paths.eftu_structure_dir / f"{prefix}-*.cif"))):
        p = Path(f)
        if p not in seen:
            seen.add(p)
            candidate_cifs.append(p)

    tpl_atoms_t = tuple(tpl_atoms)
    refs: list[tuple[str, np.ndarray, np.ndarray]] = []
    matching_mark_cifs: list[str] = []
    for p in candidate_cifs:
        a_t, x = _read_cif_cached(str(p))
        if a_t == tpl_atoms_t:
            refs.append((p.stem, cv_fn(x)[0], x.copy()))
            matching_mark_cifs.append(str(p))

    pool = paths.pool("eftu_cells", cell_subdir)
    if not pool:
        pool = sorted(matching_mark_cifs)
    return refs, pool


def eftu_gnp_switch(paths: PaperPaths) -> System:
    """EF-Tu + GppNHp + Mg2+ on plane 'gnp-switch' (edge 2 -> 3)."""
    st_doc = json.loads((paths.eftu_plane_dir / "gnp-switch_structures.json").read_text())
    s2_mark = next(m for m in st_doc["marks"] if m["key"] == "S2")
    tpl = paths.find_structure(s2_mark["cif"])
    atoms, x0 = read_heavy_atoms(tpl)
    cv = CV.make_cvs([sw1_1tui_cv(atoms, paths), sw1_1exm_cv(atoms, paths)])
    path, marks = _plane_string_and_marks(paths, "gnp-switch", [(2, 3)])
    refs, pool = _collect_refs_and_pool(paths, "gnp-switch", "eftu_gnp", atoms, cv)
    return System(
        name="eftu_gnp_switch",
        template=tpl,
        atoms=atoms,
        cv=cv,
        cv_names=["switch I, RMSD to 1TUI (Å)", "switch I, RMSD to 1EXM (Å)"],
        path=path,
        marks=marks,
        medoid=x0,
        pool=pool,
        refs=refs,
        ligand="GNP",
        backends=("amber", "amaro"),
        amber_options=dict(AMBER_OPTIONS),
        histidines=EFTU_HISTIDINE_VARIANTS,
    )


def eftu_gdp_couple(paths: PaperPaths) -> System:
    """EF-Tu + GDP + Mg2+ on plane 'gdp-couple' (route S3 -> S1 -> S2 -> S4)."""
    st_doc = json.loads((paths.eftu_plane_dir / "gdp-couple_structures.json").read_text())
    s3_mark = next(m for m in st_doc["marks"] if m["key"] == "S3")
    tpl = paths.find_structure(s3_mark["cif"])
    atoms, x0 = read_heavy_atoms(tpl)
    cv = CV.make_cvs([dom_1exm_cv(atoms, paths), sw1_1exm_cv(atoms, paths)])
    path, marks = _plane_string_and_marks(paths, "gdp-couple", [(3, 1), (1, 2), (2, 4)])
    refs, pool = _collect_refs_and_pool(paths, "gdp-couple", "eftu_gdp", atoms, cv)
    return System(
        name="eftu_gdp_couple",
        template=tpl,
        atoms=atoms,
        cv=cv,
        cv_names=["domain I, RMSD to compact 1EXM (Å)", "switch I, RMSD to 1EXM (Å)"],
        path=path,
        marks=marks,
        medoid=x0,
        pool=pool,
        refs=refs,
        ligand="GDP",
        backends=("amber", "amaro"),
        amber_options=dict(AMBER_OPTIONS),
        histidines=EFTU_HISTIDINE_VARIANTS,
    )


def _open_form_targets(paths: PaperPaths, atoms, path2: np.ndarray, k: int = 12,
                       window: tuple[int, int] = (15, 7)) -> tuple[np.ndarray, np.ndarray]:
    """The two RMSDs to the open crystal 1TUI that the model's own structures have along the gdp-couple string.

    For each string point, the median over the ``k`` generated structures nearest that point in the plane of the string
    (``eftu_gdp_couple/model_pool.npz``, distances in grid bins), then a running mean over ``window`` points (domain I,
    switch I) so the targets of neighbouring points do not jitter: the domain coordinate changes almost linearly along the
    opening, so a wide window leaves its trend alone, whereas the switch coordinate drops within a few points after
    state 3 and gets a narrow one. Returns (smoothed, raw), each (n_points, 2): domain I after superposing domains
    II-III, switch I after superposing domain I.
    """
    out = paths.output_dir
    pool = np.load(out / "eftu_gdp_couple" / "model_pool.npz")
    bw = np.asarray(json.loads((out / "eftu_gdp_couple" / "amber" / "discrepancy.json").read_text())["bin_widths"], dtype=float)
    cv2, coords = pool["cv"], pool["coords"]
    f_dom, f_sw = dom_1tui_cv(atoms, paths), sw1_1tui_cv(atoms, paths)
    cache: dict[int, tuple[float, float]] = {}

    def extra(j: int) -> tuple[float, float]:
        if j not in cache:
            x = torch.as_tensor(coords[j], dtype=torch.float64)
            cache[j] = (float(f_dom(x)), float(f_sw(x)))
        return cache[j]

    raw = np.empty((len(path2), 2))
    for i, pt in enumerate(path2):
        d = np.hypot(*((cv2 - pt) / bw).T)
        raw[i] = np.median([extra(int(j)) for j in np.argsort(d)[:k]], axis=0)
    n = len(raw)
    smooth = np.empty_like(raw)
    for c, w in enumerate(window):
        for i in range(n):  # a window that shrinks symmetrically toward both ends, so the end points keep their own values
            h = min(w // 2, i, n - 1 - i)
            smooth[i, c] = raw[i - h: i + h + 1, c].mean()
    return smooth, raw


def eftu_gdp_open4(paths: PaperPaths) -> System:
    """EF-Tu + GDP + Mg2+ along the gdp-couple string with four RMSDs held.

    The two RMSDs of the plane are measured from the compact crystal 1EXM. Once domain I has swung tens of angstroms away
    they no longer say where it is: of eight drags held by these two alone, five ended 8-13 A from the open crystal 1TUI
    (domain I after superposing domains II-III), one 35 A and two 64 A, on the far side, and switch I ended 8-19 A from the
    1TUI hairpin, where the model's own structures at state 4 lie 1.4 A and 1.3 A away. Here the drag also holds the
    domain-I and switch-I RMSDs to 1TUI at the values of the model's structures along the string
    (``_open_form_targets``, kept in ``<output>/eftu_gdp_open4/path4.npz``).
    """
    S = eftu_gdp_couple(paths)
    atoms = S.atoms
    cv = CV.make_cvs([dom_1exm_cv(atoms, paths), sw1_1exm_cv(atoms, paths), dom_1tui_cv(atoms, paths), sw1_1tui_cv(atoms, paths)])
    f = paths.output_dir / "eftu_gdp_open4" / "path4.npz"
    if f.exists() and np.allclose(np.load(f)["path2"], S.path):
        path = np.load(f)["path"]
    else:
        smooth, raw = _open_form_targets(paths, atoms, np.asarray(S.path, dtype=float))
        path = np.hstack([np.asarray(S.path, dtype=float), smooth])
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, path=path, path2=np.asarray(S.path, dtype=float), raw=raw)
    refs, pool = _collect_refs_and_pool(paths, "gdp-couple", "eftu_gdp", atoms, cv)
    return replace(S, name="eftu_gdp_open4", cv=cv, path=path, refs=refs, pool=pool,
                   cv_names=S.cv_names + ["domain I, RMSD to open 1TUI (Å)", "switch I, RMSD to 1TUI (Å)"])


#: generated open structures (rows of ``eftu_gdp_couple/model_pool.npz``) nearest state 4 in the plane of the string that
#: relaxed cleanly in ``direct_relax`` (converged, no flipped centre, bonds within 0.12 A), nearest first
OPEN_STARTS = (471, 611, 7549, 6379, 4824, 4694, 4434)


def eftu_gdp_open4_rev(paths: PaperPaths, stride: int = 2) -> System:
    """The string of ``eftu_gdp_open4`` walked backwards, from the model's own open structures at state 4 to state 1.

    Dragged forwards with four RMSDs held, the complex reaches the model's open form (2.4 A, C-alpha) but
    about 140 kcal/mol above the model's own open structures relaxed in the same force field, so the energy at the far
    end is a cost of the forced route. This system starts at that far end, from the structures Boltz-2 samples there,
    and drags them back; the two directions together show how much of each profile is the route. The points are those
    of the forward run at ``--stride 2`` (every second string point and the last), in reverse order, so the two runs
    can be compared point by point; run it with ``--stride 1``.
    """
    S = eftu_gdp_open4(paths)
    P = np.asarray(S.path, dtype=float)
    fwd = P[::stride]
    if not np.allclose(fwd[-1], P[-1]):
        fwd = np.vstack([fwd, P[-1]])
    path = fwd[::-1].copy()
    n = len(path)
    pos = {k: int(np.argmin(np.abs(np.arange(0, len(P), stride) - v))) if v != len(P) - 1 else len(fwd) - 1 for k, v in S.marks.items()}
    marks = {k: n - 1 - v for k, v in pos.items()}
    coords = np.load(paths.output_dir / "eftu_gdp_couple" / "model_pool.npz")["coords"]
    starts_xyz = [np.asarray(coords[j], dtype=float) for j in OPEN_STARTS]
    return replace(S, name="eftu_gdp_open4_rev", path=path, marks=marks, medoid=starts_xyz[0], starts_xyz=starts_xyz)


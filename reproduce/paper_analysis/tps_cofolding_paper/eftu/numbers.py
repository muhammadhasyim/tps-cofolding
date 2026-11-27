"""The numbers the paper quotes for the EF-Tu inputs, computed from the planes and their structures.

``chances``   the chance of every state of every plane (the share of the independent draws in its basin, or the
              mass of its basin on the pooled surface where no independent draw reaches it) with the number the
              state is shown with, and the chances of the explicit cuts of
              :data:`~tps_cofolding_paper.eftu.tables.REGIONS`; writes ``chances.json``;
``accuracy``  how close the independent ensemble of each input is to the crystal of its state: over every
              structure the independent cell dumped, the C-alpha RMSD of each domain superposed on itself, of
              switch I after superposing domain I, of domain I after superposing domains II and III, and the
              pose of the nucleotide, of the tRNA and of aurodox; 10 %, median and 90 %; writes
              ``accuracy_iid.json``;
``motions``   what moves between representative structures: the turn of domain I and of the tRNA between the
              two states of the ternary complex, the turn of domains II and III and the swing of the antibiotic
              along path 1 of the aurodox pose plane with the hinge they share, and the shift, turn and internal
              change of the antibiotic along paths 2 to 5; writes ``motions.json``;
``contacts``  heavy-atom overlaps of the representative structures of the ternary complex and the protein
              residues that hold the Phe; writes ``contacts.json``;
``members``   per mark of every plane, over the generated structures near it: domain I against the two crystal
              forms (RMSD, rotation, internal RMSD), the mean structure, its fluctuation and its per-residue
              displacement from the lowest state, and the displacement between the crystals; writes
              ``insight/<input>.json``.

The motions are measured between the representative structures of two marks (one structure each), after
superposing the C-alpha atoms of the part named as fixed. Everything is written below the folder of the EF-Tu
planes; see :mod:`tps_cofolding_paper.eftu.driver` for the stages that come first.
"""
from __future__ import annotations

import glob
import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from tps_cofolding.analysis import RepresentativeSettings, TerminalEnsemble, choose_representative, count_chance
from tps_cofolding.analysis.close_contacts import chain_links, overlapping_pairs, residues_in_contact
from tps_cofolding.analysis.ensembles import ENSEMBLE_FILE
from tps_cofolding.analysis.rigid_motion import (
    best_fit,
    body_motion,
    mean_structure,
    rigid_turn,
    rmsd_to_reference,
    rotation_angle,
    superpose,
)
from tps_cofolding.analysis.routes import state_numbers
from tps_cofolding.analysis.settings import OverlapSettings
from tps_cofolding_paper.eftu.cells import cell_file, cells_of, plane_paths, read_columns
from tps_cofolding_paper.eftu.tables import (
    AURODOX_BRANCHES,
    AURODOX_PATH_1,
    CRYSTAL,
    DOMAIN_I,
    DOMAINS_II_III,
    ESTER_BOND,
    INPUTS,
    NUCLEOTIDE,
    PLANES,
    PROTEIN_CHAIN,
    REGIONS,
    STORED_CVS,
    SWITCH_I,
    THERMUS_OFFSET,
    eftu_cells,
)
from tps_cofolding_paper.landscapes.regions import state_chances
from tps_cofolding_paper.settings import PaperPaths

__all__ = ["MEMBERS", "accuracy", "aurodox_branch_motion", "aurodox_path_motion", "chances", "contacts", "crystal_calpha",
           "crystal_displacement", "domain_geometry", "equivalent_orders", "input_members", "members", "motions", "nucleotide_pose", "overlaps_of", "phe_contacts", "pose_rmsd",
           "read_atoms", "structure_overlaps", "ternary_motion"]

#: The generated structures that describe a mark: within 2 bins, the independent draws when 20 lie there, at
#: most the 200 nearest.
MEMBERS = RepresentativeSettings(r_pick=2.0, min_iid=20, n_cand=200)
_PILOT = {"1EXM": "cryptic_apo_native_x1.npz", "1TUI": "cryptic_gdp_form_native_x1.npz", "1HA3": "cryptic_holo_native_x1.npz"}
_ANALYSIS_NAME = {v[0]: (k, v[1]) for k, v in STORED_CVS.items()}


def _log(msg: str) -> None:
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def _write(paths: PaperPaths, name: str, document: dict[str, Any]) -> Path:
    path = paths.eftu_plane_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=1, default=float), encoding="utf-8")
    return path


def _load(paths: PaperPaths, name: str) -> dict[str, Any] | None:
    path = paths.eftu_plane_dir / name
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def read_atoms(path: str | Path) -> tuple[list[tuple[str, int, str]], list[str], np.ndarray]:
    """``(chain, residue number, atom name)`` of every atom of a structure file, the residue name of every atom
    and the coordinates."""
    import gemmi

    st = gemmi.read_structure(str(path))
    keys, names, xyz = [], [], []
    for ch in st[0]:
        for r in ch:
            for a in r:
                keys.append((ch.name, r.seqid.num, a.name))
                names.append(r.name)
                xyz.append([a.pos.x, a.pos.y, a.pos.z])
    return keys, names, np.array(xyz)


def _marks(paths: PaperPaths, plane: str) -> dict[str, dict[str, Any]]:
    doc = _load(paths, f"{plane}_structures.json")
    return {m["key"]: m for m in doc["marks"] if m.get("cif")} if doc else {}


# ---------------------------------------------------------------------------------------------------- chances
def chances(paths: PaperPaths, inputs: Sequence[str] | None = None, *, write: bool = True,
            log: Callable[[str], None] = _log) -> dict[str, Any]:
    """State and region chances of the EF-Tu planes (see the module docstring)."""
    out: dict[str, Any] = {"planes": {}, "regions": []}
    for c in inputs or INPUTS:
        for short, _x, _y in PLANES[c]:
            plane = f"{c}-{short}"
            doc = _load(paths, f"{plane}.json")
            if doc is None:
                continue
            route = _load(paths, f"{plane}_route.json")
            shown = state_numbers(route) if route else {}
            rec = {}
            for sid, ch in state_chances(doc).items():
                state = next(s for s in doc["states"] if s["id"] == sid)
                rec[f"S{sid}"] = {**ch, "shown_as": shown.get(f"S{sid}"), "xy": state["xy"], "F": state["F"],
                                  "shallow": bool(state.get("shallow"))}
            out["planes"][plane] = rec
    for r in REGIONS:
        if inputs and r.input not in inputs:
            continue
        path = cell_file(paths, r.input, "iid")
        if not path.is_file():
            continue
        v = read_columns(path, (r.cv,))[r.cv]
        ch = count_chance(int(((v >= r.low) & (v < r.high)).sum()), len(v))
        out["regions"].append({"input": r.input, "name": r.name, "cv": r.cv, "low": r.low, "high": r.high,
                               "n_in": ch.n_in, "n": ch.n, "chance": ch.p, "sigma": ch.sigma, "printed_percent": r.printed})
        log(f"{r.input}: {r.name}: {ch.n_in} of {ch.n} independent draws, {100 * ch.p:.4g} % (printed {r.printed} %)")
    if write:
        _write(paths, "chances.json", out)
    return out


# ---------------------------------------------------------------------------------------------------- accuracy
def crystal_calpha(paths: PaperPaths, crystal: str, calpha: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """C-alpha coordinates of a crystal by model residue, ``(403, 3)``, and which residues it resolves.

    ``calpha`` are the columns of the C-alpha atoms of chain A in the model's atom order. 1EXM, 1TUI and 1HA3
    are stored as structures in that order; of 1TTT the C-alpha atoms that the tRNA variable superposes on.
    """
    if crystal == "1TTT":
        with np.load(paths.xtal_ref("eftu_switch", "eftu_ternary_trna_1TTT.npz"), allow_pickle=False) as z:
            pos = {int(i): k for k, i in enumerate(z["align_idx"])}
            ref = np.array([z["align_ref"][pos[int(i)]] if int(i) in pos else np.zeros(3) for i in calpha])
        return ref, np.array([int(i) in pos for i in calpha])
    with np.load(paths.bm_target("pilot", _PILOT[crystal]), allow_pickle=False) as z:
        x, m = z["x1"][0], z["atom_mask"][0]
    ok = (m > 0.5) & (np.linalg.norm(x, axis=1) >= 1.0)
    return x[calpha], ok[calpha]


def pose_rmsd(X: np.ndarray, reference: Path, softmin: float | None = None, orders: np.ndarray | None = None,
              site: np.ndarray | None = None) -> np.ndarray:
    """RMSD of a ligand (or the phosphorus atoms of a tRNA) of every structure to its crystal copy after
    superposing its site.

    ``reference`` is a crystal-pose reference of the sampler (arrays ``site_idx``, ``site_ref``, ``lig_idx``,
    ``lig_ref`` and ``perms``, or ``align_idx``, ``align_ref``, ``trna_idx``, ``trna_ref``). With several
    equivalent atom orders the smallest RMSD is taken, or with ``softmin`` (angstrom) their softmax-weighted
    mean, which is what the sampler stores. ``orders`` replaces the orders of the reference
    (:func:`equivalent_orders`), and ``site`` selects the atoms of its site that are superposed (a mask).
    """
    with np.load(reference, allow_pickle=False) as z:
        if "trna_idx" in z.files:
            site_idx, site_ref, lig, lig_ref = z["align_idx"], z["align_ref"], z["trna_idx"], z["trna_ref"]
            perms = np.arange(len(lig))[None]
        else:
            site_idx, site_ref, lig, lig_ref, perms = z["site_idx"], z["site_ref"], z["lig_idx"], z["lig_ref"], z["perms"]
    if orders is not None:
        perms = np.asarray(orders)
    if site is not None:
        site_idx, site_ref = site_idx[site], site_ref[site]
    both = np.concatenate([site_idx, lig])
    ref = np.concatenate([site_ref, lig_ref]).astype(float)
    ns = len(site_idx)
    Xb = np.asarray(X[:, both], dtype=float)
    out = []
    for p in perms:
        order = np.concatenate([np.arange(ns), ns + np.asarray(p)])
        out.append(rmsd_to_reference(Xb[:, order], ref, np.arange(ns), np.arange(ns, len(both))))
    r = np.array(out)
    if softmin is None or len(r) == 1:
        return r.min(0)
    w = np.exp(-(r - r.min(0)) / softmin)
    return (w * r).sum(0) / w.sum(0)


def equivalent_orders(mol: Any, names: Sequence[str], limit: int = 100000) -> np.ndarray:
    """Every order of the atoms ``names`` of a ligand that its heavy-atom graph cannot tell apart.

    ``mol`` is the chemical component without hydrogens, its atoms named by the property ``name``. Atoms match
    on element and bonds on connectivity alone: a chemical component writes one resonance form (a phosphate as
    one P=O and two P-O), and the model names equivalent oxygens without regard to it. Returns permutations of
    the positions in ``names``, the identity first.
    """
    from rdkit import Chem

    graph = Chem.RWMol(mol)
    for atom in graph.GetAtoms():
        atom.SetFormalCharge(0)
        atom.SetIsAromatic(False)
        atom.SetNoImplicit(True)
        atom.SetNumExplicitHs(0)
    for bond in graph.GetBonds():
        bond.SetBondType(Chem.BondType.SINGLE)
        bond.SetIsAromatic(False)
    g = graph.GetMol()
    g.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(g)
    pos = {n: k for k, n in enumerate(names)}
    order = [a.GetProp("name") for a in g.GetAtoms()]
    ident = np.arange(len(names), dtype=np.int64)
    if set(order) != set(names):
        return ident[None]
    matches = g.GetSubstructMatches(g, uniquify=False, useChirality=False, maxMatches=limit)
    if len(matches) >= limit:
        raise ValueError(f"at least {limit} equivalent orders; raise the limit")
    perms = []
    for match in matches:
        perm = np.empty(len(names), dtype=np.int64)
        for q, t in enumerate(match):
            perm[pos[order[q]]] = pos[order[t]]
        if not np.array_equal(perm, ident):
            perms.append(perm)
    return np.stack([ident, *perms])


def nucleotide_pose(X: np.ndarray, keys: Sequence[tuple[str, int, str]], reference: Path, mol: Any) -> np.ndarray:
    """RMSD of the nucleotide of every structure to its crystal pose: the smallest over every equivalent order
    of its atoms, after superposing its site without switch I.

    The variable the runs store keeps two of the twelve (GDP) or twenty-four (GppNHp) orders, which splits one
    pose into bands, and its site holds three residues of switch I, so that a displaced switch moves the fit.
    """
    with np.load(reference, allow_pickle=False) as z:
        site_idx, lig_idx = z["site_idx"], z["lig_idx"]
    number = np.array([keys[i][1] for i in site_idx])
    return pose_rmsd(X, reference, orders=equivalent_orders(mol, [keys[i][2] for i in lig_idx]),
                     site=~((number >= SWITCH_I[0]) & (number <= SWITCH_I[1])))


def accuracy(paths: PaperPaths, inputs: Sequence[str] | None = None, *, nucleotide_rows: str = "dumped", write: bool = True,
             log: Callable[[str], None] = _log) -> dict[str, Any]:
    """The independent ensemble of each input against the crystal of its state (see the module docstring).

    The pose of the nucleotide needs the ligand-template folder of Boltz
    (:attr:`~tps_cofolding_paper.settings.PaperPaths.boltz_mols`) and is left out without it. It is taken over
    the dumped structures like every other measure; with ``nucleotide_rows="ensemble"`` over every row of the
    terminal ensemble up to the analysed round, which is what the bars of the paper show for the nucleotide
    alone.
    """
    if nucleotide_rows not in ("dumped", "ensemble"):
        raise ValueError(f"nucleotide_rows must be 'dumped' or 'ensemble'; got {nucleotide_rows!r}")
    out: dict[str, Any] = {}
    fold = {"domain I": [r for r in range(1, 211) if not 40 <= r <= 61], "domain II": list(range(211, 311)),
            "domain III": list(range(311, 404))}
    analysed = {c.input: c.analysed_round for c in eftu_cells(paths.reproduce) if c.independent}
    for c in inputs or INPUTS:
        run = paths.tree_run("eftu_cells", INPUTS[c], "iid")
        files = sorted(glob.glob(str(run / "checkpoints" / "step_*" / "structures" / "all_walkers.npz")))
        cifs = sorted(glob.glob(str(run / "checkpoints" / "step_*" / "structures" / "r000_w*.cif")))
        if not files or not cifs:
            log(f"{c}: no dumped structures below {run}")
            continue
        parts = []
        for f in files:
            with np.load(f) as z:
                parts.append(z["coords"][z["replica_idx"] == 0])
        X = np.concatenate(parts).astype(float)
        keys, _names, _x = read_atoms(cifs[0])
        ca = np.array([i for i, k in enumerate(keys) if k[0] == PROTEIN_CHAIN and k[2] == "CA"])
        C = X[:, ca]
        ref, ok = crystal_calpha(paths, CRYSTAL[c], ca)

        def idx(residues) -> np.ndarray:
            return np.array([r - 1 for r in residues if ok[r - 1]])

        res = {f"fold of {name}": rmsd_to_reference(C, ref, idx(rr), idx(rr)) for name, rr in fold.items()}
        res["switch I"] = rmsd_to_reference(C, ref, idx(range(1, 211)), idx(range(45, 62)))
        res["domain arrangement"] = rmsd_to_reference(C, ref, idx(range(211, 404)), idx(range(1, 211)))
        if c in NUCLEOTIDE and paths.boltz_mols is not None:
            from tps_cofolding_paper.handedness.driver import template_molecule

            code, file = NUCLEOTIDE[c]
            reference = paths.xtal_ref("eftu_switch", file)
            mol = template_molecule(paths, code)
            if nucleotide_rows == "dumped":
                res["nucleotide pose"] = nucleotide_pose(X, keys, reference, mol)
            else:
                e = TerminalEnsemble(run)
                with np.load(reference, allow_pickle=False) as z:
                    cols = np.unique(np.concatenate([z["site_idx"], z["lig_idx"]]))
                rows = np.flatnonzero(e.round <= analysed[c])
                xyz, parts = e.all_coords(), []
                for k in range(0, len(rows), 4096):
                    chunk = np.zeros((len(rows[k:k + 4096]), len(keys), 3))
                    chunk[:, cols] = np.asarray(xyz[rows[k]:rows[k:k + 4096][-1] + 1][:, cols], dtype=float)
                    parts.append(nucleotide_pose(chunk, keys, reference, mol))
                res["nucleotide pose"] = np.concatenate(parts)
        elif c in NUCLEOTIDE:
            log(f"{c}: no ligand-template folder of Boltz (TPS_PAPER_BOLTZ_MOLS); the pose of the nucleotide is left out")
        if c == "ternary":
            res["tRNA pose"] = pose_rmsd(X, paths.xtal_ref("eftu_switch", "eftu_ternary_trna_1TTT.npz"))
        if c == "aurodox":
            res["aurodox pose"] = pose_rmsd(X, paths.xtal_ref("eftu_switch", "eftu_aurodox_mau_1HA3.npz"), softmin=0.1)
        out[INPUTS[c]] = {"crystal": CRYSTAL[c], "own_crystal": c != "apo", "n_structures": int(len(X)),
                          "n_ca_resolved": int(ok.sum()), "nucleotide_rows": nucleotide_rows if "nucleotide pose" in res else None,
                          "metrics": {k: [round(float(t), 3) for t in np.percentile(v[np.isfinite(v)], [10, 50, 90])]
                                      for k, v in res.items()}}
        if c == "aurodox":
            out[INPUTS[c]]["aurodox_within_2A"] = round(float((res["aurodox pose"] <= 2.0).mean()), 4)
        log(f"{c} against {CRYSTAL[c]}, {len(X)} structures: " + ", ".join(f"{k} {v[1]}" for k, v in out[INPUTS[c]]["metrics"].items()))
    if write:
        _write(paths, "accuracy_iid.json", out)
    return out


# ---------------------------------------------------------------------------------------------------- motions
def _calpha(keys, lo: int, hi: int) -> dict[int, int]:
    return {k[1]: i for i, k in enumerate(keys) if k[0] == PROTEIN_CHAIN and k[2] == "CA" and lo <= k[1] <= hi}


def _on(X: np.ndarray, keys, frame: np.ndarray, keys0, part: tuple[int, int]) -> np.ndarray:
    """``X`` superposed on the structure ``frame`` over the C-alpha atoms of the residues ``part``."""
    a, b = _calpha(keys, *part), _calpha(keys0, *part)
    res = sorted(set(a) & set(b))
    return superpose(X, X[[a[r] for r in res]], frame[[b[r] for r in res]])


def ring_through(names: Sequence[str], X: np.ndarray, start: str, size: int = 6, bond: float = 1.75) -> list[str]:
    """The atoms of the ring of ``size`` members through the atom ``start``, bonds read from distances."""
    i0 = list(names).index(start)
    nb = [np.flatnonzero((np.linalg.norm(X - X[i], axis=1) < bond) & (np.arange(len(X)) != i)) for i in range(len(X))]

    def walk(path):
        if len(path) == size:
            return path if i0 in nb[path[-1]] else None
        for j in nb[path[-1]]:
            if j not in path:
                got = walk(path + [j])
                if got:
                    return got
        return None

    ring = walk([i0])
    if ring is None:
        raise ValueError(f"no {size}-ring through {start}")
    return [names[i] for i in ring]


def ternary_motion(first: Path, second: Path) -> dict[str, Any]:
    """Between two structures of the ternary complex superposed on domains II and III: the turn of domain I and
    of the tRNA, and the shift of the anticodon arm."""
    k0, _n0, X0 = read_atoms(first)
    k1, _n1, X1 = read_atoms(second)
    X1 = _on(X1, k1, X0, k0, DOMAINS_II_III)
    a, b = _calpha(k0, *DOMAIN_I), _calpha(k1, *DOMAIN_I)
    res = sorted(set(a) & set(b))
    P0, P1 = X0[[a[r] for r in res]], X1[[b[r] for r in res]]
    turn = rigid_turn(P0, P1)
    disp = np.linalg.norm(P1 - P0, axis=1)
    p0 = {k[1]: i for i, k in enumerate(k0) if k[0] == "B" and k[2] == "P"}
    p1 = {k[1]: i for i, k in enumerate(k1) if k[0] == "B" and k[2] == "P"}
    both = sorted(set(p0) & set(p1))
    R, _t = best_fit(X0[[p0[r] for r in both]], X1[[p1[r] for r in both]])
    arm = [r for r in both if 27 <= r <= 43]
    return {"fixed": "C-alpha of residues 211-403", "domain_I_turn_deg": turn.angle, "rigid_residual_A": turn.residual,
            "domain_I_ca_rms_A": turn.rms, "domain_I_ca_max_A": turn.largest, "most_displaced_residue": int(res[int(np.argmax(disp))]),
            "hinge_from_domain_I_centroid_A": float(np.linalg.norm(P0.mean(0) - turn.point)),
            "tRNA_turn_deg": rotation_angle(R),
            "anticodon_arm_shift_A": (float(np.linalg.norm(X1[[p1[r] for r in arm]].mean(0) - X0[[p0[r] for r in arm]].mean(0)))
                                      if arm else None)}


def _ligand(keys, names, X: np.ndarray, code: str) -> dict[str, np.ndarray]:
    return {k[2]: X[i] for i, (k, n) in enumerate(zip(keys, names)) if n == code}


def aurodox_path_motion(files: dict[str, Path], order: Sequence[str] = AURODOX_PATH_1,
                        hinge_keys: Sequence[str] = ("S10", "S8", "T7-8-0", "S7")) -> dict[str, Any]:
    """Along path 1 of the aurodox pose plane, every structure against the first after superposing domain I:
    the turn of domains II and III as one body, and the shift, turn and internal change of the antibiotic, also
    in the frame of domains II and III. The hinge is the mean axis of the open structures ``hinge_keys``."""
    k0, n0, X0 = read_atoms(files[order[0]])
    lig0 = _ligand(k0, n0, X0, "MAU")
    names = sorted(lig0)
    A = np.array([lig0[n] for n in names])
    ring = ring_through(names, A, "N1")
    long_axis = np.linalg.svd(A - A.mean(0))[2][0]
    proj = (A - A.mean(0)) @ long_axis
    ring_i = [names.index(n) for n in ring]
    if proj[ring_i].mean() > 0:
        proj = -proj  # the pyridone ring is the low end
    far_i = list(np.argsort(proj)[-8:])
    d0 = _calpha(k0, *DOMAINS_II_III)
    out: dict[str, Any] = {}
    geometry = {}
    for key in order[1:]:
        k1, n1, X1 = read_atoms(files[key])
        X1 = _on(X1, k1, X0, k0, DOMAIN_I)
        d1 = _calpha(k1, *DOMAINS_II_III)
        res = sorted(set(d0) & set(d1))
        P0, P1 = X0[[d0[r] for r in res]], X1[[d1[r] for r in res]]
        turn = rigid_turn(P0, P1)
        lig = _ligand(k1, n1, X1, "MAU")
        B = np.array([lig[n] for n in names])
        m = body_motion(A, B)
        d = np.linalg.norm(B - A, axis=1)
        inside = body_motion(A, superpose(B, P1, P0))
        out[key] = {"domains_turn_deg": turn.angle, "domains_rigid_residual_A": turn.residual, "aurodox_shift_A": m.shift,
                    "aurodox_turn_deg": m.turn, "aurodox_internal_A": m.internal, "aurodox_ring_end_A": float(d[ring_i].mean()),
                    "aurodox_far_end_A": float(d[far_i].mean()),
                    "in_domains_frame": {"shift_A": inside.shift, "turn_deg": inside.turn, "rmsd_A": inside.rmsd}}
        geometry[key] = turn
    have = [k for k in hinge_keys if k in geometry]
    if have:
        ref = geometry[have[0]].axis
        axes = np.array([geometry[k].axis * np.sign(geometry[k].axis @ ref) for k in have])
        hinge_axis = axes.mean(0) / np.linalg.norm(axes.mean(0))
        hinge = np.mean([geometry[k].point for k in have], axis=0)
        for key in out:
            out[key]["axis_to_hinge_deg"] = float(np.degrees(np.arccos(np.clip(abs(geometry[key].axis @ hinge_axis), 0, 1))))
        ca = _calpha(k0, 1, 403)
        res = sorted(ca)
        dist = np.linalg.norm(np.cross(X0[[ca[r] for r in res]] - hinge, hinge_axis), axis=1)
        out["hinge_residues"] = [int(res[i]) for i in np.argsort(dist)[:5]]
    out["pyridone_ring"], out["far_end"] = ring, [names[i] for i in far_i]
    return out


def aurodox_branch_motion(frame: Path, first: Path, last: Path) -> dict[str, Any]:
    """The antibiotic between the first and the last state of a branch, both superposed on domain I of the
    structure ``frame``: shift of its centroid, turn, internal change and RMSD."""
    kf, _nf, Xf = read_atoms(frame)
    ka, na, Xa = read_atoms(first)
    kb, nb, Xb = read_atoms(last)
    la = _ligand(ka, na, _on(Xa, ka, Xf, kf, DOMAIN_I), "MAU")
    lb = _ligand(kb, nb, _on(Xb, kb, Xf, kf, DOMAIN_I), "MAU")
    names = [n for n in la if n in lb]
    A, B = np.array([la[n] for n in names]), np.array([lb[n] for n in names])
    m = body_motion(A, B)
    d = np.linalg.norm(B - A, axis=1)
    return {"shift_A": m.shift, "turn_deg": m.turn, "internal_A": m.internal, "rmsd_A": m.rmsd, "n_atoms": len(names),
            "far_atom": names[int(np.argmax(d))], "far_atom_A": float(d.max())}


def motions(paths: PaperPaths, inputs: Sequence[str] | None = None, *, write: bool = True,
            log: Callable[[str], None] = _log) -> dict[str, Any]:
    """What moves between the representative structures of the ternary and the aurodox planes."""
    out: dict[str, Any] = {}
    if not inputs or "ternary" in inputs:
        m = _marks(paths, "ternary-trna")
        if {"S1", "S2"} <= set(m):
            out["ternary-trna"] = {"from": "S1", "to": "S2",
                                   **ternary_motion(paths.find_structure(m["S1"]["cif"]), paths.find_structure(m["S2"]["cif"]))}
            log(f"ternary complex, state 2 against state 1: domain I turns by {out['ternary-trna']['domain_I_turn_deg']:.2f} degrees")
    if not inputs or "aurodox" in inputs:
        m = _marks(paths, "aurodox-antibiotic")
        files = {k: paths.find_structure(v["cif"]) for k, v in m.items()}
        if set(AURODOX_PATH_1) <= set(files):
            route = _load(paths, "aurodox-antibiotic_route.json") or {}
            out["aurodox-antibiotic"] = {"fixed": "C-alpha of residues 1-210", "shown_as": state_numbers(route) if route else {},
                                         "path_1": aurodox_path_motion(files),
                                         "branches": {f"{a}->{b}": aurodox_branch_motion(files[AURODOX_PATH_1[0]], files[a], files[b])
                                                      for a, b in AURODOX_BRANCHES if a in files and b in files}}
            p1 = out["aurodox-antibiotic"]["path_1"]
            log("aurodox, path 1: the antibiotic turns by " + ", ".join(f"{k} {p1[k]['aurodox_turn_deg']:.0f}" for k in AURODOX_PATH_1[1:])
                + "; domains II-III by " + ", ".join(f"{k} {p1[k]['domains_turn_deg']:.1f}" for k in AURODOX_PATH_1[1:]))
    if write:
        _write(paths, "motions.json", out)
    return out


# ---------------------------------------------------------------------------------------------------- contacts
def overlaps_of(keys: Sequence[tuple[str, int, str]], names: Sequence[str], X: np.ndarray, chains: Sequence[str] | None = None,
                settings: OverlapSettings = OverlapSettings()) -> list[dict[str, Any]]:
    """The overlaps of one structure: pairs of heavy atoms of different residues closer than 1.80 angstrom,
    without the links of the chains and the ester bond of the aminoacyl-tRNA. With ``chains`` only the atoms of
    those chains are looked at (``("A",)``: the protein alone)."""
    at = {k: i for i, k in enumerate(keys)}
    bonded = chain_links(keys, ("C", "N")) | chain_links(keys, ("O3'", "P"))
    if all(k in at for k in ESTER_BOND):
        i, j = at[ESTER_BOND[0]], at[ESTER_BOND[1]]
        bonded.add((min(i, j), max(i, j)))
    residue: list[Any] = [(k[0], k[1]) for k in keys]
    if chains is not None:  # an atom of another chain is a residue of its own that nothing can reach
        far = np.array([k[0] not in chains for k in keys])
        X = np.where(far[:, None], np.nan, X)

    def label(i: int) -> str:
        return f"{keys[i][0]}:{names[i]}{keys[i][1]}:{keys[i][2]}"

    ok = np.isfinite(X).all(1)
    index = np.flatnonzero(ok)
    back = {int(k): int(i) for k, i in enumerate(index)}
    sub_bonded = {(a_, b_) for a_, b_ in ((np.searchsorted(index, i), np.searchsorted(index, j)) for i, j in bonded if ok[i] and ok[j])}
    pairs = overlapping_pairs(X[ok], [residue[i] for i in index], sub_bonded, settings)
    return [{"atoms": [label(back[i]), label(back[j])], "distance_A": d} for i, j, d in pairs]


def structure_overlaps(path: Path, settings: OverlapSettings = OverlapSettings()) -> tuple[int, list[dict[str, Any]]]:
    """The number of heavy atoms of a structure file and its overlaps (:func:`overlaps_of`)."""
    keys, names, X = read_atoms(path)
    return len(X), overlaps_of(keys, names, X, None, settings)


def phe_contacts(path: Path, settings: OverlapSettings = OverlapSettings()) -> list[str]:
    """The protein residues with a heavy atom within 4 angstrom of the Phe of the aminoacyl-tRNA (chain E), as
    residue name and number in the numbering of the paper."""
    keys, names, X = read_atoms(path)
    phe = [i for i, k in enumerate(keys) if k[0] == "E"]
    prot = [i for i, k in enumerate(keys) if k[0] == PROTEIN_CHAIN]
    res = [(k[0], k[1], n) for k, n in zip(keys, names)]
    found = residues_in_contact(X, res, phe, prot, settings)
    return [f"{n.capitalize()}{r + THERMUS_OFFSET}" for _c, r, n in sorted(found, key=lambda t: t[1])]


def contacts(paths: PaperPaths, inputs: Sequence[str] | None = None, *, write: bool = True,
             log: Callable[[str], None] = _log) -> dict[str, Any]:
    """Overlaps of every representative structure of the ternary complex, and the residues that hold its Phe."""
    out: dict[str, Any] = {"overlap_below_A": OverlapSettings().overlap, "structures": {}}
    for short, _x, _y in PLANES["ternary"]:
        for key, m in _marks(paths, f"ternary-{short}").items():
            f = paths.find_structure(m["cif"])
            if not Path(f).is_file():
                continue
            n, pairs = structure_overlaps(f)
            out["structures"][f"ternary-{short}_{key}"] = {"n_heavy_atoms": n, "overlaps": pairs, "phe_contacts": phe_contacts(f)}
            log(f"ternary-{short} {key}: {n} heavy atoms, {len(pairs)} overlaps")
    by_contact: dict[str, list[float]] = {}
    for rec in out["structures"].values():
        for p in rec["overlaps"]:
            by_contact.setdefault(" / ".join(p["atoms"]), []).append(p["distance_A"])
    out["recurring"] = {k: {"structures": len(v), "min_A": min(v), "max_A": max(v)} for k, v in sorted(by_contact.items(), key=lambda kv: -len(kv[1]))}
    if write:
        _write(paths, "contacts.json", out)
    return out


# ---------------------------------------------------------------------------------------------------- members
def _summary(v: np.ndarray) -> dict[str, Any]:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if not len(v):
        return {}
    return {"median": float(np.median(v)), "q10": float(np.percentile(v, 10)), "q90": float(np.percentile(v, 90)), "n": int(len(v))}


def domain_geometry(CA: np.ndarray, residues: np.ndarray, refs: dict[str, dict[int, np.ndarray]]) -> dict[str, np.ndarray]:
    """Per structure, for each crystal: the C-alpha RMSD of domain I after superposing domains II and III on the
    crystal, the angle of the rotation that then carries domain I onto the crystal, and the RMSD that remains."""
    out = {}
    core = (residues >= DOMAINS_II_III[0]) & (residues <= DOMAINS_II_III[1])
    dom = (residues >= DOMAIN_I[0]) & (residues <= DOMAIN_I[1])
    for name, ref in refs.items():
        keep = np.array([r in ref for r in residues])
        Rf = np.array([ref.get(int(r), np.full(3, np.nan)) for r in residues])
        c, d = core & keep, dom & keep
        rm, rot, internal = [], [], []
        for x in CA:
            y = superpose(x, x[c], Rf[c])
            rm.append(float(np.sqrt(np.mean(np.sum((y[d] - Rf[d]) ** 2, axis=1)))))
            R, t = best_fit(y[d], Rf[d])
            rot.append(rotation_angle(R))
            internal.append(float(np.sqrt(np.mean(np.sum((y[d] @ R.T + t - Rf[d]) ** 2, axis=1)))))
        out[f"domI_rmsd_{name}"], out[f"domI_rotation_{name}"], out[f"domI_internal_{name}"] = map(np.array, (rm, rot, internal))
    return out


def crystal_displacement(residues: np.ndarray, A: dict[int, np.ndarray], B: dict[int, np.ndarray]) -> np.ndarray:
    """Per-residue C-alpha displacement between two crystals after superposing their domains II and III."""
    both = [int(r) for r in residues if int(r) in A and int(r) in B]
    core = [r for r in both if DOMAINS_II_III[0] <= r <= DOMAINS_II_III[1]]
    R, t = best_fit(np.array([A[r] for r in core]), np.array([B[r] for r in core]))
    d = np.full(len(residues), np.nan)
    for k, r in enumerate(residues):
        if int(r) in A and int(r) in B:
            d[k] = float(np.linalg.norm(A[int(r)] @ R.T + t - B[int(r)]))
    return d


def input_members(c: str, cells: Sequence[tuple[Any, Any]], paths: PaperPaths,
                  log: Callable[[str], None] = _log) -> dict[str, Any]:
    """The structural reading of the marks of every plane of the input ``c``; ``cells`` are its cells with their
    terminal ensembles, ``(cell of the table, ensemble)``."""
    pp = plane_paths(paths)
    first = cells[0][1]
    ca = {r: i for (ch, r, a), i in first.atom_index().items() if ch == PROTEIN_CHAIN and a == "CA"}
    residues = np.array(sorted(ca))
    cols = np.array([ca[r] for r in residues])
    refs = {}
    for name in ("1EXM", "1TUI"):
        x, ok = crystal_calpha(paths, name, cols)
        refs[name] = {int(r): x[k] for k, r in enumerate(residues) if ok[k]}
    x, ok = crystal_calpha(paths, "1TTT", cols)
    ttt = {int(r): x[k] for k, r in enumerate(residues) if ok[k]}
    doc_out: dict[str, Any] = {"input": c, "planes": {}, "crystal_displacement": {
        "residues": residues.tolist(), "1EXM->1TUI": crystal_displacement(residues, refs["1EXM"], refs["1TUI"]).tolist(),
        "1EXM->1TTT": crystal_displacement(residues, refs["1EXM"], ttt).tolist()}}
    ref_all = np.array([refs["1EXM"].get(int(r), np.full(3, np.nan)) for r in residues])
    fit = np.flatnonzero((residues >= DOMAINS_II_III[0]) & (residues <= DOMAINS_II_III[1])
                         & np.array([int(r) in refs["1EXM"] for r in residues]))
    for short, cv_x, cv_y in PLANES[c]:
        plane = f"{c}-{short}"
        if not pp.document(plane).is_file() or not pp.structures_document(plane).is_file():
            continue
        doc = json.loads(pp.document(plane).read_text(encoding="utf-8"))
        size = ((doc["x"][1] - doc["x"][0]) / doc["nb"], (doc["y"][1] - doc["y"][0]) / doc["nb"])
        (sx, fx), (sy, fy) = _ANALYSIS_NAME[cv_x], _ANALYSIS_NAME[cv_y]
        triples = [(cell.method, np.column_stack([e.column(sx) * fx, e.column(sy) * fy]), e.round <= cell.analysed_round)
                   for cell, e in cells]
        rec: dict[str, Any] = {"cv_x": cv_x, "cv_y": cv_y, "marks": {}}
        means = {}
        for mk in json.loads(pp.structures_document(plane).read_text(encoding="utf-8"))["marks"]:
            k, rows = choose_representative(triples, mk["xy"], size, MEMBERS)
            if not len(rows):
                continue
            CA = cells[k][1].coords(rows)[:, cols]
            r = {"kind": mk["kind"], "xy": mk["xy"], "F": mk.get("F"), "same_as": mk.get("same_as"),
                 "members_from": cells[k][0].method, "n_members": int(len(rows))}
            r.update({name: _summary(v) for name, v in domain_geometry(CA, residues, refs).items()})
            mu, rmsf = mean_structure(CA, ref_all, fit)
            means[mk["key"]] = mu
            r["rmsf"] = rmsf.tolist()
            rec["marks"][mk["key"]] = r
        states = [key for key in rec["marks"] if key.startswith("S")]
        F = {f"S{st['id']}": st["F"] for st in doc["states"]}
        for key in states:
            rec["marks"][key]["F"] = F.get(key)
        if states:
            lowest = min(states, key=lambda key: F.get(key, 1e9))
            rec["reference_state"] = lowest
            for key, mu in means.items():
                rec["marks"][key]["displacement_from_reference"] = np.linalg.norm(mu - means[lowest], axis=1).tolist()
        doc_out["planes"][short] = rec
        log(f"{plane}: {len(rec['marks'])} marks read")
    return doc_out


def members(paths: PaperPaths, inputs: Sequence[str] | None = None, *, write: bool = True,
            log: Callable[[str], None] = _log) -> dict[str, Any]:
    """Structural reading of the marks of every plane over the generated structures near them."""
    out = {}
    for c in inputs or INPUTS:
        cells = []
        for cell in cells_of(c, paths):
            run = paths.tree_run("eftu_cells", cell.target, cell.method)
            if (run / ENSEMBLE_FILE).is_file():
                cells.append((cell, TerminalEnsemble(run)))
        if not cells:
            log(f"{c}: no terminal ensemble")
            continue
        out[c] = input_members(c, cells, paths, log)
        if write:
            _write(paths, f"insight/{c}.json", out[c])
    return out

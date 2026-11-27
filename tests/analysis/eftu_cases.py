"""Made-up inputs of the tests of the EF-Tu analyses: a surface with shallow hollows, a branching landscape
document, and coordinates of a body that turns.

Every array is built from sums and products of exactly representable numbers and from seeded random streams, so
that the original scripts (run once with the research code) and the port get the same input on
any machine.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from tps_cofolding.analysis import PooledSurface

NB = 120
METHODS = ("m1", "m2", "m3")
#: Stored documents whose routes are kept in slim form as references.
ROUTE_PLANES = ("aurodox-antibiotic", "gdp-couple", "apo-switch", "aurodox-switch")


def hollow_surface() -> PooledSurface:
    """Two states and two hollows cut out of paraboloids: one hollow behind a ridge, one on nearly flat land."""
    u = np.arange(NB, dtype=float)
    U, V = np.meshgrid(u, u, indexing="ij")

    def well(c, height, k):
        return height + k * ((U - c[0]) ** 2 + (V - c[1]) ** 2)

    F = np.minimum.reduce([well((30, 30), 0.0, 0.02), well((85, 80), 2.0, 0.02), well((58, 30), 3.0, 0.03),
                           well((30, 52), 9.25, 0.03)])
    sup = F <= 14.0
    edges = np.linspace(0.0, 12.0, NB + 1)
    nan = np.where(sup, 0.0, np.nan)
    return PooledSurface(F=np.where(sup, F, np.nan), ess=np.where(sup, 50.0, 0.0), sup=sup, err=nan + 0.125,
                         spread=nan, iid_ok=sup.copy(), xe=edges, ye=edges.copy(),
                         per_method={m: np.where(sup, F, np.nan) + 0.25 * k for k, m in enumerate(METHODS)}, excluded={},
                         labels=np.zeros((NB, NB), dtype=int))


def hollow_document(surface: PooledSurface) -> dict[str, Any]:
    """The consensus of that surface before its hollows are connected: two states, no string, four hollows (one
    behind a ridge, one on flat land, one at a state, one that only two methods reproduce)."""
    def state(i, u, F, p):
        return {"id": i, "u": [float(u[0]), float(u[1])], "bin": [int(u[0]), int(u[1])], "xy": surface.centre(u), "F": F,
                "layer": "pooled", "iid_count": None, "population_pooled": p, "shallow": False, "methods": list(METHODS), "scale": "full"}

    def hollow(u, methods, F):
        return {"u": [float(u[0]), float(u[1])], "xy": surface.centre(u), "methods": list(methods),
                "F_by_method": {m: F + 0.25 * k for k, m in enumerate(methods)}, "barrier_to_merge": 0.5, "merged_into_u": [30.0, 30.0]}

    return {"target": "made_up", "cv_x": "x", "cv_y": "y", "x": [0.0, 12.0], "y": [0.0, 12.0], "nb": NB, "cells": [],
            "readings": list(METHODS), "rule": {}, "states": [state(1, (30, 30), 0.0, 0.75), state(2, (85, 80), 2.0, 0.25)],
            "rejected_minima": [], "edges": [], "core_view": None,
            "shallow_hollows": [hollow((58, 30), METHODS, 3.0), hollow((30, 52), METHODS, 9.25), hollow((31, 31), METHODS, 0.04),
                                hollow((70, 70), METHODS[:2], 5.0)]}


def tree_document() -> dict[str, Any]:
    """A landscape document whose states branch: a chain 1-2-3-4 with the branches 2-5-6 and 3-7. The string of
    2-5 runs along that of 2-3 before it leaves it. State 2 is the most populated; state 8 is reached by no
    string."""
    pos = {1: (1.0, 1.0), 2: (3.0, 1.0), 3: (5.0, 1.0), 4: (7.0, 1.0), 5: (4.0, 3.0), 6: (4.0, 5.0), 7: (5.0, -1.0), 8: (9.0, 5.0)}
    F = {1: 2.0, 2: 0.0, 3: 1.0, 4: 3.0, 5: 4.0, 6: 5.0, 7: 6.0, 8: 7.0}
    pop = {1: 0.125, 2: 0.5, 3: 0.25, 4: 0.0625, 5: 0.03125, 6: 0.015625, 7: 0.0078125, 8: 0.0}
    n = 60
    s = np.arange(n) / (n - 1)

    def line(a, b, via=None):
        pts = [pos[a]] + ([via] if via else []) + [pos[b]]
        seg = np.array(pts, dtype=float)
        d = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(seg, axis=0).T))])
        t = s * d[-1]
        return np.column_stack([np.interp(t, d, seg[:, 0]), np.interp(t, d, seg[:, 1])])

    def edge(a, b, top, via=None, ts=True, inter=False):
        xy = line(a, b, via)
        f = F[a] + (F[b] - F[a]) * s + top * 4.0 * s * (1.0 - s)
        k = int(np.argmax(f))
        e = {"from": a, "to": b, "valid": True, "string_xy": xy.tolist(), "F": f.tolist(), "s": s.tolist(),
             "transition_states": [{"xy": xy[k].tolist(), "F": float(f[k]), "s": float(s[k]), "k": k}] if ts else [],
             "intermediates": [{"xy": xy[20].tolist(), "F": float(f[20]), "s": float(s[20]), "k": 20, "is_2d_minimum": True,
                                "persistence": 1.0}] if inter else [],
             "layer": "pooled", "scale": "full"}
        return e

    return {"target": "tree", "cv_x": "x", "cv_y": "y", "x": [0.0, 12.0], "y": [-2.0, 10.0], "nb": NB,
            "states": [{"id": i, "xy": list(pos[i]), "F": F[i], "population_pooled": pop[i], "layer": "pooled", "scale": "full"}
                       for i in pos],
            "edges": [edge(1, 2, 3.0), edge(2, 3, 2.0, inter=True), edge(3, 4, 4.0, ts=False), edge(2, 5, 5.0, via=(4.0, 1.0)),
                      edge(5, 6, 2.0), edge(3, 7, 6.0)]}


def slim_document(document: dict[str, Any]) -> dict[str, Any]:
    """What a route reads of a landscape document."""
    def mark(m):
        return {k: m[k] for k in ("xy", "F", "s", "k", "is_2d_minimum", "persistence") if k in m}

    return {"x": document["x"], "y": document["y"], "nb": document["nb"],
            "states": [{k: s.get(k) for k in ("id", "xy", "F", "population_pooled", "layer", "scale")} for s in document["states"]],
            "edges": [{"from": e["from"], "to": e["to"], "valid": e.get("valid"), "string_xy": e.get("string_xy"), "F": e.get("F"),
                       "transition_states": [mark(m) for m in e.get("transition_states", [])],
                       "intermediates": [mark(m) for m in e.get("intermediates", [])], "layer": e.get("layer"), "scale": e.get("scale")}
                      for e in document["edges"]]}


def turning_body(seed: int = 7, n: int = 40) -> dict[str, np.ndarray]:
    """A fixed part and a moving part in two structures: the moving part turned by a known rotation about a
    known axis with a little noise, and the second structure moved as a whole."""
    rng = np.random.default_rng(seed)
    fixed = rng.normal(size=(n, 3)) * 8.0
    moving = rng.normal(size=(n, 3)) * 6.0 + np.array([20.0, 0.0, 0.0])
    axis = np.array([1.0, 2.0, 2.0]) / 3.0
    angle = np.radians(37.0)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
    point = np.array([12.0, -3.0, 4.0])
    turned = (moving - point) @ R.T + point + rng.normal(size=(n, 3)) * 0.05
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.linalg.det(q))
    shift = np.array([3.0, -5.0, 9.0])
    return {"fixed_0": fixed, "moving_0": moving, "fixed_1": fixed @ q.T + shift, "moving_1": turned @ q.T + shift,
            "ensemble": moving[None] + rng.normal(size=(12, n, 3)) * 0.5}


# ------------------------------------------------------------------------- a made-up complex in the layout of EF-Tu
#: residues of the made-up protein chain: six of domain I and six of domains II-III, in the model's numbering
RESIDUES = tuple(range(205, 217))
RUN_METHODS = {"iid": 31, "opes_metad": 32, "composite_metad": 33}
ROUNDS, WALKERS = 30, 40
#: the two states on the plane (domain I RMSD to the compact crystal, tRNA RMSD): centre, share per method
STATES = (((0.75, 2.4), {"iid": 0.97, "opes_metad": 0.6, "composite_metad": 0.55}),
          ((2.6, 4.4), {"iid": 0.03, "opes_metad": 0.4, "composite_metad": 0.45}))
STORED_NAMES = ("rmsd_to_gdp_form", "rmsd_to_gtp_form", "rmsd_to_gtp_switch1", "rmsd_to_gdp_switch1", "trna_rmsd_xtal",
                "acceptor_rmsd_xtal", "ligand_rmsd_gnp_xtal")


def complex_atoms() -> tuple[list[tuple[str, int, str, str, str]], np.ndarray]:
    """Atoms ``(chain, residue number, residue name, atom name, element)`` of a made-up complex with the chains
    of the ternary input: a protein (A), two nucleotides (B), a nucleotide ligand (C) and a Phe (E, residue 1)."""
    rng = np.random.default_rng(11)
    atoms, xyz = [], []
    for k, num in enumerate(RESIDUES):
        ca = np.array([3.8 * k, 3.0 * np.sin(0.8 * k), 3.0 * np.cos(0.8 * k)])
        for atom, element, shift in (("N", "N", (-1.2, 0.3, 0.1)), ("CA", "C", (0, 0, 0)), ("C", "C", (1.3, 0.4, -0.2)), ("O", "O", (1.6, 1.5, -0.4))):
            atoms.append(("A", num, "ALA", atom, element))
            xyz.append(ca + np.array(shift) + 0.05 * rng.normal(size=3))
    for k, (num, name) in enumerate(((75, "C"), (76, "A"))):
        p = np.array([10.0 + 6.0 * k, 9.0, 2.0])
        for atom, element, shift in (("P", "P", (0, 0, 0)), ("O3'", "O", (4.4, 0.6, 0.2)), ("C1'", "C", (2.0, 1.5, 0.5))):
            atoms.append(("B", num, name, atom, element))
            xyz.append(p + np.array(shift))
    for atom, shift in (("PA", (0, 0, 0)), ("O1A", (1.5, 0, 0))):
        atoms.append(("C", 1, "GNP", atom, atom[0]))
        xyz.append(np.array([30.0, -6.0, 0.0]) + np.array(shift))
    for atom, element, shift in (("N", "N", (0, 0, 0)), ("CA", "C", (1.4, 0.3, 0.0)), ("C", "C", (2.2, 1.5, 0.3))):
        atoms.append(("E", 1, "PHE", atom, element))
        xyz.append(np.array([19.0, 10.6, 2.2]) + np.array(shift))
    return atoms, np.array(xyz)


def write_complex_template(path) -> None:
    import gemmi

    atoms, xyz = complex_atoms()
    st = gemmi.Structure()
    model = gemmi.Model("1")
    for chain_name in ("A", "B", "C", "E"):
        chain = gemmi.Chain(chain_name)
        for num in sorted({a[1] for a in atoms if a[0] == chain_name}):
            res = gemmi.Residue()
            res.name = next(a[2] for a in atoms if a[0] == chain_name and a[1] == num)
            res.seqid = gemmi.SeqId(num, " ")
            for (c, n, _r, atom, element), p in zip(atoms, xyz):
                if c == chain_name and n == num:
                    at = gemmi.Atom()
                    at.name, at.element, at.pos = atom, gemmi.Element(element), gemmi.Position(*map(float, p))
                    res.add_atom(at)
            chain.add_residue(res)
        model.add_chain(chain)
    st.add_model(model)
    st.setup_entities()
    path.parent.mkdir(parents=True, exist_ok=True)
    st.make_mmcif_document().write_file(str(path))


def complex_ensemble(method: str) -> dict[str, np.ndarray]:
    """The arrays of the terminal ensemble of one made-up cell: in the second state domain I and the nucleotides
    are displaced."""
    rng = np.random.default_rng(RUN_METHODS[method])
    atoms, base = complex_atoms()
    n = ROUNDS * WALKERS
    state = (rng.random(n) < STATES[1][1][method]).astype(int)
    centre = np.array([STATES[k][0] for k in (0, 1)])[state]
    x = base[None] + 0.12 * rng.normal(size=(n, len(atoms), 3))
    dom1 = np.array([a[0] == "A" and a[1] <= 210 for a in atoms])
    trna = np.array([a[0] in ("B", "E") for a in atoms])
    x[np.ix_(state == 1, np.flatnonzero(dom1))] += np.array([0.0, 2.5, 1.0])
    x[np.ix_(state == 1, np.flatnonzero(trna))] += np.array([1.5, 0.0, 2.0])
    coords = np.zeros((n, len(atoms) + 3, 3), dtype=np.float32)
    coords[:, :len(atoms)] = x
    dom_1exm = centre[:, 0] + 0.12 * rng.normal(size=n)
    trna_cv = centre[:, 1] + 0.16 * rng.normal(size=n)
    cv = np.column_stack([(36.0 - dom_1exm) / 10.0, dom_1exm / 10.0, rng.uniform(0.08, 0.16, n), rng.uniform(0.8, 1.1, n), trna_cv,
                          trna_cv + rng.uniform(0.0, 0.5, n), rng.uniform(0.2, 0.9, n)])
    return {"coords": coords, "sample_cvs": cv, "sample_times": np.repeat(np.arange(1, ROUNDS + 1), WALKERS).astype(float),
            "cv_names": np.array(STORED_NAMES)}


def write_complex_runs(runs, target: str = "eftu_ternary", tree: str = "eftu_switch_af3") -> dict:
    """Run folders of the made-up cells in the layout of the EF-Tu cells below ``runs``."""
    out = {}
    for method in RUN_METHODS:
        run = runs / tree / target / method
        write_complex_template(run / "checkpoints" / "step_000000000030" / "structures" / "r000_w000.cif")
        np.savez(run / "tps_terminal_ensemble.npz", **complex_ensemble(method))
        out[method] = run
    return out


# ------------------------------------------------------------------ dumped structures of a made-up 403-residue chain
def write_accuracy_case(runs, data, target: str = "eftu_gnp", tree: str = "eftu_switch_af3", n: int = 24, shift: float = 3.0) -> dict:
    """Dumped structures of an independent cell of a made-up protein of 403 C-alpha atoms and its crystal.

    Every structure is the crystal with noise of 0.2 angstrom; in addition domain I (residues 1 to 210) is moved
    by ``shift`` along one axis and switch I (45 to 61) by twice that. The crystal does not resolve residues 41
    to 44. Returns what was put in.
    """
    import gemmi

    rng = np.random.default_rng(5)
    k = np.arange(403)
    crystal = np.column_stack([8.0 * np.cos(0.35 * k) + 0.02 * k, 8.0 * np.sin(0.35 * k), 1.5 * k / 10.0]) + rng.normal(size=(403, 3)) * 0.3
    crystal[210:] += np.array([25.0, 0.0, 0.0])
    x = crystal[None] + 0.2 * rng.normal(size=(n, 403, 3))
    x[:, :210] += np.array([0.0, shift, 0.0])
    x[:, 44:61] += np.array([0.0, shift, 0.0])
    run = runs / tree / target / "iid"
    st = gemmi.Structure()
    model, chain = gemmi.Model("1"), gemmi.Chain("A")
    for i in range(403):
        res = gemmi.Residue()
        res.name, res.seqid = "ALA", gemmi.SeqId(i + 1, " ")
        at = gemmi.Atom()
        at.name, at.element, at.pos = "CA", gemmi.Element("C"), gemmi.Position(*map(float, crystal[i]))
        res.add_atom(at)
        chain.add_residue(res)
    model.add_chain(chain)
    st.add_model(model)
    st.setup_entities()
    for part, rows in (("step_000000000010", slice(0, n // 2)), ("step_000000000020", slice(n // 2, n))):
        folder = run / "checkpoints" / part / "structures"
        folder.mkdir(parents=True, exist_ok=True)
        st.make_mmcif_document().write_file(str(folder / "r000_w000.cif"))
        coords = np.zeros((n // 2 + 3, 406, 3), dtype=np.float32)
        coords[:n // 2, :403] = x[rows]
        np.savez(folder / "all_walkers.npz", coords=coords, replica_idx=np.array([0] * (n // 2) + [1, 2, 3]))
    mask = np.ones(403)
    mask[40:44] = 0.0
    pilot = data / "bm_targets" / "pilot"
    pilot.mkdir(parents=True, exist_ok=True)
    np.savez(pilot / "cryptic_apo_native_x1.npz", x1=crystal[None], atom_mask=mask[None])
    return {"n": n, "shift": shift, "noise": 0.2}

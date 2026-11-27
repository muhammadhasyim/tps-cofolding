"""A made-up target with stored structures, for the tests of the structure analyses.

Three cells (independent generation and two biased methods) of a twelve-residue chain with a six-atom ligand that
sits in one of four poses. The ligand has one stereocentre (``C1`` with the neighbours ``C2``, ``C3``, ``C4``),
and a share of the samples that depends on the pose carries its mirror image. Every cell is written as a run
folder with the two files the analysis reads: the terminal ensemble and one dumped structure that gives the atom
order. The stored variables carry the names of the Runs N' Poses cells (a score, the ligand RMSD, the pocket
coverage, the index of the nearest training pose, the shape term), with made-up values, and
:func:`write_training_pockets` writes two made-up training pockets. Everything is rebuilt from a seed, so the
tests need no stored input; the original scripts of the research code were run on the same
folders once and what they produced is stored.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

TARGET = "synthetic_pose"
PLANE = ("sucos_shape_pocket_qcov", "ligand_rmsd_xtal")
CV_NAMES = (*PLANE, "pocket_qcov", "sucos_ref", "sucos_shape")
CENTRE = "C1"
#: share of mirrored ligands per pose
MIRRORED = (0.6, 0.2, 0.5, 0.35)
#: the states by the second variable of the plane: (name, low, high)
BANDS = (("1", -np.inf, 2.45), ("3", 2.45, 3.1), ("2", 3.1, np.inf))
METHODS = {"iid": 11, "opes_metad": 12, "composite_metad": 13}
FOCUS, CORE = "ligand+near:6", "near:12"
N_ROUNDS, N_WALKERS = 40, 30
LAST_ROUND = {"iid": 40, "opes_metad": 36, "composite_metad": 40}
#: the poses of the ligand: shift of its atoms and where the pose lies on the plane
POSES = {"A": ((0.0, 0.0, 0.0), (1.0, 2.0)), "B": ((0.0, 2.6, 0.0), (1.6, 4.5)), "C": ((0.3, 0.2, 0.1), (1.05, 2.9)),
         "D": ((0.0, 1.3, 0.4), (1.3, 3.3))}
#: share of each pose per method (independent generation rarely leaves the first and never visits the last)
SHARES = {"iid": (0.9, 0.02, 0.08, 0.0), "opes_metad": (0.4, 0.3, 0.25, 0.05), "composite_metad": (0.35, 0.4, 0.2, 0.05)}
#: the ligand about its stereocentre C1: three bonded neighbours and two atoms farther out
LIGAND = ((0.0, 0.0, 0.0), (1.45, 0.2, 0.3), (-0.6, 1.3, 0.35), (-0.55, -0.9, 1.0), (2.3, 1.4, 0.9), (-1.9, 1.9, -0.6))
LIGAND_CENTRE = np.array([3.8 * 5 * 0.55, 0.5, 0.5])
_RESIDUES = ["GLY", "ALA", "SER", "ALA", "GLY", "ALA", "VAL", "ALA", "GLY", "ALA", "LEU", "ALA"]


def base_structure() -> tuple[list[tuple[str, int, str, str, str]], np.ndarray]:
    """Atoms ``(chain, residue number, residue name, atom name, element)`` and coordinates of the first pose."""
    rng = np.random.default_rng(3)
    atoms, xyz = [], []
    for i, name in enumerate(_RESIDUES):
        ca = np.array([3.8 * i * 0.55, 4.0 * np.sin(0.9 * i), 4.0 * np.cos(0.9 * i)])
        for atom, element, shift in (("N", "N", (-1.2, 0.3, 0.1)), ("CA", "C", (0, 0, 0)), ("C", "C", (1.3, 0.4, -0.2)),
                                     ("O", "O", (1.6, 1.5, -0.4))) + ((("CB", "C", (0.1, -1.1, 1.0)),) if name != "GLY" else ()):
            atoms.append(("A", i + 1, name, atom, element))
            xyz.append(ca + np.array(shift) + 0.05 * rng.normal(size=3))
    for k, p in enumerate(LIGAND):
        atoms.append(("B", 1, "LG1", f"C{k + 1}", "C"))
        xyz.append(LIGAND_CENTRE + np.array(p))
    return atoms, np.array(xyz)


def write_template(path: Path) -> None:
    import gemmi

    atoms, xyz = base_structure()
    st = gemmi.Structure()
    st.name = TARGET
    model = gemmi.Model("1")
    for chain_name in ("A", "B"):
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


def cell_arrays(method: str) -> dict[str, np.ndarray]:
    """The arrays of the terminal ensemble of one cell."""
    rng = np.random.default_rng(METHODS[method])
    atoms, base = base_structure()
    lig = np.array([a[2] == "LG1" for a in atoms])
    n = N_ROUNDS * N_WALKERS
    pose = rng.choice(len(POSES), size=n, p=SHARES[method])
    shifts = np.array([POSES[k][0] for k in POSES])[pose]
    centres = np.array([POSES[k][1] for k in POSES])[pose]
    coords = np.zeros((n, len(atoms) + 4, 3), dtype=np.float32)  # four rows of padding, as in a real ensemble
    x = base[None] + 0.15 * rng.normal(size=(n, len(atoms), 3))
    mirrored = rng.random(n) < np.array(MIRRORED)[pose]
    x[np.ix_(mirrored, np.flatnonzero(lig), [2])] = 2 * LIGAND_CENTRE[2] - x[np.ix_(mirrored, np.flatnonzero(lig), [2])]
    x[:, lig] += shifts[:, None, :] + 0.25 * rng.normal(size=(n, 1, 3))
    coords[:, :len(atoms)] = x
    cv = np.column_stack([centres[:, 0] + 0.05 * rng.normal(size=n), centres[:, 1] + 0.18 * rng.normal(size=n),
                          rng.uniform(0.3, 1.0, size=n), rng.integers(0, 2, size=n), rng.uniform(0.2, 0.9, size=n)]).astype(np.float32)
    cv[rng.random(n) < 0.02, 3] = np.nan  # a few samples without a nearest training pose
    return {"coords": coords, "sample_cvs": cv, "sample_times": np.repeat(np.arange(1, N_ROUNDS + 1), N_WALKERS).astype(float),
            "cv_names": np.array(CV_NAMES), "weights": np.exp(1.5 * rng.normal(size=n)).astype(np.float32)}


def write_runs(root: Path, *, compressed: bool = True, methods: tuple[str, ...] = tuple(METHODS)) -> dict[str, Path]:
    """Write the run folder of every cell below ``root`` and return them by method.

    ``compressed`` selects how the ensemble is stored; an uncompressed one is read through a memory map.
    """
    out = {}
    for method in methods:
        run = root / TARGET / method
        write_template(run / "checkpoints" / "step_000000000010" / "structures" / "r000_w000.cif")
        (np.savez_compressed if compressed else np.savez)(run / "tps_terminal_ensemble.npz", **cell_arrays(method))
        out[method] = run
    return out


def write_training_pockets(data: Path) -> Path:
    """Two made-up training pockets of the target, in the layout of the fetched data."""
    path = data / "sucos_refs" / TARGET / "boltz2.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"references": [{"covered_query_residues": [["A", n] for n in (4, 5, 6, 7, 8)]},
                                               {"covered_query_residues": [["A", n] for n in (5, 6, 9, 10)]}]}), encoding="utf-8")
    return path


def document(methods: tuple[str, ...] = tuple(METHODS)) -> dict:
    """A landscape document of the target: three states (the third on the core scale, the same conformation as
    the first), a transition state and two intermediates of which one is robust, and a far state no draw
    reaches."""
    return {
        "target": TARGET, "cv_x": PLANE[0], "cv_y": PLANE[1], "x": [0.4, 2.2], "y": [0.5, 6.5], "nb": 120,
        "core_view": {"x": [0.7, 1.9], "y": [1.2, 5.4], "nb": 120},
        "cells": [{"method": m} for m in methods],
        "states": [{"id": 1, "xy": [1.0, 2.0], "layer": "iid-supported", "scale": "full"},
                   {"id": 2, "xy": [1.6, 4.5], "layer": "biased consensus", "scale": "full"},
                   {"id": 3, "xy": [1.05, 2.9], "layer": "iid-supported", "scale": "core"},
                   {"id": 4, "xy": [2.15, 0.6], "layer": "biased consensus", "scale": "full"}],
        "edges": [{"from": 1, "to": 2, "layer": None, "scale": "full",
                   "transition_states": [{"xy": [1.3, 3.3], "F": 4.2, "s": 0.5}],
                   "intermediates": [{"xy": [1.05, 2.8], "F": 1.0, "s": 0.3, "is_2d_minimum": True, "persistence": 0.9},
                                     {"xy": [1.4, 3.8], "F": 3.0, "s": 0.7, "is_2d_minimum": True, "persistence": 0.4}]}],
    }


def write_document(folder: Path, methods: tuple[str, ...] = tuple(METHODS)) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{TARGET}.json"
    path.write_text(json.dumps(document(methods), indent=1), encoding="utf-8")
    return path


def strip_samples(seed: int = 5, n: int = 60000) -> dict[str, np.ndarray]:
    """A made-up table of samples for the section tests: two wells on (first distance, ring distance) joined by
    a bridge, log-weights that favour the first, a part of the rows without a weight."""
    rng = np.random.default_rng(seed)
    k = rng.choice(3, size=n, p=[0.55, 0.25, 0.2])
    cx, cr = np.array([4.8, 3.0, 3.9])[k], np.array([5.0, 9.3, 7.4])[k]
    sx, sr = np.array([0.35, 0.3, 0.45])[k], np.array([0.6, 0.7, 1.1])[k]
    x, r = (cx + sx * rng.normal(size=n)).astype(np.float32), (cr + sr * rng.normal(size=n)).astype(np.float32)
    y = rng.uniform(5.0, 8.0, size=n).astype(np.float32)
    lw = np.array([0.0, -4.0, -6.5])[k] + 0.8 * rng.normal(size=n)
    lw[rng.random(n) < 0.03] = np.nan
    return {"N3_O7": x, "N3_O8": y, "ring_dist": r, "lw": lw}


def score_samples(seed: int = 9, n: int = 40000) -> dict[str, np.ndarray]:
    """A made-up table of scores for the tests of the spreading: one pose at three levels of the score one step
    apart, a second pose farther off and a far pose; a part of the samples without a step or a weight."""
    rng = np.random.default_rng(seed)
    k = rng.choice(5, size=n, p=[0.5, 0.2, 0.08, 0.17, 0.05])
    step = np.where(k < 3, 0.08, 0.05) * (1 + 0.05 * rng.normal(size=n))
    level = np.array([0.85, 0.77, 0.69, 0.50, 0.30])[k]
    x = level + 0.004 * rng.normal(size=n)
    y = np.array([0.3, 0.3, 0.35, 2.0, 5.1])[k] + np.array([0.12, 0.12, 0.12, 0.2, 0.4])[k] * rng.normal(size=n)
    w = np.exp(0.6 * rng.normal(size=n)) * np.array([1.0, 0.7, 0.3, 0.02, 0.004])[k]
    step[rng.random(n) < 0.02] = np.nan
    w[rng.random(n) < 0.01] = 0.0
    return {"x": x, "y": y, "w": w, "step": step, "xe": np.linspace(0.2, 1.0, 121), "ye": np.linspace(0.0, 6.0, 61)}


def method_surfaces(seed: int = 21, n: int = 40) -> dict[str, dict[str, np.ndarray]]:
    """Made-up surfaces of three methods on one grid, for the test of the drawn landscape: a common main well,
    supports of different extent, effective samples that fall off from the well, and independent draws that
    reach only the neighbourhood of the well."""
    rng = np.random.default_rng(seed)
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    r2 = (i - 14) ** 2 + (j - 17) ** 2
    out = {}
    for method, reach, offset in (("composite_metad", 420.0, 0.6), ("iid", 60.0, 0.0), ("opes_metad", 300.0, -0.4)):
        sup = r2 + 30 * rng.random((n, n)) < reach
        F = 0.03 * r2 + offset * np.sin(0.3 * i) + 0.2 * rng.normal(size=(n, n))
        F = np.where(sup, F - F[14, 17], np.nan)
        ess = np.where(sup, 400.0 * np.exp(-r2 / 90.0) + 0.2, 0.0) * (0.5 + rng.random((n, n)))
        out[method] = {"F": F, "sup": sup, "ess": ess}
    return out

"""Which model structures stand for a state, a transition state or a point on a string.

A point on the plane of collective variables is a set of structures, whatever the method that produced them: the
draws whose own collective variables lie near it. No reweighting is involved. For a marked point:

* the draws of each cell within ``r_pick`` bins of the point are found (:func:`draws_near`);
* the cell of independent draws is used when it holds at least ``min_iid`` such draws, otherwise the cell with
  the most (:func:`choose_representative`);
* among at most ``n_cand`` nearest draws the representative is the *medoid*, the draw with the least summed RMSD
  to the others over a set of focus atoms after superposing a set of core atoms (:func:`medoid`).

Two states whose representatives differ by less than ``same`` at every focus atom (the largest displacement after
superposing the core) are one conformation: the plane separates them without a structural difference
(:func:`same_conformations`). The largest displacement is used and not an RMSD, because a ring flip or a ligand
rotation moves a few atoms by angstroms, which an RMSD over a pocket dilutes.

This module selects; it reads no structure files. Coordinates come in as arrays ``(n_draws, n_atoms, 3)``, and
which atoms are focus and core is the caller's choice.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from tps_cofolding.analysis.documents import Consensus, Reading, plain
from tps_cofolding.analysis.pooling import INDEPENDENT

__all__ = [
    "RepresentativeSettings",
    "choose_representative",
    "draws_near",
    "marks_of",
    "medoid",
    "same_conformations",
    "superposed_max_displacement",
    "superposed_rmsd",
]


@dataclass(frozen=True)
class RepresentativeSettings:
    """Thresholds of the choice of representative structures; the defaults are the paper's values.

    Attributes
    ----------
    r_pick :
        Draws within this many bins of a marked point are its structures.
    min_iid :
        The independent draws are used when at least this many of them lie within ``r_pick``.
    n_cand :
        The medoid is sought among at most this many nearest draws.
    same :
        Two states whose representatives differ by less than this at every focus atom (in the unit of the
        coordinates, angstrom for the paper) are one conformation.
    persist :
        An intermediate is marked when it is a two-dimensional minimum that stands in this fraction of the
        bootstrap surfaces.
    """

    r_pick: float = 2.0
    min_iid: int = 10
    n_cand: int = 120
    same: float = 1.0
    persist: float = 0.8


def marks_of(document: Reading | Consensus | Mapping[str, Any],
             settings: RepresentativeSettings = RepresentativeSettings()) -> list[dict[str, Any]]:
    """Every state, transition state and robust intermediate of a document, each with a stable key.

    Keys are ``S<id>`` for a state, ``T<from>-<to>-<j>`` for the ``j``-th transition state of a string and
    ``I<from>-<to>-<j>`` for its ``j``-th intermediate (kept only if it is a two-dimensional minimum that
    persists).
    """
    doc = plain(document) if isinstance(document, (Reading, Consensus)) else document
    out = [{"key": f"S{s['id']}", "kind": "state", "xy": s["xy"], "id": s["id"], "layer": s.get("layer"),
            "scale": s.get("scale")} for s in doc["states"]]
    for e in doc["edges"]:
        for j, ts in enumerate(e.get("transition_states", [])):
            out.append({"key": f"T{e['from']}-{e['to']}-{j}", "kind": "ts", "xy": ts["xy"], "edge": [e["from"], e["to"]],
                        "F": ts["F"], "s": ts["s"], "layer": e.get("layer"), "scale": e.get("scale")})
        for j, it in enumerate(e.get("intermediates", [])):
            if it.get("is_2d_minimum") and it.get("persistence", 0.0) >= settings.persist:
                out.append({"key": f"I{e['from']}-{e['to']}-{j}", "kind": "intermediate", "xy": it["xy"],
                            "edge": [e["from"], e["to"]], "F": it["F"], "s": it["s"], "layer": e.get("layer"),
                            "scale": e.get("scale")})
    return out


def draws_near(
    xy: np.ndarray,
    point: Sequence[float],
    bin_size: Sequence[float],
    r_pick: float,
    allowed: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Indices of the draws within ``r_pick`` bins of ``point``, and the distance in bins of every draw.

    ``bin_size`` is the size of a bin on each axis; ``allowed`` masks the draws that may be used.
    """
    d = np.hypot((xy[:, 0] - point[0]) / bin_size[0], (xy[:, 1] - point[1]) / bin_size[1])
    ok = d <= r_pick
    if allowed is not None:
        ok &= allowed
    return np.flatnonzero(ok), d


def choose_representative(
    cells: Sequence[tuple[str, np.ndarray, np.ndarray | None]],
    point: Sequence[float],
    bin_size: Sequence[float],
    settings: RepresentativeSettings = RepresentativeSettings(),
) -> tuple[int, np.ndarray]:
    """The cell that supplies the structures of a marked point, and its candidate draws.

    ``cells`` are ``(method, xy, allowed)`` triples. The cell of independent draws wins when it holds at least
    ``min_iid`` draws within ``r_pick`` bins; otherwise the cell with the most such draws (the first of equals).
    Returns the index of the cell and the indices of its at most ``n_cand`` nearest draws, nearest first (empty
    when no cell has a draw within the radius).
    """
    cand = [(k, *draws_near(xy, point, bin_size, settings.r_pick, allowed)) for k, (_m, xy, allowed) in enumerate(cells)]
    iid = next(((k, n, d) for k, n, d in cand if cells[k][0] == INDEPENDENT and len(n) >= settings.min_iid), None)
    k, near, d = iid or max(cand, key=lambda x: len(x[1]))
    return k, near[np.argsort(d[near])][:settings.n_cand]


def _rotation(Pc: np.ndarray, Qc: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pc, qc = Pc.mean(0), Qc.mean(0)
    u, _s, vt = np.linalg.svd((Pc - pc).T @ (Qc - qc))
    d = np.sign(np.linalg.det(u @ vt))
    return u @ np.diag([1, 1, d]) @ vt, pc, qc


def superposed_rmsd(P: np.ndarray, Q: np.ndarray, Pc: np.ndarray, Qc: np.ndarray) -> float:
    """RMSD of the atoms ``P`` to ``Q`` after superposing the core ``Pc`` on the core ``Qc`` (Kabsch, proper
    rotations only)."""
    R, pc, qc = _rotation(Pc, Qc)
    return float(np.sqrt(np.mean(np.sum(((P - pc) @ R + qc - Q) ** 2, axis=1))))


def superposed_max_displacement(P: np.ndarray, Q: np.ndarray, Pc: np.ndarray, Qc: np.ndarray) -> float:
    """Largest displacement between the atoms ``P`` and ``Q`` after superposing the core ``Pc`` on ``Qc``."""
    R, pc, qc = _rotation(Pc, Qc)
    return float(np.max(np.linalg.norm((P - pc) @ R + qc - Q, axis=1)))


def medoid(focus: np.ndarray, core: np.ndarray) -> tuple[int, np.ndarray]:
    """The medoid of a set of structures and their matrix of pairwise RMSDs.

    ``focus`` is ``(n, a, 3)`` and ``core`` ``(n, b, 3)``: for every pair the cores are superposed and the RMSD
    is taken over the focus atoms. The medoid is the structure with the least summed RMSD to the others.
    """
    n = len(focus)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = superposed_rmsd(focus[i], focus[j], core[i], core[j])
    return int(np.argmin(D.sum(1))), D


def same_conformations(
    structures: Mapping[str, tuple[np.ndarray, np.ndarray]],
    settings: RepresentativeSettings = RepresentativeSettings(),
) -> dict[str, tuple[str, float]]:
    """Which states are the conformation of an earlier one.

    ``structures`` maps a state's key to the ``(focus, core)`` coordinates of its representative, in the order of
    the states (lowest first, so the lower state stands for both). Returns, for every state that repeats an
    earlier one, the key of that state and the largest displacement between the two.
    """
    kept: list[str] = []
    out: dict[str, tuple[str, float]] = {}
    for key, (Fk, Ck) in structures.items():
        same = next(((k2, r) for k2 in kept
                     for r in [superposed_max_displacement(Fk, structures[k2][0], Ck, structures[k2][1])]
                     if r < settings.same), None)
        if same:
            out[key] = (same[0], float(same[1]))
        else:
            kept.append(key)
    return out

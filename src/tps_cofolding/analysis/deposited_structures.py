"""Generated structures against a set of deposited structures (for instance the training set of the model).

A deposited chain is compared with the model through a map of residues: a global sequence alignment assigns to
residues of the model the residues of the chain (:func:`sequence_map`), so chains of homologues and of other
constructs enter on the residues they share. With the map, a chain is superposed on a rigid core and a part of
it (an element: a domain, a loop) is compared in that frame

* with the mean structures of the states of the model and with reference structures
  (:func:`chain_against_states`, :func:`closest_chains`): which deposited chain holds each state;
* with single generated structures (:func:`nearest_chain`, :func:`nearest_summary`): for every structure the
  deposited chain whose element lies nearest, so that a state without a close chain shows as a large distance
  for all of its structures.

For ligands, :func:`pocket_frame` carries a deposited complex into the frame of a pocket of the model through the
aligned pocket residues, and :func:`site_distances` reads how close its atoms come to chosen sites.

:func:`state_census` counts a two-valued state over deposited chains (how often a side chain is in one rotamer),
with the Wilson interval of the share.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from tps_cofolding.analysis.reference_structures import residues_of, superposition
from tps_cofolding.analysis.settings import DepositedSettings

__all__ = [
    "chain_against_states",
    "closest_chains",
    "nearest_chain",
    "nearest_summary",
    "pocket_frame",
    "read_ca_chain",
    "sequence_map",
    "site_distances",
    "state_census",
    "wilson_interval",
]


def read_ca_chain(path: str | Path) -> tuple[str, np.ndarray]:
    """One-letter sequence and C-alpha positions of the amino-acid residues of an mmCIF file that resolve a
    C-alpha, over all its chains in file order."""
    import gemmi

    st = gemmi.make_structure_from_block(gemmi.cif.read(str(path))[0])
    seq, xyz = [], []
    for ch in st[0]:
        for r in ch:
            a = r.find_atom("CA", "*")
            info = gemmi.find_tabulated_residue(r.name)
            if a is None or info is None or not info.is_amino_acid():
                continue
            seq.append(info.one_letter_code.upper() if info.one_letter_code.isalpha() else "X")
            xyz.append(a.pos.tolist())
    return "".join(seq), np.array(xyz)


def sequence_map(model_seq: str, seq: str, settings: DepositedSettings = DepositedSettings()) -> tuple[dict[int, int], float]:
    """Residue number of the model (from 1) -> index into ``seq``, from a global alignment (BLOSUM62, affine
    gaps), and the identity over the aligned pairs."""
    from Bio import Align
    from Bio.Align import substitution_matrices

    al = Align.PairwiseAligner()
    al.mode = "global"
    al.substitution_matrix = substitution_matrices.load("BLOSUM62")
    al.open_gap_score, al.extend_gap_score = settings.gap_open, settings.gap_extend
    a = al.align(model_seq, seq)[0]
    m: dict[int, int] = {}
    same = 0
    for (s0, e0), (s1, _e1) in zip(*a.aligned):
        for k in range(e0 - s0):
            m[s0 + k + 1] = s1 + k
            same += model_seq[s0 + k] == seq[s1 + k]
    return m, same / max(len(m), 1)


def chain_against_states(X: np.ndarray, m: Mapping[int, int], states: Mapping[str, Mapping[int, np.ndarray]],
                         core: Sequence[int], elements: Mapping[str, Sequence[tuple[int, int]]],
                         settings: DepositedSettings = DepositedSettings()) -> dict[str, Any]:
    """One deposited chain against the mean structures of states, in the frame of the core of the first state.

    ``X`` are the C-alpha positions of the chain and ``m`` its residue map (:func:`sequence_map`); ``states``
    gives per state ``residue number -> position`` (positions that are not finite count as absent). Returns the
    share of the core that is mapped and resolved, and when that reaches ``settings.min_cover`` the RMSD of the
    core after superposition and, per element that is covered as well, its RMSD to every state.
    """
    ref = next(iter(states.values()))
    cr = [r for r in core if r in m and r in ref and np.isfinite(ref[r]).all()]
    rec: dict[str, Any] = {"core_cover": len(cr) / len(core)}
    if rec["core_cover"] < settings.min_cover:
        return rec
    P = np.array([X[m[r]] for r in cr])
    Q = np.array([ref[r] for r in cr])
    R, t = superposition(P, Q)
    rec["core_rmsd_A"] = float(np.sqrt((((P @ R.T + t) - Q) ** 2).sum(1).mean()))
    rec["elements"] = {}
    for el, spans in elements.items():
        all_res = residues_of(spans)
        er = [r for r in all_res if r in m]
        cover = len(er) / len(all_res)
        if cover < settings.min_cover:
            continue
        Y = np.array([X[m[r]] for r in er]) @ R.T + t
        d = {}
        for st, M in states.items():
            Z = np.array([M[r] if r in M else (np.nan,) * 3 for r in er], dtype=float)
            ok = np.isfinite(Z).all(1)
            if ok.sum() >= settings.min_cover * len(er):
                d[st] = float(np.sqrt(((Y[ok] - Z[ok]) ** 2).sum(1).mean()))
        rec["elements"][el] = {"cover": round(cover, 3), "rmsd_A": d}
    return rec


def closest_chains(records: Sequence[Mapping[str, Any]], elements: Sequence[str], states: Sequence[str],
                   n_closest: int = 5) -> dict[str, Any]:
    """Per element and state: how many chains were compared, the closest ones ``(name, RMSD, identity)`` and how
    many lie within 2 and within 4 angstrom. A record is what :func:`chain_against_states` returns with ``entry``,
    ``asym`` and ``identity`` added."""
    out: dict[str, Any] = {}
    for el in elements:
        for st in states:
            v = [(c["entry"] + "_" + c["asym"], c["elements"][el]["rmsd_A"][st], c["identity"]) for c in records
                 if el in c.get("elements", {}) and st in c["elements"][el]["rmsd_A"]]
            if not v:
                continue
            v.sort(key=lambda e: e[1])
            out[f"{el}:{st}"] = {"n_chains": len(v), "closest": v[:n_closest],
                                 "n_within_2A": sum(x[1] <= 2 for x in v), "n_within_4A": sum(x[1] <= 4 for x in v)}
    return out


def nearest_chain(X: np.ndarray, ca: Mapping[int, int], chains: Mapping[str, Mapping[int, np.ndarray]],
                  core: Sequence[int], element: Sequence[int], settings: DepositedSettings = DepositedSettings()
                  ) -> tuple[np.ndarray, np.ndarray]:
    """For every structure of ``X`` ``(n, atoms, 3)`` the deposited chain whose element lies nearest.

    ``ca`` maps residue numbers of the model to columns of ``X``; ``chains`` gives per chain
    ``residue number of the model -> C-alpha position``. Each chain that covers ``settings.min_cover`` of the
    element is superposed on the core of each structure, and the C-alpha RMSD of the element is taken in that
    frame. Returns the smallest RMSD per structure (infinite when no chain qualifies) and the name of its chain.
    """
    best = np.full(len(X), np.inf)
    who = np.full(len(X), "", dtype=object)
    for name, cmap in chains.items():
        cr = [r for r in core if r in cmap and r in ca]
        ee = [r for r in element if r in cmap and r in ca]
        if len(ee) < settings.min_cover * len(element):
            continue
        Pc = np.array([cmap[r] for r in cr])
        Pe = np.array([cmap[r] for r in ee])
        cc, ec = [ca[r] for r in cr], [ca[r] for r in ee]
        for j, x in enumerate(X):
            R, t = superposition(Pc, x[cc])
            d = float(np.sqrt((((Pe @ R.T + t) - x[ec]) ** 2).sum(1).mean()))
            if d < best[j]:
                best[j], who[j] = d, name
    return best, who


def nearest_summary(best: np.ndarray, who: np.ndarray, n_in_state: int, n_names: int = 8) -> dict[str, Any] | None:
    """The distances of :func:`nearest_chain` for the structures of one state: their 10%, 50% and 90% quantiles,
    the shares within 2 and 3 angstrom, and which chains are nearest how often. ``None`` when no chain
    qualified."""
    ok = np.isfinite(best)
    if not ok.any():
        return None
    names, counts = np.unique(who[ok].astype(str), return_counts=True)
    order = np.argsort(counts)[::-1]
    return {"n_structures": int(ok.sum()), "n_in_state": int(n_in_state),
            "nearest_rmsd_A_q10_50_90": [float(x) for x in np.percentile(best[ok], [10, 50, 90])],
            "frac_within_2A": float((best[ok] <= 2).mean()), "frac_within_3A": float((best[ok] <= 3).mean()),
            "nearest_counts": [(str(names[i]), int(counts[i])) for i in order[:n_names]]}


def pocket_frame(model_ca: np.ndarray, chain_ca: np.ndarray, pairs: Sequence[tuple[int, int]], pocket: Sequence[int],
                 settings: DepositedSettings = DepositedSettings()) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """The superposition that carries a deposited chain into the frame of a pocket of the model.

    ``pairs`` are aligned residues ``(index in the model, index in the chain)`` and ``pocket`` the indices of the
    model that line the pocket. The chain is superposed on the aligned pocket residues; pairs further apart than
    ``settings.pocket_outlier`` after a first superposition (loops that differ between homologues) are dropped
    once, unless fewer than ``settings.min_pocket_pairs`` would remain. Returns ``(rotation, centroid of the
    chain atoms, centroid of the model atoms, deviations of the pairs kept)``, to be applied as
    ``(x - centroid_chain) @ rotation.T + centroid_model``; ``None`` when fewer than ``min_pocket_pairs`` pocket
    residues are aligned.
    """
    from tps_cofolding.cvs.sucos.reference import _kabsch

    inside = set(int(i) for i in pocket)
    pp = [(a, b) for a, b in pairs if a in inside]
    if len(pp) < settings.min_pocket_pairs:
        return None
    qi = np.asarray([a for a, _ in pp])
    ri = np.asarray([b for _, b in pp])
    for _ in range(2):
        rot, cm, ct = _kabsch(chain_ca[ri], model_ca[qi])
        dev = np.linalg.norm((chain_ca[ri] - cm) @ rot.T + ct - model_ca[qi], axis=1)
        keep = dev < settings.pocket_outlier
        if keep.sum() < settings.min_pocket_pairs or keep.all():
            break
        qi, ri = qi[keep], ri[keep]
    rot, cm, ct = _kabsch(chain_ca[ri], model_ca[qi])
    dev = np.linalg.norm((chain_ca[ri] - cm) @ rot.T + ct - model_ca[qi], axis=1)
    return rot, cm, ct, dev


def site_distances(pose: np.ndarray, site: int, group: Sequence[int], xyz: np.ndarray, elements: Sequence[str],
                   names: Sequence[str], settings: DepositedSettings = DepositedSettings()) -> dict[str, Any]:
    """How close the heavy atoms of a deposited ligand come to one site of a pose of the model, in one frame.

    ``pose`` ``(a, 3)`` are the atoms of the model's ligand, ``site`` the index of the atom of interest (an
    amine nitrogen) and ``group`` the indices of a part of it (a ring). ``xyz``, ``elements`` and ``names``
    describe the deposited ligand. Returns the distance from the site to its nearest atom, nearest nitrogen and
    nearest polar atom (N or O; 99 when it has none) with the element and name of the latter, and the shares of
    the atoms of the group and of the whole pose that have a deposited atom within ``settings.cover_radius``.
    """
    isn = np.asarray([e == "N" for e in elements])
    ispol = np.asarray([e in {"N", "O"} for e in elements])
    d = np.linalg.norm(pose[:, None] - xyz[None], axis=-1)
    da = d[site]
    j = int(np.argmin(np.where(ispol, da, 99.0))) if ispol.any() else -1
    return {"d_any": round(float(da.min()), 3),
            "d_N": round(float(da[isn].min()), 3) if isn.any() else 99.0,
            "d_polar": round(float(da[ispol].min()), 3) if ispol.any() else 99.0,
            "polar_atom": f"{elements[j]}:{names[j]}" if j >= 0 else "",
            "ring_cover": round(float((d[list(group)].min(1) < settings.cover_radius).mean()), 3),
            "full_cover": round(float((d.min(1) < settings.cover_radius).mean()), 3)}


def wilson_interval(k: int, n: int, z: float = 1.96) -> list[float]:
    """Wilson score interval of the share ``k / n`` (95% for the default ``z``)."""
    if n == 0:
        return [math.nan, math.nan]
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [c - h, c + h]


def state_census(in_state: Sequence[bool] | np.ndarray) -> dict[str, Any]:
    """How many of a set of deposited chains are in a state: the count, the number of chains, the share and its
    Wilson interval."""
    v = np.asarray(in_state, dtype=bool)
    k, n = int(v.sum()), int(len(v))
    return {"n": n, "n_in_state": k, "share": (k / n) if n else None, "wilson95": wilson_interval(k, n)}

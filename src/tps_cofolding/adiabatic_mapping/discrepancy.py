"""How far dragged structures are from the model's own structures at the same points of the string.

At every string point three RMSDs are compared, each a median over pairs of structures:

    cross   a dragged structure (refined, one per start) against a model structure near that point of the plane,
    model   two model structures near that point (the model's own spread, the floor for the comparison),
    drag    the dragged structures of two different starts.

They are measured on all heavy atoms after superposing the C-alpha atoms, and on the "moving part" after
superposing the C-alpha atoms of the rest. The moving part is chosen by the model: the atoms whose mean position
differs between the model structures at the first and at the last string point by more than 1 Å and more than
twice their spread. The progress q is the displacement of the moving part projected on the model's own change (0 at
the model's first state, 1 at its last). "Near" means within ``radius`` bins of the landscape grid.

Numbers only; lengths in Å.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

RADIUS = 4.0  # bins of the landscape grid
MIN_MODEL = 3  # a string point with fewer model structures inside the radius is left empty
MAX_MODEL = 24  # model structures used per string point


def default_bin_widths(path: np.ndarray) -> np.ndarray:
    """Bin widths for a path whose landscape grid is not known: a fortieth of the extent of the path along each
    collective variable, and no less than a quarter of the larger extent."""
    ext = np.ptp(path, axis=0)
    return np.maximum(ext, ext.max() * 0.25) / 40.0


def kabsch(A: np.ndarray, B: np.ndarray, fit: np.ndarray):
    """Rotations and centroids that put every A[a] on every B[b] by their ``fit`` atoms: R (a, b, 3, 3), cA, cB."""
    cA, cB = A[:, fit].mean(1), B[:, fit].mean(1)
    H = np.einsum("ani,bnj->abij", A[:, fit] - cA[:, None], B[:, fit] - cB[:, None])
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(U @ Vt))
    U[..., :, -1] *= d[..., None]
    return U @ Vt, cA, cB


def pair_dev2(A: np.ndarray, B: np.ndarray, fit: np.ndarray, meas: np.ndarray) -> np.ndarray:
    """Squared deviation per pair and measured atom, (a, b, m), after superposing A[a] on B[b] by the fit atoms."""
    Rm, cA, cB = kabsch(A, B, fit)
    moved = np.einsum("ami,abij->abmj", A[:, meas] - cA[:, None], Rm) + cB[None, :, None]
    return ((moved - B[None, :, meas]) ** 2).sum(-1)


def median_rmsd(A: np.ndarray, B: np.ndarray, fit: np.ndarray, meas: np.ndarray, same: bool = False) -> float:
    """Median over pairs (a, b) of the RMSD on ``meas`` after fitting on ``fit``; with ``same`` (A is B) over the
    pairs a < b. nan when there is no pair."""
    if len(A) == 0 or len(B) == 0 or (same and len(A) < 2):
        return float("nan")
    r = np.sqrt(pair_dev2(A, B, fit, meas).mean(-1))
    if same:
        r = r[np.triu_indices(len(A), 1)]
    return float(np.median(r))


def to_frame(X: np.ndarray, ref: np.ndarray, fit: np.ndarray) -> np.ndarray:
    """Every structure of X superposed on ``ref`` by the fit atoms."""
    Rm, cA, cB = kabsch(X, ref[None], fit)
    return np.einsum("ani,aij->anj", X - cA[:, None], Rm[:, 0]) + cB[0]


def compare(atoms, path: np.ndarray, template: np.ndarray, refs: Sequence, drag: np.ndarray, pool: np.ndarray,
            pool_cv: np.ndarray, bin_widths: np.ndarray, marks: Mapping[str, int], *, radius: float = RADIUS,
            min_model: int = MIN_MODEL, max_model: int = MAX_MODEL, rng: np.random.Generator | None = None) -> dict:
    """Dragged structures against model structures along a string.

    Parameters
    ----------
    atoms
        Heavy atoms of the system (residue number, residue name or "LIG", atom name, element).
    path
        (P, 2) string in the plane of two collective variables.
    template
        (n, 3) reference frame (the representative structure of the first state).
    refs
        (label, cv values, coords) of representative model structures; the one nearest the last string point
        stands in when fewer than three pool structures lie near it.
    drag
        (starts, P, n, 3) refined dragged structures.
    pool, pool_cv
        (N, n, 3) model structures and their plane coordinates (N, 2).
    bin_widths
        (2,) widths of a landscape bin along the two variables.
    marks
        Label -> string index of the states (copied into the result).
    rng
        Chooses the 12 model structures of the model-against-model comparison where more are near a point;
        ``default_rng(0)`` when not given.

    Returns per-point lists (None where a quantity is undefined) ``cross_*``, ``model_*``, ``drag_*`` for heavy
    atoms, moving part and C-alpha, ``q_drag``, ``q_model``, ``n_model``; the description of the moving part; and
    for the last point the 15 residues that differ most between dragged and model structures.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    path, n = np.asarray(path), len(atoms)
    w = np.asarray(bin_widths, dtype=float)
    dist = np.linalg.norm((pool_cv[:, None] - path[None]) / w, axis=-1) if len(pool) else np.zeros((0, len(path)))  # (N, P) in bins
    near = [np.nonzero(dist[:, i] <= radius)[0] for i in range(len(path))]
    near = [idx[np.argsort(dist[idx, i])][:max_model] if len(idx) >= min_model else idx[:0] for i, idx in enumerate(near)]

    is_ca = np.array([a[2] == "CA" and a[1] != "LIG" for a in atoms])
    ca = np.nonzero(is_ca)[0]
    heavy = np.arange(n)
    tpl = np.asarray(template, dtype=float)
    # the moving part, chosen by the model: first against last point of the string
    A = pool[near[0]] if len(near[0]) >= 3 else tpl[None]
    last_ref = min(refs, key=lambda r: np.linalg.norm((np.asarray(r[1]) - path[-1]) / w))[2] if refs else tpl
    B = pool[near[-1]] if len(near[-1]) >= 3 else np.asarray(last_ref, dtype=float)[None]
    Af, Bf = to_frame(A, tpl, ca), to_frame(B, tpl, ca)
    muA, muB = Af.mean(0), Bf.mean(0)
    sig = np.sqrt((((Af - muA) ** 2).sum(-1).mean(0) + ((Bf - muB) ** 2).sum(-1).mean(0)) / 2.0)
    shift = np.linalg.norm(muB - muA, axis=1)
    statistical = len(A) >= 3 and len(B) >= 3
    moving = np.nonzero(shift > np.maximum(1.0, 2.0 * sig))[0] if statistical else np.nonzero(shift > 1.5)[0]
    key = [f"{a[1]}{a[0]}" if a[1] != "LIG" else "ligand" for a in atoms]
    moving_res = sorted({key[i] for i in moving}, key=lambda k: (k == "ligand", int("".join(c for c in k if c.isdigit()) or 0)))
    core = np.array([i for i in ca if key[i] not in set(moving_res)])
    if len(core) < 4 or len(moving) == 0:
        core = ca
    if len(moving) == 0:
        moving = heavy
    dmu = muB[moving] - muA[moving]
    norm2 = float((dmu ** 2).sum())

    def progress(X):  # (k, n, 3) -> (k,)
        Xf = to_frame(X, tpl, core)
        return ((Xf[:, moving] - muA[moving]) * dmu).sum((1, 2)) / norm2 if norm2 > 0 else np.full(len(X), np.nan)

    rows: dict[str, list] = {k: [] for k in ("cross_heavy", "model_heavy", "drag_heavy", "cross_moving", "model_moving", "drag_moving",
                                              "cross_ca", "model_ca", "q_drag", "q_model", "n_model")}
    for i in range(len(path)):
        D, M = drag[:, i], pool[near[i]]
        if len(M) > 12:
            Mm = M[rng.choice(len(M), 12, replace=False)]
        else:
            Mm = M
        rows["n_model"].append(int(len(M)))
        rows["cross_heavy"].append(median_rmsd(D, M, ca, heavy))
        rows["model_heavy"].append(median_rmsd(Mm, Mm, ca, heavy, same=True))
        rows["drag_heavy"].append(median_rmsd(D, D, ca, heavy, same=True))
        rows["cross_ca"].append(median_rmsd(D, M, ca, ca))
        rows["model_ca"].append(median_rmsd(Mm, Mm, ca, ca, same=True))
        rows["cross_moving"].append(median_rmsd(D, M, core, moving))
        rows["model_moving"].append(median_rmsd(Mm, Mm, core, moving, same=True))
        rows["drag_moving"].append(median_rmsd(D, D, core, moving, same=True))
        rows["q_drag"].append(float(np.median(progress(D))))
        rows["q_model"].append(float(np.median(progress(M))) if len(M) else float("nan"))
    # where the two differ at the last point: per residue, cross against the model's own spread
    D, M = drag[:, -1], pool[near[-1]] if len(near[-1]) else B
    per_atom_cross = pair_dev2(D, M, ca, heavy).mean((0, 1))
    per_atom_model = pair_dev2(M, M, ca, heavy).mean((0, 1)) if len(M) > 1 else np.zeros(n)
    # the same comparison at the first point: what the force field changes in any model structure, before any dragging
    per_atom_first = pair_dev2(drag[:, 0], A, ca, heavy).mean((0, 1))
    groups: dict[str, list[int]] = {}
    for i, k in enumerate(key):
        groups.setdefault(k, []).append(i)
    # ranked by the excess over both the model's own spread and the difference already present at the first point,
    # relative to that spread (plus 0.5 A, so that a floppy tail does not lead the list); the ligand is always listed
    per_res = sorted(((k, float(np.sqrt(per_atom_cross[ix].mean())), float(np.sqrt(per_atom_model[ix].mean())),
                       float(np.sqrt(per_atom_first[ix].mean()))) for k, ix in groups.items()),
                     key=lambda t: (t[1] - max(t[2], t[3])) / (t[2] + 0.5), reverse=True)
    per_res = [t for t in per_res if t[0] == "ligand"] + [t for t in per_res if t[0] != "ligand"]
    return {
        "n_starts": int(len(drag)), "n_points": int(len(path)), "n_model_structures": int(len(pool)),
        "radius_bins": radius, "bin_widths": w.tolist(), "marks": {k: int(v) for k, v in marks.items()},
        "points_with_model_structures": int(sum(len(ix) > 0 for ix in near)),
        "moving_part": {"atoms": int(len(moving)), "residues": moving_res, "chosen_statistically": bool(statistical),
                        "atom_names": [f"{key[i]}:{atoms[i][2]}" for i in moving] if len(moving) <= 60 else None,
                        "model_structures_first_point": int(len(A)), "model_structures_last_point": int(len(B)),
                        "rms_shift_of_moving_part_A": round(float(np.sqrt((dmu ** 2).sum(-1).mean())), 2)},
        **{k: [None if (isinstance(v, float) and np.isnan(v)) else round(float(v), 3) for v in vals] for k, vals in rows.items()},
        "last_point_per_residue": [{"residue": k, "cross": round(c, 2), "model_spread": round(m, 2), "cross_at_first_point": round(f, 2)}
                                   for k, c, m, f in per_res[:15]],
    }

"""How far the dragged structures are from the model's own structures at the same points of the string.

    PYTHONPATH=src:. .pixi/envs/default/bin/python -m scripts.paper.string_drag.discrepancy <system> <amber|amaro>

At every string point three RMSDs are compared, each a median over pairs of structures:
    cross   a dragged structure (refined, one per start) against a model structure near that point of the plane,
    model   two model structures near that point (the model's own spread, the floor for the comparison),
    drag    the dragged structures of two different starts.
They are measured on all heavy atoms after superposing the C-alpha atoms, and on the "moving part" after superposing
the C-alpha atoms of the rest. The moving part is chosen by the model: the atoms whose mean position differs between
the model structures at the first and at the last string point by more than 1 A and more than twice their spread.
The progress q is the displacement of the moving part projected on the model's own change (0 at the model's first
state, 1 at its last). Model structures are the dumped walkers (replica 0) of every cell of the target; "near" means
within RADIUS bins of the landscape grid. Writes <system>/<backend>/discrepancy.{json,png,pdf} and caches the model
structures in <system>/model_pool.npz.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from scripts.paper.string_drag import report as R

OUT = R.OUT
RADIUS = 4.0  # bins of the landscape grid (the paper picks its representative structures within 2 bins)
MIN_MODEL = 3  # a string point with fewer model structures inside the radius is left empty
MAX_MODEL = 24  # model structures used per string point
rng = np.random.default_rng(0)


def model_pool(S: dict, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Coordinates (N, n, 3) and plane coordinates (N, 2) of the dumped replica-0 walkers of every cell of the target."""
    from scripts.paper.string_drag.systems import read_cif

    files = sorted(S["pool"])
    if files:
        target = Path(files[0].split("/checkpoints/")[0]).parent  # .../<target>/<method>/checkpoints/...
        files = sorted(glob.glob(str(target / "*/checkpoints/step_*/structures/r000_w*.cif")))
    cache = OUT / name / "model_pool.npz"
    if cache.exists():
        z = np.load(cache)
        if int(z["n_files"]) == len(files):
            return z["coords"].astype(float), z["cv"]
    n = len(S["atoms"])
    coords = []
    for f in files:
        a, x = read_cif(f)
        if len(a) == n:
            coords.append(x.astype(np.float32))
    coords = np.array(coords) if coords else np.zeros((0, n, 3), np.float32)
    cv = np.array([S["cv"](x.astype(float))[0] for x in coords]) if len(coords) else np.zeros((0, 2))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, coords=coords, cv=cv, n_files=len(files))
    return coords.astype(float), cv


def bin_widths(name: str, path: np.ndarray) -> np.ndarray:
    from scripts.paper.string_drag.systems import MODEL_F

    if name in MODEL_F:
        d = json.load(Path(MODEL_F[name][0]).open())
        if "x" in d and "y" in d and d.get("nb"):  # "x" and "y" are the two ends of the grid, "nb" its number of bins
            nb = np.broadcast_to(np.asarray(d["nb"], dtype=float), (2,))
            return np.array([abs(d["x"][-1] - d["x"][0]) / nb[0], abs(d["y"][-1] - d["y"][0]) / nb[1]])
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


def med_rmsd(A, B, fit, meas, same: bool = False) -> float:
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


def analyse(name: str, backend: str) -> dict:
    from scripts.paper.string_drag.systems import SYSTEMS

    S = SYSTEMS[name]()
    atoms, path, n = S["atoms"], np.asarray(S["path"]), len(S["atoms"])
    folder = OUT / name / backend
    drag = []
    for f in sorted(glob.glob(str(folder / "rep*.npz"))):
        z = np.load(f)
        if "ref_xh" in z.files and R.geometry_ok(atoms, [z["xh"], z["ref_xh"]])[0]:
            drag.append(z["ref_xh"].astype(float))
    if not drag:
        raise SystemExit(f"no usable refined drag in {folder}")
    drag = np.array(drag)  # (starts, points, n, 3)
    pool, pcv = model_pool(S, name)
    w = bin_widths(name, path)
    dist = np.linalg.norm((pcv[:, None] - path[None]) / w, axis=-1) if len(pool) else np.zeros((0, len(path)))  # (N, P) in bins
    near = [np.nonzero(dist[:, i] <= RADIUS)[0] for i in range(len(path))]
    near = [idx[np.argsort(dist[idx, i])][:MAX_MODEL] if len(idx) >= MIN_MODEL else idx[:0] for i, idx in enumerate(near)]

    is_ca = np.array([a[2] == "CA" and a[1] != "LIG" for a in atoms])
    ca = np.nonzero(is_ca)[0]
    heavy = np.arange(n)
    tpl = np.asarray(S["medoid"], dtype=float)
    # the moving part, chosen by the model: first against last point of the string
    A = pool[near[0]] if len(near[0]) >= 3 else tpl[None]
    last_ref = min(S["refs"], key=lambda r: np.linalg.norm((np.asarray(r[1]) - path[-1]) / w))[2] if S["refs"] else tpl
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

    rows = {k: [] for k in ("cross_heavy", "model_heavy", "drag_heavy", "cross_moving", "model_moving", "drag_moving",
                            "cross_ca", "model_ca", "q_drag", "q_model", "n_model")}
    for i in range(len(path)):
        D, M = drag[:, i], pool[near[i]]
        if len(M) > 12:
            Mm = M[rng.choice(len(M), 12, replace=False)]
        else:
            Mm = M
        rows["n_model"].append(int(len(M)))
        rows["cross_heavy"].append(med_rmsd(D, M, ca, heavy))
        rows["model_heavy"].append(med_rmsd(Mm, Mm, ca, heavy, same=True))
        rows["drag_heavy"].append(med_rmsd(D, D, ca, heavy, same=True))
        rows["cross_ca"].append(med_rmsd(D, M, ca, ca))
        rows["model_ca"].append(med_rmsd(Mm, Mm, ca, ca, same=True))
        rows["cross_moving"].append(med_rmsd(D, M, core, moving))
        rows["model_moving"].append(med_rmsd(Mm, Mm, core, moving, same=True))
        rows["drag_moving"].append(med_rmsd(D, D, core, moving, same=True))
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
    res = {
        "system": name, "backend": backend, "n_starts": int(len(drag)), "n_points": int(len(path)), "n_model_structures": int(len(pool)),
        "radius_bins": RADIUS, "bin_widths": w.tolist(), "marks": {k: int(v) for k, v in S["marks"].items()},
        "points_with_model_structures": int(sum(len(ix) > 0 for ix in near)),
        "moving_part": {"atoms": int(len(moving)), "residues": moving_res, "chosen_statistically": bool(statistical),
                        "atom_names": [f"{key[i]}:{atoms[i][2]}" for i in moving] if len(moving) <= 60 else None,
                        "model_structures_first_point": int(len(A)), "model_structures_last_point": int(len(B)),
                        "rms_shift_of_moving_part_A": round(float(np.sqrt((dmu ** 2).sum(-1).mean())), 2)},
        **{k: [None if (isinstance(v, float) and np.isnan(v)) else round(float(v), 3) for v in vals] for k, vals in rows.items()},
        "last_point_per_residue": [{"residue": k, "cross": round(c, 2), "model_spread": round(m, 2), "cross_at_first_point": round(f, 2)}
                                   for k, c, m, f in per_res[:15]],
    }
    (folder / "discrepancy.json").write_text(json.dumps(res, indent=1))
    figure(res, folder / "discrepancy")
    return res


def figure(res: dict, dest: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arr = lambda k: np.array([np.nan if v is None else v for v in res[k]], dtype=float)  # noqa: E731
    x = np.arange(res["n_points"])
    fig, ax = plt.subplots(1, 4, figsize=(17.5, 3.7), gridspec_kw={"width_ratios": [1, 1, 1, 1.15]})
    for a, tag, title in ((ax[0], "heavy", "all heavy atoms (C$\\alpha$ superposed)"),
                          (ax[1], "moving", f"moving part ({res['moving_part']['atoms']} atoms; rest superposed)")):
        a.plot(x, arr("cross_" + tag), color="#c0392b", lw=2.0, marker="o", ms=2.5, label="dragged against model")
        a.plot(x, arr("model_" + tag), color="#6b46c1", lw=1.5, marker="o", ms=2.5, label="model against model (its own spread)")
        a.plot(x, arr("drag_" + tag), color="#1f4e79", lw=1.5, ls="--", label="dragged against dragged (other starts)")
        a.set_ylabel("RMSD (Å), median over pairs")
        a.set_title(title, fontsize=10, pad=14)
        a.set_ylim(0, 1.45 * np.nanmax([np.nanmax(arr(q + tag)) for q in ("cross_", "model_", "drag_")]))  # head room for the legend
        a.legend(fontsize=7.5, frameon=False, loc="upper left")
    a = ax[2]
    a.plot(x, arr("q_model"), color="#6b46c1", lw=1.5, marker="o", ms=2.5, label="model structures at that point")
    a.plot(x, arr("q_drag"), color="#1f4e79", lw=2.0, label="dragged structures")
    a.axhline(0, color="0.8", lw=0.6)
    a.axhline(1, color="0.8", lw=0.6)
    a.set_ylabel("progress of the moving part")
    a.set_title("along the model's own change (0: its first state, 1: its last)", fontsize=10, pad=14)
    a.legend(fontsize=7.5, frameon=False, loc="center left")
    for a in ax[:3]:
        a.set_xlabel("string point")
        for k, i in res["marks"].items():
            a.axvline(i, color="0.8", lw=0.6, zorder=0)
            a.text(i, a.get_ylim()[1], k, ha="center", va="bottom", fontsize=8.5, color="0.25")
    a = ax[3]
    top = res["last_point_per_residue"][:12][::-1]
    y = np.arange(len(top))
    a.barh(y - 0.2, [t["cross"] for t in top], height=0.38, color="#c0392b", label="dragged against model")
    a.barh(y + 0.2, [t["model_spread"] for t in top], height=0.38, color="#6b46c1", label="model against model")
    a.plot([t["cross_at_first_point"] for t in top], y - 0.2, "k|", ms=9, mew=1.6, label="dragged against model, first point")
    a.set_yticks(y)
    a.set_yticklabels([t["residue"] for t in top], fontsize=8)
    a.set_xlabel("heavy-atom RMSD of the residue (Å)")
    a.set_title("last string point: residues that differ most", fontsize=10)
    a.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=3, columnspacing=1.0, handletextpad=0.4)
    fig.suptitle(f"{res['system']}, {res['backend']}: dragged structures against the model's structures along the string "
                 f"({res['n_starts']} starts; model structures within {res['radius_bins']:g} grid bins at "
                 f"{res['points_with_model_structures']} of {res['n_points']} points)", fontsize=11, y=1.03)
    fig.tight_layout()
    fig.savefig(dest.with_suffix(".png"), dpi=160, bbox_inches="tight")
    fig.savefig(dest.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("system")
    ap.add_argument("backend")
    a = ap.parse_args()
    res = analyse(a.system, a.backend)
    g = lambda k, i: res[k][i]  # noqa: E731
    print(json.dumps({"moving_part": res["moving_part"], "model structures per point (min, median, max)":
                      [int(np.min(res["n_model"])), int(np.median(res["n_model"])), int(np.max(res["n_model"]))],
                      "at marks": {k: {q: g(q, i) for q in ("n_model", "cross_heavy", "model_heavy", "drag_heavy", "cross_moving", "model_moving",
                                                            "drag_moving", "q_drag", "q_model")} for k, i in res["marks"].items()},
                      "last_point_per_residue": res["last_point_per_residue"][:8]}, indent=1))


if __name__ == "__main__":
    main()

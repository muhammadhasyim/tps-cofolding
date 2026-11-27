"""Numbers from finished drags: profiles relative to the first point, medians over starts, reliability.

A drag of one start is stored as the dictionary of arrays that
:func:`tps_cofolding.adiabatic_mapping.drag.drag_structure` returns (the paper's drivers write one ``rep<k>.npz``
per start). The functions here stack the starts of one system and energy function, drop the drags that broke a
covalent bond or inverted a residue, and reduce the rest to numbers. Nothing is drawn.

Energies are in kcal/mol. Absolute energies of different starts of one system are comparable (same atoms, same
parameters), which is what allows a common zero.
"""
from __future__ import annotations

import glob
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from tps_cofolding.adiabatic_mapping.structure_checks import bonded, chirality_volumes

KB_KJ = 0.0083144626  # kJ/mol/K
KB_KCAL = 0.0019872041  # kcal/mol/K


class NoUsableDrag(ValueError):
    """No drag of the folder is complete and passes the geometry checks."""


def geometry_ok(atoms, xs: Sequence[np.ndarray]) -> tuple[bool, str]:
    """Covalent bonds keep their lengths (within 0.5 Å of the first structure) and every residue stays L.

    ``xs``: arrays (k, n, 3) of heavy atoms; bonds are those of the first structure of the first array.
    """
    x0 = xs[0][0].astype(float)
    bi, bj = np.nonzero(np.triu(bonded(atoms, x0)))
    d0 = np.linalg.norm(x0[bi] - x0[bj], axis=1)
    dev = max(float(np.abs(np.linalg.norm(x[:, bi] - x[:, bj], axis=-1) - d0).max()) for x in xs)
    wrong = max(int((chirality_volumes(atoms, x.astype(float)) < 0).sum(axis=-1).max()) for x in xs)
    return dev <= 0.5 and wrong == 0, f"largest bond change {dev:.2f} A, inverted residues {wrong}"


def stack_drags(drags: Mapping[str, Mapping[str, np.ndarray]], atoms) -> dict:
    """Arrays (start, point) for each leg, in the order of the path; drags that broke a geometry check are dropped.

    ``drags``: name -> arrays of one start. Returns ``<field>_out`` and ``<field>_back`` for u, s, lam, viol,
    converged, rmsd_model, rmsd_start, min_contact and n_eval (the back leg reversed, so that column i is path
    point i in both), the refined arrays ``ref_*`` when present, ``path`` and ``dropped`` (name, reason).
    """
    reps, dropped = [], []
    for name, z in drags.items():
        files = set(z.keys())
        n = len(z["path"])
        out, back = z["leg"] == 0, z["leg"] == 1
        if out.sum() != n or back.sum() != n:
            dropped.append((name, "incomplete"))
            continue
        ok, why = geometry_ok(atoms, [z["xh"]] + ([z["ref_xh"]] if "ref_xh" in files else []))
        if not ok:
            dropped.append((name, why))
            continue
        r = {"path": z["path"]}
        for k in ("u", "s", "lam", "viol", "converged", "rmsd_model", "rmsd_start", "min_contact", "n_eval"):
            r[k + "_out"], r[k + "_back"] = z[k][out], z[k][back][::-1]
        if "ref_u" in files:  # the back-and-forth refinement
            for k in ("ref_u", "ref_s", "ref_lam", "ref_rmsd_model", "ref_rmsd_start", "ref_min_contact"):
                r[k] = z[k]
            r["ref_sweeps"] = np.array([len(z["ref_changed"]), int(z["ref_changed"][-1])])
        reps.append(r)
    if not reps:
        raise NoUsableDrag(f"no usable drag: {dropped}")
    d = {k: np.stack([r[k] for r in reps]) for k in reps[0] if k != "path"}
    d["path"], d["dropped"] = reps[0]["path"], dropped
    return d


def load_drags(folder: str | Path, atoms) -> dict:
    """:func:`stack_drags` on the files ``rep*.npz`` of ``folder``, in sorted order."""
    files = sorted(glob.glob(str(Path(folder) / "rep*.npz")))
    try:
        return stack_drags({Path(f).name: np.load(f) for f in files}, atoms)
    except NoUsableDrag as exc:
        raise NoUsableDrag(f"no usable drag in {folder}: {exc}") from None


def work(lam: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Work of the holding forces along the points (trapezoid), per start.

    W_p = sum over steps up to p of (lam_q + lam_{q+1}) / 2 . (s_{q+1} - s_q). Since lam = dE*/ds, the work equals
    the energy difference where the system stays on one branch of minima.
    """
    w = np.einsum("rpi,rpi->rp", 0.5 * (lam[:, 1:] + lam[:, :-1]), np.diff(s, axis=1))
    return np.concatenate([np.zeros((len(lam), 1)), np.cumsum(w, axis=1)], axis=1)


def zero(d: Mapping) -> float:
    """The lowest energy found at the first string point over all starts, legs and the refinement."""
    return float(min(d["u_out"][:, 0].min(), d["u_back"][:, 0].min(), d["ref_u"][:, 0].min() if "ref_u" in d else np.inf))


def _quartiles(a) -> list[float] | None:
    return [round(float(v), 2) for v in np.percentile(a, [25, 50, 75], axis=0)] if np.ndim(a) == 1 else None


def summarize(d: Mapping, marks: Mapping[str, int]) -> dict:
    """Profile out and back and reliability numbers of the stacked drags ``d`` (:func:`stack_drags`).

    Energies are measured from :func:`zero`. ``marks``: label -> index of a path point (the states). Among the
    numbers: the median profile of each leg and the interquartile band of the out leg, the highest point, the
    energy at the marks, the gap between the legs, the mismatch on returning to the first point, the work of the
    holding forces against the energy, the number of points that did not converge, and for refined drags the
    lowest refined energy over the starts at every point.
    """
    u0 = zero(d)
    eo, eb = d["u_out"] - u0, d["u_back"] - u0
    q = _quartiles
    med_o, med_b = np.median(eo, axis=0), np.median(eb, axis=0)
    gap = np.abs(eo - eb)
    wk = work(d["lam_out"], d["s_out"])
    res = {
        "n_drags": int(len(eo)), "dropped": d["dropped"], "n_points": int(eo.shape[1]),
        "energy_out_median": np.round(med_o, 2).tolist(), "energy_back_median": np.round(med_b, 2).tolist(),
        "energy_out_iqr": np.round(np.percentile(eo, [25, 75], axis=0), 2).tolist(),
        "highest_point_out": {"index": int(np.argmax(med_o)), "kcal": round(float(med_o.max()), 2), "per_drag": q(eo.max(axis=1))},
        "marks": {k: {"index": int(i), "out": q(eo[:, i]), "back": q(eb[:, i])} for k, i in marks.items()},
        "reliability": {
            "out_back_gap_median_over_path": round(float(np.median(gap)), 2),
            "out_back_gap_max_of_median": round(float(np.median(gap, axis=0).max()), 2),
            "return_mismatch": q(eb[:, 0]),
            "work_minus_energy_at_end": q(wk[:, -1] - eo[:, -1]),
            "work_minus_energy_max_abs": q(np.abs(wk - eo).max(axis=1)),
            "not_converged_points": int((~d["converged_out"]).sum() + (~d["converged_back"]).sum()),
            "max_cv_violation": round(float(max(d["viol_out"].max(), d["viol_back"].max())), 4),
        },
        "rmsd_to_model_structures_out_median": np.round(np.median(d["rmsd_model_out"], axis=0), 2).tolist(),
        "min_contact_A": round(float(min(d["min_contact_out"].min(), d["min_contact_back"].min())), 2),
        "evaluations": int(d["n_eval_out"].sum() + d["n_eval_back"].sum()),
        "zero": "the lowest energy found at the first string point over all drags (absolute energies are comparable: same molecule)",
        "start_energies_above_zero": np.round(np.sort(d["u_out"][:, 0] - u0), 2).tolist(),
    }
    if "ref_u" in d:
        er = d["ref_u"] - u0
        env = er.min(axis=0)
        res["refined"] = {
            "lowest_over_drags": np.round(env, 2).tolist(), "median_over_drags": np.round(np.median(er, axis=0), 2).tolist(),
            "which_drag_is_lowest": er.argmin(axis=0).tolist(),
            "marks": {k: {"index": int(i), "lowest": round(float(env[i]), 2), "drags": q(er[:, i])} for k, i in marks.items()},
            "highest_point_of_lowest": {"index": int(np.argmax(env)), "kcal": round(float(env.max()), 2)},
            "largest_step_of_lowest": round(float(np.abs(np.diff(env)).max()), 2),
            "sweeps_used_and_last_change": d["ref_sweeps"].tolist(),
            "rmsd_to_model_structures_of_lowest": np.round(d["ref_rmsd_model"][er.argmin(axis=0), np.arange(er.shape[1])], 2).tolist(),
        }
    return res


def refined_profiles(d: Mapping, marks: Mapping[str, int], n_path_points: int) -> dict:
    """The refined drags of one system and energy function, each start measured from its own first point.

    For a whole protein the starts differ by tens of kcal/mol for reasons unrelated to the path, so the lowest of
    the drags at a point is then just the lowest start; the profile of a system is therefore the median over the
    starts of u_p - u_0. ``n_path_points`` is the length of the full string: a drag over every second point has
    fewer points than the string, and a mark given as an index of the full string keeps its place.
    """
    er = d["ref_u"] - zero(d)
    env = er.min(axis=0)
    best = er.argmin(axis=0)
    rel = d["ref_u"] - d["ref_u"][:, :1]
    med = np.median(rel, axis=0)

    def at(i: int) -> int:
        return int(round(i * (rel.shape[1] - 1) / max(n_path_points - 1, 1)))

    return {
        "n_usable": int(len(er)), "dropped": [list(x) for x in d["dropped"]],
        "lowest": np.round(env, 3).tolist(), "each": np.round(er, 3).tolist(),
        "within_each_start": np.round(rel, 3).tolist(), "median_within": np.round(med, 3).tolist(),
        "at_marks": {k: [round(float(v), 2) for v in (np.median(rel[:, at(i)]), rel[:, at(i)].min(), rel[:, at(i)].max())]
                     for k, i in marks.items()},
        "at_marks_lowest_of_drags": {k: round(float(env[at(i)]), 2) for k, i in marks.items()},
        "spread_of_starts_at_first_point": round(float(er[:, 0].max() - er[:, 0].min()), 2),
        "highest": {"index": int(med.argmax()), "kcal": round(float(med.max()), 2)},
        "largest_step": round(float(np.abs(np.diff(rel, axis=1)).max()), 2),
        "return_mismatch_before_refinement": [round(float(v), 2) for v in np.percentile(d["u_back"][:, 0] - zero(d), [0, 50, 100])],
        "rmsd_to_model": [round(float(v), 2) for v in np.percentile(d["ref_rmsd_model"][best, np.arange(len(best))], [0, 50, 100])],
    }


def relax_medians(records: Sequence[Mapping], marks: Sequence[str]) -> dict:
    """Per mark, the number of converged direct relaxations and the median, minimum and maximum of their energies.

    ``records``: dictionaries with ``mark``, ``u`` and ``converged`` (one per relaxed model structure).
    """
    out = {}
    for mk in marks:
        u = np.array([r["u"] for r in records if r["mark"] == mk and r["converged"]])
        if len(u):
            out[mk] = {"n": int(len(u)), "median": float(np.median(u)), "min": float(u.min()), "max": float(u.max())}
    return out


def configurational_temperature(force_sq: np.ndarray, laplacian: np.ndarray, *, n_boot: int = 1000, seed: int = 0) -> dict:
    """Configurational temperature of an ensemble in a potential, the natural unit of that potential's energies.

    k_B T_conf = <|grad U|^2> / <laplacian U>, averages over the structures of the ensemble (for an ensemble that is
    Boltzmann-distributed in U this is its temperature). ``force_sq`` and ``laplacian`` in (kJ/mol/Å)^2 and
    kJ/mol/Å^2 per structure; entries that are not finite are left out. Returns T in K, a bootstrap 95% interval
    (``n_boot`` resamples of the structures), the number of structures and k_B T_conf in kcal/mol.
    """
    f2, lap = np.asarray(force_sq, dtype=float), np.asarray(laplacian, dtype=float)
    ok = np.isfinite(f2) & np.isfinite(lap)
    f2, lap = f2[ok], lap[ok]
    rng = np.random.default_rng(seed)
    boot = [f2[i].mean() / lap[i].mean() / KB_KJ for i in (rng.integers(0, len(f2), len(f2)) for _ in range(n_boot))]
    t = float(f2.mean() / lap.mean() / KB_KJ)
    return {"T_K": round(t, 1), "lo": round(float(np.percentile(boot, 2.5)), 1), "hi": round(float(np.percentile(boot, 97.5)), 1),
            "n": int(len(f2)), "kT_kcal": round(KB_KCAL * t, 4)}

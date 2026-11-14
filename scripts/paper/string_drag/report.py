"""Combine the drags of one system and force field: profile out and back, reliability numbers, one diagnostic figure.

    PYTHONPATH=src:. pixi run python -m scripts.paper.string_drag.report chignolin amber [--tag T]
Reads outputs/analysis/string_drag_20261113/<system>/<backend><tag>/rep*.npz; writes summary.json and profile.{pdf,png} there.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "outputs/analysis/string_drag_20261113"


def geometry_ok(atoms, xs: list[np.ndarray]) -> tuple[bool, str]:
    """Covalent bonds keep their lengths (within 0.5 Å of the first structure) and every residue stays L."""
    from scripts.paper.string_drag.geometry import bonded, chirality_volumes

    x0 = xs[0][0].astype(float)
    bi, bj = np.nonzero(np.triu(bonded(atoms, x0)))
    d0 = np.linalg.norm(x0[bi] - x0[bj], axis=1)
    dev = max(float(np.abs(np.linalg.norm(x[:, bi] - x[:, bj], axis=-1) - d0).max()) for x in xs)
    wrong = max(int((chirality_volumes(atoms, x.astype(float)) < 0).sum(axis=-1).max()) for x in xs)
    return dev <= 0.5 and wrong == 0, f"largest bond change {dev:.2f} A, inverted residues {wrong}"


def load(folder: Path, atoms) -> dict:
    """Arrays (replicate, point) for each leg, in the order of the path; drags that broke a geometry check are dropped."""
    reps, dropped = [], []
    for f in sorted(glob.glob(str(folder / "rep*.npz"))):
        z = np.load(f)
        n = len(z["path"])
        out, back = z["leg"] == 0, z["leg"] == 1
        if out.sum() != n or back.sum() != n:
            dropped.append((Path(f).name, "incomplete"))
            continue
        ok, why = geometry_ok(atoms, [z["xh"]] + ([z["ref_xh"]] if "ref_xh" in z.files else []))
        if not ok:
            dropped.append((Path(f).name, why))
            continue
        r = {"path": z["path"]}
        for k in ("u", "s", "lam", "viol", "converged", "rmsd_model", "rmsd_start", "min_contact", "n_eval"):
            r[k + "_out"], r[k + "_back"] = z[k][out], z[k][back][::-1]
        if "ref_u" in z.files:  # the back-and-forth refinement
            for k in ("ref_u", "ref_s", "ref_lam", "ref_rmsd_model", "ref_rmsd_start", "ref_min_contact"):
                r[k] = z[k]
            r["ref_sweeps"] = np.array([len(z["ref_changed"]), int(z["ref_changed"][-1])])
        reps.append(r)
    if not reps:
        raise SystemExit(f"no usable drag in {folder}: {dropped}")
    d = {k: np.stack([r[k] for r in reps]) for k in reps[0] if k != "path"}
    d["path"], d["dropped"] = reps[0]["path"], dropped
    return d


def work(lam: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Work of the holding forces along the points (trapezoid), per replicate."""
    w = np.einsum("rpi,rpi->rp", 0.5 * (lam[:, 1:] + lam[:, :-1]), np.diff(s, axis=1))
    return np.concatenate([np.zeros((len(lam), 1)), np.cumsum(w, axis=1)], axis=1)


def summarize(d: dict, marks: dict) -> dict:
    u0 = zero(d)
    eo, eb = d["u_out"] - u0, d["u_back"] - u0
    q = lambda a: [round(float(v), 2) for v in np.percentile(a, [25, 50, 75], axis=0)] if np.ndim(a) == 1 else None  # noqa: E731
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


def zero(d: dict) -> float:
    return float(min(d["u_out"][:, 0].min(), d["u_back"][:, 0].min(), d["ref_u"][:, 0].min() if "ref_u" in d else np.inf))


def figure(d: dict, marks: dict, title: str, dest: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    u0 = zero(d)
    eo, eb = d["u_out"] - u0, d["u_back"] - u0
    wk = work(d["lam_out"], d["s_out"]) + eo[:, :1]
    x = np.arange(eo.shape[1])
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    a = ax[0]
    for e, col, lab, ls in ((eo, "#1f4e79", "out", "-"), (eb, "#c0392b", "back", "--")):
        lo, mid, hi = np.percentile(e, [25, 50, 75], axis=0)
        a.fill_between(x, lo, hi, color=col, alpha=0.18, lw=0)
        a.plot(x, mid, color=col, ls=ls, lw=1.6, label=f"{lab} (median of {len(e)}, interquartile band)")
    if "ref_u" in d:
        er = d["ref_u"] - u0
        for e in er:
            a.plot(x, e, color="0.55", lw=0.5, zorder=1)
        a.plot(x, er.min(axis=0), color="k", lw=2.0, label="after back-and-forth refinement: lowest of the drags (grey: each drag)")
    a.set_ylabel("energy above the lowest start (kcal/mol)")
    a.set_title("energy along the string")
    a.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    a = ax[1]
    a.plot(x, np.median(eo, axis=0), color="#1f4e79", lw=1.6, label="energy, out")
    a.plot(x, np.median(wk, axis=0), color="#2e8b57", lw=1.3, ls=":", label="work of the holding forces")
    a.set_title("energy against work")
    a.legend(fontsize=8, frameon=False)
    a = ax[2]
    if "ref_u" in d:
        best = (d["ref_u"]).argmin(axis=0)
        a.plot(x, d["ref_rmsd_model"][best, x], color="#6b46c1", lw=1.5, label="refined, to the nearest model structure")
        a.plot(x, d["ref_rmsd_start"][best, x], color="0.4", lw=1.2, ls="--", label="refined, to its own start")
    else:
        a.plot(x, np.median(d["rmsd_model_out"], axis=0), color="#6b46c1", lw=1.5, label="to the nearest model structure")
        a.plot(x, np.median(d["rmsd_start_out"], axis=0), color="0.4", lw=1.2, ls="--", label="to its own start")
    a.set_ylabel("heavy-atom RMSD (Å)")
    a.set_title("dragged structure")
    a.legend(fontsize=8, frameon=False)
    for a in ax:
        a.set_xlabel("string point")
        for k, i in marks.items():
            a.axvline(i, color="0.75", lw=0.6, zorder=0)
            a.text(i, a.get_ylim()[1], k, ha="center", va="bottom", fontsize=8, color="0.3")
    fig.suptitle(title, fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(dest.with_suffix(".png"), dpi=170, bbox_inches="tight")
    fig.savefig(dest.with_suffix(".pdf"), bbox_inches="tight")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("system")
    ap.add_argument("backend")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    from scripts.paper.string_drag.systems import SYSTEMS

    S = SYSTEMS[a.system]()
    folder = OUT / a.system / (a.backend + a.tag)
    d = load(folder, S["atoms"])
    meta = json.load((folder / "meta.json").open()) if (folder / "meta.json").is_file() else {}
    stride = int(meta.get("stride", 1))
    marks = {k: min(int(round(i / stride)), len(d["path"]) - 1) for k, i in S["marks"].items()}
    res = summarize(d, marks)
    (folder / "summary.json").write_text(json.dumps(res, indent=1))
    figure(d, marks, f"{a.system}, {a.backend}: one system dragged along the model string, out and back", folder / "profile")
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("energy_") and not k.startswith("rmsd_")}, indent=1))


if __name__ == "__main__":
    main()

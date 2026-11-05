"""Restrained-AMBER energies along a case-figure route, from the frames ``route_frames.py`` listed and
``amber_strings_job`` scored (``<root>/results/<target>/``).

Per route point: median and interquartile range of the scored frames within R_E bins (at least 5), as
``case_figure_draw.energetics_along`` does, for
- ``total``: the restraint-free OBC2 energy of the relaxed complex (assembly scope);
- ``ligand``: assembly minus protein-only energy of the same frame (ligand–protein interaction plus the ligand's own
  terms and its solvation change; no ligand-alone term);
- ``restraint``: the restraint energy at the relaxed minimum (how far the clashes had to move).
Profiles are offset to their minimum along the route. Frames more than 5 MAD from the median total are left out and
counted. Writes ``<root>/<target>_profile.json``, ``<root>/<target>_profile.png`` and prints AMARO correlations when the
selection's AMARO energies exist.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.analysis.eftu_pooled_mbar.route_frames import ROOT
from scripts.paper import case_figure_draw as C


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--target", required=True)
    ap.add_argument("--root", type=Path, default=ROOT)
    a = ap.parse_args()

    from scripts.progress_report import paper_target_panels as ptp

    spec = json.loads((a.root / "frames" / f"{a.target}.json").read_text())
    recs = {}
    for f in sorted((a.root / "results" / a.target).glob("shard_*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if all(isinstance(r.get(s), dict) and r[s].get("status") == "ok" for s in ("protein_amber", "assembly_amber")):
                recs[(r["method"], int(r["row"]))] = r
    D = C.load(a.target)
    doc, S = D["doc"], D["S"]
    path = C.route_path(D)
    bx, by = S["xe"][1] - S["xe"][0], S["ye"][1] - S["ye"][0]

    # plotted CVs and AMARO energy of every scored frame, from the energetics selection it was drawn from
    xy, tot, lig, res, rmsd, amaro, kres = [], [], [], [], [], [], set()
    for m in sorted({k[0] for k in recs}):
        cell = C.ENER / a.target / m
        sel = np.load(cell / "selection.npz")
        names = [str(n) for n in sel["cv_names"]]
        at = {int(r): i for i, r in enumerate(sel["term_row"])}
        am = np.load(cell / "amaro.npz")["amaro_energy"] if (cell / "amaro.npz").is_file() else None
        for (mm, row), r in recs.items():
            if mm != m:
                continue
            i = at[row]
            xy.append([sel["cv"][i, names.index(doc["cv_x"])] * ptp.sc(doc["cv_x"]),
                       sel["cv"][i, names.index(doc["cv_y"])] * ptp.sc(doc["cv_y"])])
            A, P = r["assembly_amber"], r["protein_amber"]
            tot.append(A["total"])
            lig.append(A["total"] - P["total"])
            res.append(A["restraint_energy_kj_mol"])
            rmsd.append(A["heavy_atom_rmsd_A"])
            kres.add(float(A["k_restraint_kj_mol_A2"]))
            amaro.append(float(am[i]) if am is not None else np.nan)
    xy, tot, lig, res, rmsd, amaro = map(np.asarray, (xy, tot, lig, res, rmsd, amaro))
    med = np.median(tot)
    mad = np.median(np.abs(tot - med)) * 1.4826
    ok = np.abs(tot - med) <= 5 * mad
    out = {"target": a.target, "n_listed": len(spec["frames"]), "n_scored": len(tot), "n_outliers_5mad": int((~ok).sum()),
           "heavy_atom_rmsd_A": np.percentile(rmsd, [50, 95, 100]).round(3).tolist(), "s": path["s"].tolist(),
           "k_restraint_kj_mol_A2": sorted(kres)[0] if len(kres) == 1 else sorted(kres),
           "template": spec.get("template"), "k_per_point": spec["k_per_point"], "radius_bins": spec["radius_bins"],
           "frames_listed_per_point": spec["frames_per_point"]}
    n_used = np.zeros(len(path["s"]), dtype=int)
    for name, v in (("total", tot), ("ligand", lig), ("restraint", res), ("amaro", amaro)):
        q = np.full((3, len(path["s"])), np.nan)
        for i, p in enumerate(path["xy"]):
            if not np.isfinite(p).all():
                continue
            near = ok & np.isfinite(v) & (np.hypot((xy[:, 0] - p[0]) / bx, (xy[:, 1] - p[1]) / by) <= C.R_E)
            if name == "total":
                n_used[i] = int(near.sum())
            if near.sum() >= 5:
                q[:, i] = np.quantile(v[near], [0.5, 0.25, 0.75])
        if np.isfinite(q[0]).any():
            q -= np.nanmin(q[0])
        out[name] = {"med": q[0].tolist(), "q1": q[1].tolist(), "q3": q[2].tolist(),
                     "points_resolved": int(np.isfinite(q[0]).sum())}
    out["frames_scored_per_point"] = n_used.tolist()  # within R_E after the 5-MAD cut; >= 5 draws the median
    from scipy.stats import pearsonr, spearmanr

    fin = ok & np.isfinite(amaro)
    if fin.sum() > 10:
        out["amaro_corr_frames"] = {"pearson": float(pearsonr(tot[fin], amaro[fin])[0]),
                                    "spearman": float(spearmanr(tot[fin], amaro[fin])[0]), "n": int(fin.sum())}
        a_med, t_med = np.array(out["amaro"]["med"]), np.array(out["total"]["med"])
        f2 = np.isfinite(a_med) & np.isfinite(t_med)
        out["amaro_corr_route"] = {"pearson": float(pearsonr(t_med[f2], a_med[f2])[0]), "n": int(f2.sum())}
    (a.root / f"{a.target}_profile.json").write_text(json.dumps(out, indent=1))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = np.asarray(path["s"])
    fig, axs = plt.subplots(4, 1, figsize=(4.2, 7.0), sharex=True)
    axs[0].plot(s, path["F"] - np.nanmin(path["F"]), color="k", lw=1)
    axs[0].set_ylabel(r"$-\ln p$")
    for ax, name, lab in zip(axs[1:], ("total", "ligand", "restraint"),
                             ("AMBER total (kJ/mol)", "assembly − protein (kJ/mol)", "restraint (kJ/mol)")):
        q = out[name]
        ax.fill_between(s, q["q1"], q["q3"], color="#d9c9a0", alpha=0.7, lw=0)
        ax.plot(s, q["med"], color="#8c2d04", lw=1)
        ax.set_ylabel(lab, fontsize=8)
    for k, sk in path["at"].items():
        for ax in axs:
            ax.axvline(sk, color="0.6", lw=0.5, ls=":")
        axs[0].text(sk, axs[0].get_ylim()[1], k, ha="center", va="bottom", fontsize=7)
    axs[-1].set_xlabel("position along the string")
    fig.tight_layout()
    fig.savefig(a.root / f"{a.target}_profile.png", dpi=160)
    print(json.dumps({k: v for k, v in out.items() if k not in ("s", "total", "ligand", "restraint", "amaro",
                                                                 "frames_listed_per_point", "frames_scored_per_point")}),
          {n: out[n]["points_resolved"] for n in ("total", "ligand", "restraint", "amaro")})


if __name__ == "__main__":
    main()

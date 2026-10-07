#!/usr/bin/env python
"""Where does the model put the ligand in a two-site system?

For each cell directory: the share of CV samples at the ATP-site crystal pose, at the
lipid-pocket crystal pose and elsewhere (reweighted when the cell is biased), and, from
the saved structures, the places the ligand occupies: clusters of its centre in the
protein frame, with the residues that line each.

    pixi run python scripts/analyze_twosite.py outputs/twosite_wrap/p38_gg5/iid [more cells] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for p in (REPO / "src", REPO):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

PROT = set("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split())
#: Å. A pose within this RMSD of a crystal pose counts as that site.
AT_SITE = 3.0
#: Å. Ligand centres closer than this belong to one place.
CLUSTER = 6.0


def kabsch(x: np.ndarray, y: np.ndarray):
    xc, yc = x.mean(0), y.mean(0)
    u, _, vt = np.linalg.svd((x - xc).T @ (y - yc))
    d = np.sign(np.linalg.det(u @ vt))
    return u @ np.diag([1, 1, d]) @ vt, xc, yc


def artefact_rounds(step: np.ndarray, r1: np.ndarray, r2: np.ndarray) -> set[int]:
    """Rounds whose recorded RMSD to the ATP pose is not a measurement.

    Before the stream-pool fix the prefetched CV batch could be computed from coordinates the GPU had not
    written yet: every walker of the round then reads the same constant, NaN, or a noise-sized value, while
    the saved structures are normal and the RMSD to the other site, evaluated later in the same call, is right.
    A round is dropped when its values are all NaN, when many walkers share one exact value, or when every
    walker jumps away from the run's usual RMSD at once while the RMSD to the other site does not move
    (walkers move independently, and a ligand that moves changes both RMSDs).
    """
    rounds = np.unique(step)
    med1 = np.array([np.nanmedian(r1[step == st]) if np.isfinite(r1[step == st]).any() else np.nan for st in rounds])
    med2 = np.array([np.nanmedian(r2[step == st]) if np.isfinite(r2[step == st]).any() else np.nan for st in rounds])
    base1, base2 = np.nanmedian(med1), np.nanmedian(med2)
    bad = set()
    for st, m1, m2 in zip(rounds, med1, med2):
        v = r1[step == st]
        if len(v) < 8:
            continue
        fin = v[np.isfinite(v)]
        _, counts = np.unique(np.round(fin, 6), return_counts=True)
        repeated = len(counts) > 0 and counts.max() >= max(8, 0.1 * len(v))
        jumped = len(fin) > 0 and fin.min() > base1 + AT_SITE and abs(m2 - base2) < 0.5
        if len(fin) == 0 or repeated or jumped:
            bad.add(int(st))
    return bad


def cv_shares(cell: Path) -> dict | None:
    dumps = sorted(cell.glob("checkpoints/step_*-*/all_replicas_cv_dump.json"))
    if not dumps:
        return None
    d = json.loads(dumps[-1].read_text())
    names = [str(n) for n in d.get("stored_cv_names") or d.get("dump_cvs")]
    i1, i2 = names.index("ligand_rmsd_xtal"), names.index("ligand_rmsd_site2_xtal")
    rows = [s for s in d["samples"] if s.get("replica_idx", 0) == 0]
    cv = np.array([s["cv"] for s in rows], dtype=float)
    steps_all = np.array([s["mc_step"] for s in rows])
    bad = artefact_rounds(steps_all, cv[:, i1], cv[:, i2])
    ok = np.isfinite(cv[:, [i1, i2]]).all(1) & ~np.isin(steps_all, list(bad))
    rows = [s for s, k in zip(rows, ok) if k]
    cv = cv[ok]
    # importance weight of a biased sample: exp(+V/kT) with the bias as recorded (frozen when present)
    bias = np.array([(s.get("frozen_bias_kbt") if s.get("frozen_bias_kbt") is not None else s.get("explore_bias_kbt") or 0.0) for s in rows], dtype=float)
    biased = bool(np.abs(bias).max() > 0) and str(d.get("bias_method", "")) != "none"
    logw = bias - bias.max() if biased else np.zeros(len(rows))
    w = np.exp(logw)
    w /= w.sum()
    r1, r2 = cv[:, i1], cv[:, i2]
    s1, s2 = r1 < AT_SITE, r2 < AT_SITE
    return {
        "dump": str(dumps[-1]), "round": int(steps_all.max()), "n": len(rows), "biased": biased, "artefact_rounds": len(bad),
        "rmsd1_max": float(cv[:, i1].max()),
        "ess": float(1.0 / (w @ w)),
        "share_site1": float(w[s1].sum()), "share_site2": float(w[s2].sum()), "share_other": float(w[~s1 & ~s2].sum()),
        "count_site1": int(s1.sum()), "count_site2": int(s2.sum()), "count_other": int((~s1 & ~s2).sum()),
        "rmsd1_quantiles": [float(np.quantile(r1, q)) for q in (0, 0.05, 0.5, 0.95, 1)],
        "rmsd2_quantiles": [float(np.quantile(r2, q)) for q in (0, 0.05, 0.5, 0.95, 1)],
        "rmsd2_min": float(r2.min()),
    }


def ligand_places(cell: Path, ligand: str, refs: dict[str, np.ndarray] | None = None) -> dict | None:
    import gemmi

    dirs = [p for p in sorted(cell.glob("checkpoints/step_*/structures")) if re.fullmatch(r"step_\d+", p.parent.name)]
    if not dirs:
        return None
    cif = sorted(dirs[0].glob("*.cif"))[0]
    st = gemmi.read_structure(str(cif))
    atoms = [(res.name, res.seqid.num, a.name) for ch in st[0] for res in ch for a in res]
    ca = np.array([i for i, a in enumerate(atoms) if a[0] in PROT and a[2] == "CA"])
    lig = np.array([i for i, a in enumerate(atoms) if a[0] == ligand])
    prot = np.array([i for i, a in enumerate(atoms) if a[0] in PROT])
    frames, steps = [], []
    for d in dirs:
        z = np.load(d / "all_walkers.npz")
        keep = z["replica_idx"] == 0
        frames.append(z["coords"][keep][:, : len(atoms)].astype(float))
        steps += [int(s) for s in z["mc_step"][keep]]
    x = np.concatenate(frames)
    ref = x[0]
    centres, near = [], []
    for f in x:
        r, xc, yc = kabsch(f[ca], ref[ca])
        g = (f - xc) @ r + yc
        centres.append(g[lig].mean(0))
        dmin = np.linalg.norm(g[prot][:, None] - g[lig][None], axis=2).min(1)
        near.append({atoms[i][1] for i in prot[dmin < 4.5]})
    centres = np.array(centres)
    # greedy clustering of the ligand centre, largest first
    left = np.arange(len(centres))
    clusters = []
    while len(left):
        dm = np.linalg.norm(centres[left][:, None] - centres[left][None], axis=2) < CLUSTER
        k = int(dm.sum(1).argmax())
        members = left[dm[k]]
        res: dict[int, int] = {}
        for m in members:
            for r in near[m]:
                res[r] = res.get(r, 0) + 1
        common = sorted(r for r, c in res.items() if c >= 0.5 * len(members))
        clusters.append({
            "n": int(len(members)), "share": float(len(members) / len(centres)), "centre": centres[members].mean(0).round(1).tolist(),
            "residues": common, "example": {"step": steps[int(members[0])], "index": int(members[0])},
            "members": [int(m) for m in members[:400]],
        })
        left = left[~dm[k]]
    return {"n_structures": int(len(x)), "clusters": clusters, "template_cif": str(cif)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cells", nargs="+", type=Path)
    ap.add_argument("--ligand", default="GG5")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()
    out = {}
    for cell in args.cells:
        print(f"== {cell}")
        sh = cv_shares(cell)
        if sh is None:
            print("  no CV dump yet")
            continue
        print(f"  round {sh['round']}, {sh['n']} samples{' (reweighted, ESS %.0f)' % sh['ess'] if sh['biased'] else ''}")
        print(f"  at the ATP-site pose (RMSD < {AT_SITE} Å): {100 * sh['share_site1']:.2f}% ({sh['count_site1']} samples)")
        print(f"  at the lipid-pocket pose:                {100 * sh['share_site2']:.2f}% ({sh['count_site2']} samples)")
        print(f"  elsewhere:                               {100 * sh['share_other']:.2f}% ({sh['count_other']} samples)")
        print(f"  RMSD to site 1, min/5%/median/95%/max: {np.round(sh['rmsd1_quantiles'], 2)}")
        print(f"  RMSD to site 2, min/5%/median/95%/max: {np.round(sh['rmsd2_quantiles'], 2)}")
        pl = ligand_places(cell, args.ligand)
        if pl:
            print(f"  ligand places in {pl['n_structures']} saved structures (centres within {CLUSTER} Å):")
            for k, c in enumerate(pl["clusters"][:8], 1):
                print(f"    place {k}: {c['n']} structures ({100 * c['share']:.1f}%), lined by residues {c['residues']}")
        out[str(cell)] = {"cv": sh, "places": pl}
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out))


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Recompute a cell's stored crystal-pose ligand RMSD with the full ligand symmetry.

References built before 31 Oct 2026 keep the automorphisms of the CCD molecule with its bond orders, in which
resonance-equivalent atoms (the terminal oxygens of a phosphate, a sulfonyl or a carboxylate) are distinct; the model
names such atoms without regard to the CCD's resonance form, so one pose fell into bands of RMSD (EF-Tu GDP: 0.40,
0.80, 1.02 A). This script evaluates ``ligand_rmsd_*xtal`` on every stored structure of a cell twice, with the
reference's stored permutations (which must reproduce the stored CV: the check that slots, atoms and estimator are
the campaign's) and with the element-graph permutations of ``xtal_pose._ligand_symmetries``, and writes both. With
``--site-exclude A-B`` it also writes ``new_core``: the same full-symmetry RMSD after superposing the binding site
without residues A-B. The EF-Tu site includes three switch-I residues (45, 59, 60), so a displaced switch I drags the
fit and moves the nucleotide 3 A that it does not move relative to the rest of its site.

    PYTHONPATH=src:. python scripts/recompute_xtal_rmsd.py <cell> --reference <npz> --code GDP \
        --cv ligand_rmsd_gdp_xtal --out <file.npz> [--tau 0.1] [--site-exclude 40-66]
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
import torch

CHUNK = 4096


def slot_atoms(cell: Path) -> list[tuple[str, int, str, str]]:
    """(chain, residue number, residue name, atom name) of every live slot, from the cell's dumped mmCIF (its atoms
    are the slots in order)."""
    import gemmi

    template = sorted(cell.glob("checkpoints/step_*/structures/r000_w*.cif"))[0]
    st = gemmi.read_structure(str(template))
    return [(ch.name, r.seqid.num, r.name, a.name) for ch in st[0] for r in ch for a in r]


def ligand_names(cell: Path, lig_idx: np.ndarray, code: str) -> list[str]:
    """Atom names of the live slots ``lig_idx``."""
    out = [slot_atoms(cell)[i] for i in lig_idx]
    if any(rn != code.upper() for _c, _r, rn, _a in out):
        raise ValueError(f"slots {lig_idx.tolist()} are {sorted({rn for _c, _r, rn, _a in out})}, not {code}")
    return [a for _c, _r, _rn, a in out]


def hard_min(ev, X: torch.Tensor) -> np.ndarray:
    """Ligand RMSD minimised over the permutations (what Runs N' Poses / OpenStructure report); the evaluator's own
    ``_rmsd`` is the softmin (softmax-weighted mean, tau 0.1 A) the sampler biases, a few hundredths of an A higher."""
    mobile = X[:, ev.site_idx]
    rot, c_m, c_t = ev._kabsch(mobile, ev.site_ref.expand_as(mobile), ev._site_w.expand(mobile.shape[:-1]))
    lig = (X[:, ev.lig_idx] - c_m) @ rot.transpose(-1, -2) + c_t
    msd = (lig.unsqueeze(1) - ev.lig_ref[ev.perms].unsqueeze(0)).square().sum(-1).mean(-1)
    return torch.sqrt(msd.min(-1).values).numpy()


def recompute(cell: Path, reference: Path, code: str, cv: str, tau: float,
              site_exclude: tuple[int, int] | None = None) -> dict[str, np.ndarray]:
    from scripts.progress_report.render_paper_insets import Terminal
    from tps_cofolding.physics.cv.xtal_pose import XtalPoseEvaluator, _ligand_symmetries, load_xtal_reference

    T = Terminal(cell)
    old = load_xtal_reference(reference)
    names = ligand_names(cell, old.lig_idx, code)
    perms = _ligand_symmetries(code, names, max_perms=100000)
    new = dataclasses.replace(old, perms=perms)
    refs = {"old": old, "new": new}
    if site_exclude is not None:
        resnum = np.array([slot_atoms(cell)[i][1] for i in old.site_idx])
        keep = ~((resnum >= site_exclude[0]) & (resnum <= site_exclude[1]))
        refs["core"] = dataclasses.replace(new, site_idx=new.site_idx[keep], site_ref=new.site_ref[keep])
    cols = np.unique(np.concatenate([old.lig_idx, old.site_idx]))
    remap = {c: k for k, c in enumerate(cols)}

    def local(ref):
        return dataclasses.replace(ref, lig_idx=np.array([remap[i] for i in ref.lig_idx]),
                                   site_idx=np.array([remap[i] for i in ref.site_idx]),
                                   prot_idx=np.array([remap[i] for i in ref.site_idx]), prot_ref=ref.site_ref,
                                   n_live=len(cols))

    ev_old = XtalPoseEvaluator(local(old), device=torch.device("cpu"), rmsd_softmin_angstrom=tau)
    ev_new = XtalPoseEvaluator(local(new), device=torch.device("cpu"), rmsd_softmin_angstrom=tau)
    ev_core = (XtalPoseEvaluator(local(refs["core"]), device=torch.device("cpu"), rmsd_softmin_angstrom=tau)
               if "core" in refs else None)
    n = len(T.round)
    r_old, r_new, r_min, r_core, r_core_min = (np.full(n, np.nan) for _ in range(5))
    for k in range(0, n, CHUNK):
        rows = np.arange(k, min(n, k + CHUNK))
        X = torch.as_tensor(np.asarray(T.coords(rows))[:, cols], dtype=torch.float64)
        ok = torch.isfinite(X).all(dim=(1, 2))
        if ok.any():
            Xo = X[ok]
            r_old[rows[ok.numpy()]] = ev_old._rmsd(Xo).numpy()
            r_new[rows[ok.numpy()]] = ev_new._rmsd(Xo).numpy()
            r_min[rows[ok.numpy()]] = hard_min(ev_new, Xo)
            if ev_core is not None:
                r_core[rows[ok.numpy()]] = ev_core._rmsd(Xo).numpy()
                r_core_min[rows[ok.numpy()]] = hard_min(ev_core, Xo)
    extra = ({"new_core": r_core, "new_core_min": r_core_min, "site_exclude": np.array(site_exclude)}
             if ev_core is not None else {})
    return {**extra, "stored": T.col(cv), "old_perms": r_old, "new_perms": r_new, "new_min": r_min,
            "round": T.round, "n_perms_old": np.int64(old.perms.shape[0]), "n_perms_new": np.int64(perms.shape[0]),
            "names": np.array(names)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cell", type=Path)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--code", required=True)
    ap.add_argument("--cv", required=True)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--site-exclude", default=None, help="residues A-B left out of the superposition site")
    a = ap.parse_args()
    ex = tuple(int(v) for v in a.site_exclude.split("-")) if a.site_exclude else None
    r = recompute(a.cell.resolve(), a.reference, a.code, a.cv, a.tau, ex)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **r)
    ok = np.isfinite(r["old_perms"])
    dev = np.abs(r["old_perms"][ok] - r["stored"][ok])
    print(json.dumps({"cell": str(a.cell), "rows": int(len(ok)), "finite": int(ok.sum()),
                      "perms": [int(r["n_perms_old"]), int(r["n_perms_new"])],
                      "stored_vs_old_max_abs": float(dev.max()), "stored_vs_old_p99": float(np.quantile(dev, 0.99)),
                      "old_quantiles": np.quantile(r["old_perms"][ok], [0.01, 0.25, 0.5, 0.75, 0.99]).round(3).tolist(),
                      "new_quantiles": np.quantile(r["new_perms"][ok], [0.01, 0.25, 0.5, 0.75, 0.99]).round(3).tolist(),
                      "changed_gt_0.05": float((np.abs(r["new_perms"][ok] - r["old_perms"][ok]) > 0.05).mean()),
                      **({"core_min_quantiles": np.quantile(r["new_core_min"][ok], [0.01, 0.25, 0.5, 0.75, 0.99]).round(3).tolist()}
                         if "new_core" in r else {})}))


if __name__ == "__main__":
    main()

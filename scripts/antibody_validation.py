#!/usr/bin/env python
"""Validate the antibody runs against the experimental data in ``cache/antibody``. Read-only on run data.

Stages:

``crystal``  hinge CVs of the intact IgG crystals (1HZH, 5DK3), computed with the campaign CV code.
``report``   per cell: H3 state recovery (Study A) and hinge distributions vs EMD-6099 (Study B).
``rmsf``     per-residue RMSF of a cell's dumped structures (the rigid-H3 control check).
``saxs``     I(q) of an IgG cell's dumped structures against the deposited rituximab curve (SASDMX3).

    pixi run python scripts/antibody_validation.py crystal
    pixi run python scripts/antibody_validation.py report --root outputs/antibody_af3
    pixi run python scripts/antibody_validation.py rmsf outputs/antibody_af3/nistmab_fv/opes_explore
    pixi run python scripts/antibody_validation.py saxs outputs/antibody_af3/rituximab_igg1/opes_explore
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "scripts", REPO / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

DATA = REPO / "cache/antibody"
OUT = REPO / "outputs/analysis/antibody"
SYSTEMS = ("rituximab_fv", "nistmab_fv", "rituximab_igg1")
METHODS = ("iid", "opes_explore", "composite_explore")
#: a deposited state counts as reached when a sample lies within this Cα RMSD of it
RECOVERY_A = 1.0
#: the control passes when its H3 RMSF exceeds the framework RMSF by no more than this
RMSF_MARGIN_A = 1.0
NM_TO_A = 10.0
INTACT_CRYSTALS = ("1HZH", "5DK3")


# ------------------------------------------------------------------------------------ crystal reference points
def _ca_chains(pid: str) -> dict[str, tuple[str, dict[int, np.ndarray]]]:
    """Per protein chain of a cached entry: its sequence and {polymer index: Cα}."""
    import gemmi

    st = gemmi.read_structure(str(DATA / f"pdb/{pid}.cif"))
    st.setup_entities()
    st.remove_alternative_conformations()
    out = {}
    for ch in st[0]:
        pol = ch.get_polymer()
        if len(pol) < 100:
            continue
        seq = gemmi.one_letter_code([r.name for r in pol])
        ca = {i: np.array(r["CA"][0].pos.tolist()) for i, r in enumerate(pol) if r.find_atom("CA", "*")}
        out[ch.name] = (seq, ca)
    return out


def crystal_hinge(pid: str) -> dict[str, Any]:
    """Hinge CVs of one intact IgG crystal, through the campaign's own CV functions.

    Each crystal heavy chain is aligned to the rituximab heavy chain, which carries the Fab/Fc boundaries, and
    each light chain joins the Fab arm whose centroid it sits closest to.
    """
    import torch

    from prep_antibody import _align
    from tps_cofolding.physics.bias.cv_registry import build_cv

    lm = json.loads((DATA / "sequences.json").read_text())["rituximab"]
    heavy_ref = lm["heavy"]
    chains = _ca_chains(pid)
    heavy = sorted(c for c, (s, _) in chains.items() if len(s) > 400)
    light = sorted(c for c, (s, _) in chains.items() if 180 < len(s) < 240)
    if len(heavy) != 2 or len(light) != 2:
        raise SystemExit(f"{pid}: expected two heavy and two light chains, found {heavy} and {light}")
    rows: list[np.ndarray] = []
    groups: dict[str, list[int]] = {}

    def add(name: str, points: list[np.ndarray]) -> None:
        groups.setdefault(name, []).extend(range(len(rows), len(rows) + len(points)))
        rows.extend(points)

    arms = []
    for hc in heavy:
        seq, ca = chains[hc]
        amap = _align(seq, heavy_ref)  # crystal polymer index -> rituximab residue number
        fab = [ca[i] for i in sorted(ca) if i in amap and amap[i] <= lm["igg1"]["fab_heavy_last"]]
        fc = [ca[i] for i in sorted(ca) if i in amap and amap[i] >= lm["igg1"]["fc_first"]]
        arms.append((hc, fab, fc))
    taken: set[str] = set()
    for k, (_hc, fab, fc) in enumerate(arms, 1):
        centre = np.mean(fab, axis=0)
        lc = min((c for c in light if c not in taken),
                 key=lambda c: float(np.linalg.norm(np.mean(list(chains[c][1].values()), axis=0) - centre)))
        taken.add(lc)
        add(f"fab{k}", fab + list(chains[lc][1].values()))
        add("fc", fc)
    x = torch.tensor(np.array(rows), dtype=torch.float64)
    idx = {k: torch.tensor(v) for k, v in groups.items()}
    cvs = ["domain_distance_fab1_fab2", "domain_distance_fab1_fc", "domain_distance_fab2_fc",
           "domain_angle_fab1_fc_fab2"]
    got = {cv: round(float(build_cv(cv, domain_atom_indices=idx)(x)), 2) for cv in cvs}
    got["n_ca"] = {k: len(v) for k, v in groups.items()}
    return got


def stage_crystal(_args: argparse.Namespace) -> None:
    out = {pid: crystal_hinge(pid) for pid in INTACT_CRYSTALS}
    (DATA / "crystal_hinge.json").write_text(json.dumps(out, indent=1))
    for pid, rec in out.items():
        print(f"{pid}: Fab-Fab {rec['domain_distance_fab1_fab2']} Å, "
              f"Fab-Fc {rec['domain_distance_fab1_fc']}/{rec['domain_distance_fab2_fc']} Å, "
              f"Fab1-Fc-Fab2 {rec['domain_angle_fab1_fc_fab2']}°")
    print(f"wrote {(DATA / 'crystal_hinge.json').relative_to(REPO)}")


# ------------------------------------------------------------------------------------------ reweighted samples
def load_cell(cell_dir: Path, yaml_path: Path) -> dict[str, Any] | None:
    """Reweighted CV samples of one cell, by the same policy as the progress page's FES."""
    from scripts.plot_ablation_5x11_system_fes import (
        COMPOSITE_METHODS,
        DEFAULT_COMPOSITE_REPLICA_IDX_MAX,
        _newest_cv_dump_json,
        _shoot_fes,
        fes_spec_from_campaign,
    )
    from tps_cofolding.evaluation.tps.oneopes_fes import filter_replica_samples, reweight_log_weights_pooled

    dump_path = _newest_cv_dump_json(cell_dir) if cell_dir.is_dir() else None
    if dump_path is None:
        return None
    p4 = _shoot_fes()
    spec = fes_spec_from_campaign(yaml_path)
    dump = json.loads(dump_path.read_text(encoding="utf-8"))
    names = [str(n) for n in (dump.get("stored_cv_names") or dump.get("dump_cvs") or [])]
    rows = filter_replica_samples(dump.get("samples") or [])
    if cell_dir.name in COMPOSITE_METHODS:
        per_group = str(dump.get("bias_sharing", "")).lower() == "per_group"
        rows = p4.keep_replicas_upto(rows, max_idx=0 if per_group else DEFAULT_COMPOSITE_REPLICA_IDX_MAX)
    if not rows:
        return None
    logw = reweight_log_weights_pooled(
        rows, burnin_fraction=float(spec.burnin), kbt0=p4.KBT, policy=p4.SNIS_POLICY,
        tempering_mode=dump.get("tempering_mode"), bias_scale_by_replica=p4.bias_scale_by_replica(dump) or None,
    )
    cv = np.array([r.cv for r in rows], dtype=np.float64)
    ok = np.isfinite(logw) & np.isfinite(cv).all(1)
    if int(ok.sum()) < 50 or cv.shape[1] != len(names):
        return None
    w = np.exp(logw[ok] - logw[ok].max())
    step = np.array([r.mc_step for r in rows], dtype=np.int64)[ok]
    return {"cv": cv[ok], "w": w / w.sum(), "names": names, "round": int(step.max()),
            "n": int(ok.sum()), "ess": float(w.sum() ** 2 / (w @ w) / w.size), "dump": str(dump_path)}


def _column(cell: dict[str, Any], name: str) -> np.ndarray | None:
    return cell["cv"][:, cell["names"].index(name)] if name in cell["names"] else None


def _wquant(x: np.ndarray, w: np.ndarray, qs: tuple[float, ...]) -> list[float]:
    o = np.argsort(x)
    c = np.cumsum(w[o]) / w[o].sum()
    return [round(float(np.interp(q, c, x[o])), 3) for q in qs]


def _wmode(x: np.ndarray, w: np.ndarray, lo: float, hi: float, bins: int = 60) -> float:
    h, edges = np.histogram(x, bins=bins, range=(lo, hi), weights=w)
    return round(float(0.5 * (edges[int(h.argmax())] + edges[int(h.argmax()) + 1])), 3)


# ------------------------------------------------------------------------------------------------- Study A / B
KBT = 2.49434  # kJ/mol at the sampler temperature, as in the campaigns


def h3_report(cell: dict[str, Any]) -> dict[str, Any]:
    """Per CDR-H3 state column: closest sample, reweighted population within RECOVERY_A, and its free energy."""
    out: dict[str, Any] = {}
    cols = [n for n in cell["names"] if n.startswith("rmsd_to_") and "_h3" in n]
    for name in cols:
        x = _column(cell, name) * NM_TO_A
        near = x <= RECOVERY_A
        pop = float(cell["w"][near].sum())
        out[name] = {"min_A": round(float(x.min()), 3), "population": round(pop, 5),
                     "reached": bool(near.any()),
                     "quantiles_A": _wquant(x, cell["w"], (0.05, 0.5, 0.95))}
    best = max((v["population"] for v in out.values()), default=0.0)
    for v in out.values():
        v["dF_kJ_per_mol"] = (None if v["population"] <= 0 or best <= 0
                              else round(-KBT * float(np.log(v["population"] / best)), 2))
    return out


def hinge_report(cell: dict[str, Any]) -> dict[str, Any]:
    """Reweighted hinge distributions against the EMD-6099 statistics and the crystal points."""
    lit = json.loads((DATA / "literature_values.json").read_text())["emd6099_hinge"]
    crystals = json.loads((DATA / "crystal_hinge.json").read_text()) if (DATA / "crystal_hinge.json").is_file() else {}
    out: dict[str, Any] = {}
    dist_range = lit["interdomain_distance_range_A"]
    for name, (lo, hi), peak in (
        ("domain_distance_fab1_fab2", (30.0, 160.0), lit["fab_fab_distance_peak_A"][0]),
        ("domain_distance_fab1_fc", (30.0, 160.0), lit["fab_fc_distance_peak_A"][0]),
        ("domain_distance_fab2_fc", (30.0, 160.0), lit["fab_fc_distance_peak_A"][0]),
    ):
        x = _column(cell, name)
        if x is None:
            continue
        x = x * NM_TO_A
        out[name] = {
            "unit": "A", "mode": _wmode(x, cell["w"], lo, hi), "experimental_peak": peak,
            "quantiles": _wquant(x, cell["w"], (0.05, 0.5, 0.95)),
            "fraction_in_experimental_range": round(float(cell["w"][(x >= dist_range[0]) & (x <= dist_range[1])].sum()), 4),
            "crystals": {pid: rec[name] for pid, rec in crystals.items() if name in rec},
        }
    ang = _column(cell, "domain_angle_fab1_fc_fab2")
    if ang is not None:
        lo_hi = lit["fab1_fc_fab2_angle_range_deg_over_90pct"]
        out["domain_angle_fab1_fc_fab2"] = {
            "unit": "deg", "mode": _wmode(ang, cell["w"], 0.0, 180.0),
            "experimental_peak": lit["fab1_fc_fab2_angle_peak_deg"][0],
            "experimental_range_over_90pct": lo_hi,
            "quantiles": _wquant(ang, cell["w"], (0.05, 0.5, 0.95)),
            "fraction_in_experimental_range": round(
                float(cell["w"][(ang >= lo_hi[0]) & (ang <= lo_hi[1])].sum()), 4),
            "crystals": {pid: rec["domain_angle_fab1_fc_fab2"] for pid, rec in crystals.items()},
        }
    rg = _column(cell, "rg")
    if rg is not None:
        sas = json.loads((DATA / "sasbdb/SASDMX3/summary.json").read_text())
        out["rg"] = {"unit": "nm", "mode": _wmode(rg, cell["w"], 3.5, 7.5),
                     "quantiles": _wquant(rg, cell["w"], (0.05, 0.5, 0.95)),
                     "saxs_guinier_rg_nm": sas.get("guinier_rg"),
                     "note": "sampled Rg is heavy-atom and carries no hydration shell; the I(q) fit is the test"}
    return out


def stage_report(args: argparse.Namespace) -> None:
    from generate_antibody_campaigns import path_for

    root = Path(args.root) if Path(args.root).is_absolute() else REPO / args.root
    report: dict[str, Any] = {"root": str(root), "cells": {}}
    for system in SYSTEMS:
        for method in METHODS:
            yaml_path = path_for(system, method)
            cell_dir = root / system / method
            if not yaml_path.is_file():
                continue
            cell = load_cell(cell_dir, yaml_path)
            if cell is None:
                print(f"{system}/{method}: no usable dump in {cell_dir.relative_to(REPO) if cell_dir.is_relative_to(REPO) else cell_dir}")
                continue
            rec: dict[str, Any] = {"round": cell["round"], "n_samples": cell["n"], "ess": round(cell["ess"], 4),
                                   "dump": cell["dump"]}
            h3 = h3_report(cell)
            if h3:
                rec["cdr_h3"] = h3
            if system == "rituximab_igg1":
                rec["hinge"] = hinge_report(cell)
            report["cells"][f"{system}/{method}"] = rec
            print(f"{system}/{method}: round {cell['round']}, {cell['n']} samples, ESS {cell['ess']:.3f}")
            for name, v in h3.items():
                print(f"   {name}: min {v['min_A']} Å, population {v['population']}, "
                      f"{'reached' if v['reached'] else 'NOT reached'}")
            for name, v in (rec.get("hinge") or {}).items():
                extra = (f", experiment {v['experimental_peak']}" if "experimental_peak" in v else "")
                print(f"   {name}: mode {v['mode']} {v['unit']}{extra}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "validation.json").write_text(json.dumps(report, indent=1))
    print(f"wrote {(OUT / 'validation.json').relative_to(REPO)} ({len(report['cells'])} cell(s))")


# --------------------------------------------------------------------------------------- dumped structures
def dump_atoms(npz: Path) -> dict[str, np.ndarray]:
    """Atom table of a structure dump, read from the mmCIF written beside it (the npz holds coordinates only)."""
    import gemmi

    cifs = sorted(npz.parent.glob("r*_w*.cif"))
    if not cifs:
        raise SystemExit(f"no mmCIF beside {npz}; the atom names come from it")
    st = gemmi.read_structure(str(cifs[0]))
    rows = [(ch.name, res.seqid.num, res.name.upper(), a.name.upper(), a.element.name.upper())
            for ch in st[0] for res in ch for a in res]
    return {
        "chain": np.array([r[0] for r in rows]),
        "resseq": np.array([r[1] for r in rows], dtype=np.int64),
        "res_name": np.array([r[2] for r in rows]),
        "atom_name": np.array([r[3] for r in rows]),
        "element": np.array([r[4] for r in rows]),
    }


def iter_dumps(cell_dir: Path, *, stride: int = 1) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """``(coords [n_frames, n_atoms, 3], atom table, mc_step)`` of every dumped structure of a cell."""
    from scripts.progress_report.basin_structures import dumped_structures

    files = dumped_structures(cell_dir)
    if not files:
        raise SystemExit(f"no dumped structures under {cell_dir}")
    atoms = dump_atoms(files[0])
    frames, steps = [], []
    n_atoms = len(atoms["chain"])
    for npz in files:
        z = np.load(npz)
        c = np.asarray(z["coords"], dtype=np.float64)
        # live coordinates are padded to a multiple of 32 for the compiled batch; the padding rows trail the
        # real atoms, which the mmCIF enumerates
        if c.shape[1] < n_atoms:
            raise SystemExit(f"{npz}: {c.shape[1]} atoms, fewer than the {n_atoms} its mmCIF lists")
        frames.extend(c[::stride, :n_atoms, :])
        steps.extend(np.asarray(z["mc_step"])[::stride])
    return np.array(frames), atoms, np.array(steps, dtype=np.int64)


# ------------------------------------------------------------------------------------------------------- SAXS
def stage_saxs(args: argparse.Namespace) -> None:
    """Fit the dumped structures of an IgG cell to the deposited rituximab curve (SASBDB SASDMX3).

    Every structure contributes one profile; they are averaged with equal weight (an unweighted ensemble) and
    with the reweighted CV weights when the cell's dump carries them, so the two can be compared.
    """
    from tps_cofolding.evaluation import saxs as sx

    from generate_antibody_campaigns import path_for

    cell_dir = Path(args.cell) if Path(args.cell).is_absolute() else REPO / args.cell
    system, method = cell_dir.parent.name, cell_dir.name
    coords, atoms, steps = iter_dumps(cell_dir, stride=args.stride)
    keep = np.array([e != "H" for e in atoms["element"]])
    el = atoms["element"][keep]
    n_h = sx.polymer_hydrogens(atoms["res_name"][keep], atoms["atom_name"][keep], el,
                               chain_ids=atoms["chain"][keep], cache=REPO / sx.HYDROGEN_TABLE)
    q, i_exp, sigma = sx.read_dat(DATA / "sasbdb/SASDMX3/SASDMX3.dat")
    m = (q >= args.q_min) & (q <= args.q_max)
    q, i_exp, sigma = q[m], i_exp[m], sigma[m]
    hists = [sx.pair_histogram(coords[k][keep], el, hydrogens=n_h) for k in range(len(coords))]
    print(f"{system}/{method}: {len(hists)} structure(s), {int(keep.sum())} heavy atoms, "
          f"q {q.min():.3f}-{q.max():.3f} 1/A", flush=True)
    c1 = np.linspace(0.95, 1.20, 26)
    c2 = np.linspace(0.0, 4.0, 9)
    out: dict[str, Any] = {"cell": str(cell_dir), "system": system, "method": method,
                           "n_structures": len(hists), "rounds": [int(steps.min()), int(steps.max())],
                           "curve": "SASDMX3", "fits": {}}
    out["fits"]["ensemble_unweighted"] = sx.fit_profile(hists, q, i_exp, sigma, c1_grid=c1, c2_grid=c2).summary()
    yaml_path = path_for(system, method)
    cell = load_cell(cell_dir, yaml_path) if yaml_path.is_file() else None
    if cell is not None:
        print("   (reweighted-ensemble fit needs each structure matched to its CV sample; "
              "run the report stage for the CV side)")
    best = min(((sx.fit_profile(h, q, i_exp, sigma, c1_grid=c1, c2_grid=c2), k) for k, h in enumerate(hists)),
               key=lambda t: t[0].chi2)
    out["fits"]["best_single_structure"] = {**best[0].summary(), "index": int(best[1])}
    rgs = np.array([h.rg() for h in hists])
    sas = json.loads((DATA / "sasbdb/SASDMX3/summary.json").read_text())
    out["rg_A"] = {"mean": round(float(rgs.mean()), 2), "min": round(float(rgs.min()), 2),
                   "max": round(float(rgs.max()), 2),
                   "saxs_guinier_rg_A": round(float(sas["guinier_rg"]) * 10.0, 2)}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"saxs_{system}_{method}.json"
    path.write_text(json.dumps(out, indent=1))
    for name, f in out["fits"].items():
        print(f"   {name}: chi2 {f['chi2']} (c1 {f['c1']}, c2 {f['c2']})")
    print(f"   Rg {out['rg_A']['mean']} Å mean, {out['rg_A']['min']}-{out['rg_A']['max']} Å "
          f"(SAXS Guinier {out['rg_A']['saxs_guinier_rg_A']} Å)")
    print(f"wrote {path.relative_to(REPO)}")


# ------------------------------------------------------------------------------------------------------- RMSF
def stage_rmsf(args: argparse.Namespace) -> None:
    """H3 vs VH-framework RMSF over a cell's dumped structures, superposed on the framework Cα."""
    from prep_antibody import PREP_DIR

    cell_dir = Path(args.cell) if Path(args.cell).is_absolute() else REPO / args.cell
    system = cell_dir.parent.name
    rec = json.loads((PREP_DIR / "systems.json").read_text())[system]
    h3, fw = rec["cdr_h3"]["residues"], rec["cdr_h3"]["vh_framework"]
    chain = rec["cdr_h3"]["chains"][0]
    coords, atoms, _ = iter_dumps(cell_dir, stride=args.stride)
    sel = (atoms["atom_name"] == "CA") & (atoms["chain"] == chain)
    rows = np.flatnonzero(sel)
    order = rows[np.argsort(atoms["resseq"][rows])]
    res = atoms["resseq"][order]
    x = coords[:, order, :]
    fw_mask = np.zeros(len(res), bool)
    for lo, hi in fw:
        fw_mask |= (res >= lo) & (res <= hi)
    h3_mask = (res >= h3[0]) & (res <= h3[1])
    if fw_mask.sum() < 3 or h3_mask.sum() < 1:
        raise SystemExit(f"{system}: the framework or CDR-H3 selection is empty on chain {chain}")
    ref = x[0]
    for i in range(len(x)):
        p, q = x[i][fw_mask], ref[fw_mask]
        pc, qc = p.mean(0), q.mean(0)
        u, _, vt = np.linalg.svd((p - pc).T @ (q - qc))
        d = np.sign(np.linalg.det(u @ vt))
        x[i] = (x[i] - pc) @ (u @ np.diag([1, 1, d]) @ vt) + qc
    rmsf = np.sqrt(((x - x.mean(0)) ** 2).sum(-1).mean(0))
    fw_rmsf, h3_rmsf = float(rmsf[fw_mask].mean()), float(rmsf[h3_mask].mean())
    out = {"cell": str(cell_dir), "system": system, "n_frames": int(x.shape[0]), "chain": chain,
           "framework_rmsf_A": round(fw_rmsf, 3), "cdr_h3_rmsf_A": round(h3_rmsf, 3),
           "excess_A": round(h3_rmsf - fw_rmsf, 3), "rigid_h3": bool(h3_rmsf - fw_rmsf <= RMSF_MARGIN_A),
           "per_residue": {str(int(r)): round(float(v), 3) for r, v in zip(res, rmsf)}}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"rmsf_{system}_{cell_dir.name}.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"{system}/{cell_dir.name}: {out['n_frames']} frames, framework RMSF {out['framework_rmsf_A']} Å, "
          f"CDR-H3 {out['cdr_h3_rmsf_A']} Å (excess {out['excess_A']} Å, "
          f"{'rigid' if out['rigid_h3'] else 'flexible'} by the {RMSF_MARGIN_A} Å margin)")
    print(f"wrote {path.relative_to(REPO)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    sub.add_parser("crystal").set_defaults(fn=stage_crystal)
    rep = sub.add_parser("report")
    rep.add_argument("--root", default="outputs/antibody_af3")
    rep.set_defaults(fn=stage_report)
    rm = sub.add_parser("rmsf")
    rm.add_argument("cell")
    rm.add_argument("--stride", type=int, default=1, help="use every Nth dumped structure")
    rm.set_defaults(fn=stage_rmsf)
    sx = sub.add_parser("saxs")
    sx.add_argument("cell")
    sx.add_argument("--stride", type=int, default=1, help="use every Nth dumped structure")
    sx.add_argument("--q-min", type=float, default=0.01)
    sx.add_argument("--q-max", type=float, default=0.25)
    sx.set_defaults(fn=stage_saxs)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()

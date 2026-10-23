#!/usr/bin/env python
"""Structures behind the basins of each target's reweighted FES, for the progress page.

Three stages, each reading the previous one's files under ``--work``:

``select``    basins of the pooled reweighted surface (persistence watershed), the dumped
              structures that fall in each (matched to their CV sample by round, rung and
              walker), one representative and a random subset per basin; writes
              ``selection.json`` and the job list for ``amber_energy.py``.
``render``    PyMOL images of the representatives (default env).
``export3d``  aligned backbone, pocket and ligand coordinates of each basin's representative for the page's
              interactive viewer (``structures3d.json``); assemble puts them in basins.json; the static images stay as the fallback.
``merge3d``   the same data added to an existing basins.json (when only the viewer needs refreshing).
``assemble``  ``basins.json`` for the page: maps, images, reweighted energy samples.

The energies come from ``amber_energy.py`` (``conformix`` env) run on ``jobs.json`` between
``select`` and ``assemble``. Everything is read-only on the run data.

Weights: a dumped structure carries the importance weight of its CV sample (the page's
weights, ``fes2d.load``). Within a basin the weights of one cell are normalised to the
number of that cell's structures, so cells pool in proportion to what they contributed.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import re
import zlib
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from scripts.progress_report import fes2d
from scripts.progress_report.common import BOLTZ_TARGETS, DEFAULT_REPO_ROOT, METHODS, OF3P_TARGETS, load_run_sets

NB = 44
F_MAX = 12.0  # kBT: bins above this do not seed or join a basin
PERSISTENCE = 1.0  # kBT: a minimum shallower than this against its saddle is merged into its neighbour
#: Above RARE_F a minimum rests on a handful of samples, so it must stand twice as far below its saddle.
RARE_F = 6.0
RARE_PERSISTENCE = 1.5
MAX_BASINS = 4
MIN_STRUCTURES = 3
N_ENERGY = 48  # structures scored per basin
SEED = 20261004
#: Earlier output of cells that were restarted with a changed bias setting. The newest round wins, so a
#: restarted cell is read from here until its new run has gone further.
ARCHIVE_ROOTS = (str(Path(__file__).resolve().parents[2] / "outputs/ablation_5x11_af3_barrier250"),)
#: Walker drift: blocks of the post-burn-in rounds, and what counts as "still flowing" between the first and
#: last third (the share of a cell's walkers in a basin changing by more than 5 points and by a quarter).
DRIFT_BLOCKS = 6
DRIFT_ABS = 0.05
DRIFT_REL = 0.25
#: Cα displacement (Å) from the first basin's representative above which a residue is highlighted.
MOVED_A = 2.0
#: A sampled structure is a conformation only if its chain is intact: consecutive Cα separations of a trans
#: peptide are 3.8 Å. Beyond BREAK_A the chain is torn, and a basin of torn chains is not a state of the model.
BREAK_A = 4.6
BREAK_FRAC = 0.02


# ----------------------------------------------------------------------------- basins
def watershed(f: np.ndarray, fmax: float = F_MAX, persistence: float = PERSISTENCE) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Label the bins of a free-energy grid by basin (0 = none); minima shallower than ``persistence`` are merged."""
    nx, ny = f.shape
    label = np.zeros(f.shape, dtype=int)
    parent: dict[int, int] = {}
    birth: dict[int, tuple[float, tuple[int, int]]] = {}

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    order = [(f[i, j], i, j) for i in range(nx) for j in range(ny) if np.isfinite(f[i, j]) and f[i, j] <= fmax]
    order.sort()
    nxt = 0
    for v, i, j in order:
        roots = set()
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                a, b = i + di, j + dj
                if (di or dj) and 0 <= a < nx and 0 <= b < ny and label[a, b]:
                    roots.add(find(label[a, b]))
        if not roots:
            nxt += 1
            parent[nxt] = nxt
            birth[nxt] = (float(v), (i, j))
            label[i, j] = nxt
            continue
        deepest = min(roots, key=lambda r: birth[r][0])
        label[i, j] = deepest
        for r in roots - {deepest}:
            need = persistence if birth[r][0] < RARE_F else max(persistence, RARE_PERSISTENCE)
            if v - birth[r][0] < need:  # r is a dimple on the side of ``deepest``
                parent[r] = deepest
    out = np.zeros_like(label)
    basins = []
    for r in sorted({find(k) for k in parent}, key=lambda r: birth[r][0]):
        mask = np.vectorize(lambda k: k and find(k) == r)(label).astype(bool)
        out[mask] = len(basins) + 1
        basins.append({"fmin": birth[r][0], "argmin": birth[r][1], "n_bins": int(mask.sum())})
    return out, basins


def reference_density(cells: dict[str, dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pooled density on the basin grid: each cell's normalised histogram weighted by its effective sample size.

    The grid spans what the samplers visited, not only where the model's weight is: a rare basin that the
    biased cells flood (cryptic's second one, 7 Å from apo) has saved structures and must be on the map.
    """
    from scipy.ndimage import gaussian_filter

    lo = np.array([min(np.quantile(c["cv"][:, k], 0.005) for c in cells.values()) for k in range(2)])
    hi = np.array([max(np.quantile(c["cv"][:, k], 0.995) for c in cells.values()) for k in range(2)])
    pad = 0.08 * (hi - lo)
    ex, ey = np.linspace(lo[0] - pad[0], hi[0] + pad[0], NB + 1), np.linspace(lo[1] - pad[1], hi[1] + pad[1], NB + 1)
    p = np.zeros((NB, NB))
    tot = 0.0
    for c in cells.values():
        h, _, _ = np.histogram2d(c["cv"][:, 0], c["cv"][:, 1], bins=[ex, ey], weights=c["w"])
        if h.sum() <= 0:
            continue
        ess = c["ess"] * c["n"]
        p += ess * h / h.sum()
        tot += ess
    return gaussian_filter(p / tot, 1.0, mode="constant"), ex, ey


def chain_breaks(coords: np.ndarray, ca: np.ndarray, resseq: np.ndarray) -> np.ndarray:
    """Share of consecutive Cα separations above :data:`BREAK_A`, per frame of ``coords`` ``(F, N, 3)``."""
    keep = np.flatnonzero(np.diff(resseq[ca]) == 1)
    if keep.size == 0:
        return np.zeros(len(coords))
    a, b = ca[keep], ca[keep + 1]
    d = np.linalg.norm(coords[:, a] - coords[:, b], axis=2)
    return (d > BREAK_A).mean(1)


def walker_drift(cells: dict[str, dict[str, Any]], lab: np.ndarray, ex: np.ndarray, ey: np.ndarray, n_basins: int) -> dict[str, Any]:
    """Share of each cell's walkers in each basin, and outside every basin (last column), by block of rounds.

    Unweighted: where the sampler is, not what the model weighs. A share still moving between the first and
    last third of the run means the walkers have not equilibrated under the bias, and the reweighted weight
    of that basin is not yet an estimate. The outside column catches walkers flowing into a region the basin
    map does not resolve (cryptic's 7 Å region, washed out of the pooled surface).
    """
    nb = lab.shape[0]
    out = {}
    for m, c in cells.items():
        x, y = c["cv"][:, 0], c["cv"][:, 1]
        bx, by = np.searchsorted(ex, x) - 1, np.searchsorted(ey, y) - 1
        inside = (bx >= 0) & (bx < nb) & (by >= 0) & (by < nb)
        which = np.zeros(len(x), dtype=int)
        which[inside] = lab[bx[inside], by[inside]]
        rounds = np.unique(c["step"])
        if len(rounds) < 3 * DRIFT_BLOCKS:
            continue
        edges = np.array_split(rounds, DRIFT_BLOCKS)
        series = []
        for e in edges:
            w = which[np.isin(c["step"], e)]
            series.append([float((w == n).mean()) for n in range(1, n_basins + 1)] + [float((w == 0).mean())])
        third = max(1, DRIFT_BLOCKS // 3)
        first, last = np.mean(series[:third], axis=0), np.mean(series[-third:], axis=0)
        moving = [bool(abs(b_ - a_) > DRIFT_ABS and abs(b_ - a_) > DRIFT_REL * max(a_, b_)) for a_, b_ in zip(first, last)]
        out[m] = {"rounds": [int(e[-1]) for e in edges], "share": [[round(v, 4) for v in row] for row in series],
                  "first": [round(float(v), 4) for v in first], "last": [round(float(v), 4) for v in last], "moving": moving}
    return out


def load_cells(repo: Path, roots: list[str], target: str, log=print, estimator: str = "snis",
               normalization: str = "pooled", bias_timing: str | None = None) -> dict[str, dict[str, Any]]:
    """The newest dump of each method across ``roots`` (weights: ``fes2d.load`` under ``estimator`` / ``normalization``)."""
    cells: dict[str, dict[str, Any]] = {}
    for m in METHODS:
        for root in roots:
            cdir = repo / root / target / m
            try:
                got = fes2d.load(cdir, target, m, estimator=estimator, normalization=normalization,
                                 bias_timing=bias_timing)
            except Exception as exc:  # noqa: BLE001
                log(f"  skip {target}/{m}: {type(exc).__name__}: {exc}")
                got = None
            if got is not None and (m not in cells or got["round"] > cells[m]["round"]):
                got["dir"] = cdir
                cells[m] = got
    return cells


def stage_drift(args: argparse.Namespace) -> None:
    """Recompute walker drift on each target's existing basin map, keeping its selected structures."""
    rs = [r for r in load_run_sets() if r.key == args.set][0]
    path = args.work / "selection.json"
    sel = json.loads(path.read_text())
    for t, e in sel.items():
        if args.targets and t not in args.targets:
            continue
        cells = load_cells(args.repo_root, list(rs.ablation_roots) + list(ARCHIVE_ROOTS), t, log=lambda *_: None,
                           estimator=args.estimator, normalization=args.normalization, bias_timing=args.bias_timing)
        nb = int(e["nb"])
        ex, ey = np.linspace(e["x"][0], e["x"][1], nb + 1), np.linspace(e["y"][0], e["y"][1], nb + 1)
        e["drift"] = walker_drift(cells, np.array(e["labels"]), ex, ey, len(e["basins"]))
        flags = {m: [k for k, mv in enumerate(d["moving"]) if mv] for m, d in e["drift"].items()}
        print(f"{t}: " + "; ".join(f"{m} {d['first']} -> {d['last']}" + (f" MOVING {flags[m]}" if flags[m] else "") for m, d in e["drift"].items()), flush=True)
    path.write_text(json.dumps(sel))


# ----------------------------------------------------------------------------- structures
@lru_cache(maxsize=64)
def _ca_index(npz: Path) -> tuple[np.ndarray, np.ndarray]:
    """``(ca_rows, residue numbers)`` of a dump, from the mmCIF written beside it."""
    import gemmi

    cif = sorted(npz.parent.glob("r*_w*.cif"))[0]
    st = gemmi.read_structure(str(cif))
    rows = [(res.seqid.num, a.name, res.name) for ch in st[0] for res in ch for a in res]
    ca = np.array([i for i, (_n, a, r) in enumerate(rows) if a == "CA" and r in PROTEIN_RES], dtype=int)
    return ca, np.array([rows[i][0] for i in range(len(rows))], dtype=int)


PROTEIN_RES = frozenset("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split())


#: Dumps rebuilt from each live cell's state.pt after the 12 Oct checkpoint prune removed the originals
#: (<REGENERATED>/<target>/<method>/checkpoints/step_N/structures/, same layout and walker keys as the originals).
REGENERATED = Path(__file__).resolve().parents[2] / "outputs/analysis/basin_structures/regenerated"


def dumped_structures(cell_dir: Path) -> list[Path]:
    out = []
    for d in sorted((cell_dir / "checkpoints").glob("step_*/structures/all_walkers.npz")):
        if re.fullmatch(r"step_\d+", d.parent.parent.name):
            out.append(d)
    # regenerated dumps stand in for pruned steps of a live cell (never for an archived one, whose own dumps are intact)
    if not any(str(a) in str(cell_dir.resolve()) for a in ARCHIVE_ROOTS):
        have = {d.parent.parent.name for d in out}
        regen = REGENERATED / cell_dir.parent.name / cell_dir.name / "checkpoints"
        for d in sorted(regen.glob("step_*/structures/all_walkers.npz")):
            if re.fullmatch(r"step_\d+", d.parent.parent.name) and d.parent.parent.name not in have:
                out.append(d)
        out.sort(key=lambda p: p.parent.parent.name)
    return out


def select_target(repo: Path, roots: list[str], target: str, rng: np.random.Generator, log=print, estimator: str = "snis",
                  normalization: str = "pooled", bias_timing: str | None = None) -> dict[str, Any] | None:
    cells: dict[str, dict[str, Any]] = {}
    for m in METHODS:
        for root in roots:
            cdir = repo / root / target / m
            try:
                got = fes2d.load(cdir, target, m, estimator=estimator, normalization=normalization,
                                 bias_timing=bias_timing)
            except Exception as exc:  # noqa: BLE001
                log(f"  skip {target}/{m}: {type(exc).__name__}: {exc}")
                got = None
            if got is not None and (m not in cells or got["round"] > cells[m]["round"]):
                got["dir"] = cdir
                cells[m] = got
    if not cells:
        return None
    p, ex, ey = reference_density(cells)
    with np.errstate(divide="ignore"):
        f = -np.log(p / p.max())
    labels, basins = watershed(f)
    for k, b in enumerate(basins, 1):
        b["pop"] = float(p[labels == k].sum() / p.sum())
    keep = sorted(range(len(basins)), key=lambda k: -basins[k]["pop"])

    # dumped structures -> basin
    cand: dict[int, list[dict[str, Any]]] = {k: [] for k in range(len(basins))}
    n_dumped = 0
    n_torn = 0
    for m, c in cells.items():
        key = {(int(s), int(r), int(w)): i for i, (s, r, w) in enumerate(zip(c["step"], c["rep"], c["walker"])) if s % 250 == 0}
        for npz in dumped_structures(c["dir"]):
            z = np.load(npz)
            torn = chain_breaks(z["coords"], *_ca_index(npz)) > BREAK_FRAC
            for row, (s, r, w) in enumerate(zip(z["mc_step"], z["replica_idx"], z["walker_idx"])):
                if torn[row]:
                    n_torn += 1
                    continue
                i = key.get((int(s), int(r), int(w)))
                if i is None:  # burn-in, a tempered rung, or a non-finite CV
                    continue
                n_dumped += 1
                cv = c["cv"][i]
                bx, by = np.searchsorted(ex, cv[0]) - 1, np.searchsorted(ey, cv[1]) - 1
                if not (0 <= bx < NB and 0 <= by < NB) or not labels[bx, by]:
                    continue
                cif = npz.parent / f"r{int(r):03d}_w{int(w):03d}.cif"
                cand[labels[bx, by] - 1].append({
                    "id": f"{target}|{m}|{int(s)}|{int(r)}|{int(w)}", "method": m, "step": int(s), "npz": str(npz), "row": row,
                    "cif": str(cif), "cv": [float(cv[0]), float(cv[1])], "w": float(c["w"][i]),
                })
    out_basins = []
    for k in keep:
        b, cs = basins[k], cand[k]
        if len(cs) < MIN_STRUCTURES or len(out_basins) >= MAX_BASINS:
            continue
        i0, j0 = b["argmin"]
        centre = np.array([0.5 * (ex[i0] + ex[i0 + 1]), 0.5 * (ey[j0] + ey[j0 + 1])])
        scale = np.array([ex[-1] - ex[0], ey[-1] - ey[0]])
        dist = np.array([np.linalg.norm((np.array(s["cv"]) - centre) / scale) for s in cs])
        # the representative: the dumped structure nearest the basin minimum, an unbiased sample when there is one
        iid = np.array([s["method"] == "iid" for s in cs])
        pool = np.where(iid)[0] if iid.any() and dist[iid].min() < 2.0 / NB * 2 else np.arange(len(cs))
        rep = cs[int(pool[np.argmin(dist[pool])])]
        pick = rng.choice(len(cs), size=min(N_ENERGY, len(cs)), replace=False)
        members = [cs[int(i)] for i in sorted(pick)]
        if rep["id"] not in {s["id"] for s in members}:
            members.append(rep)
        # per-cell normalisation of the weights inside the basin
        for m in {s["method"] for s in members}:
            ms = [s for s in members if s["method"] == m]
            tot = sum(s["w"] for s in ms)
            for s in ms:
                s["wn"] = s["w"] * len(ms) / tot if tot > 0 else 1.0
        counts = {m: sum(1 for s in cs if s["method"] == m) for m in METHODS if any(s["method"] == m for s in cs)}
        out_basins.append({
            "label": k + 1, "pop": b["pop"], "fmin": b["fmin"], "centre": [float(centre[0]), float(centre[1])],
            "n_structures": len(cs), "by_method": counts, "rep": rep, "members": members,
        })
        log(f"  basin {len(out_basins)}: pop {b['pop']:.4f} Fmin {b['fmin']:.2f} centre {centre.round(3)} structures {len(cs)} {counts} rep {rep['id']}")
    if not out_basins:
        return None
    remap = {b["label"]: n for n, b in enumerate(out_basins, 1)}
    lab = np.vectorize(lambda v: remap.get(int(v), 0))(labels)
    drift = walker_drift(cells, lab, ex, ey, len(out_basins))
    any_cell = next(iter(cells.values()))
    return {
        "cv_x": any_cell["cv_x"], "cv_y": any_cell["cv_y"], "x": [float(ex[0]), float(ex[-1])], "y": [float(ey[0]), float(ey[-1])], "nb": NB,
        "f": [[None if not np.isfinite(v) or v > 14 else round(float(v), 2) for v in row] for row in f],
        "labels": lab.tolist(), "basins": out_basins, "n_dumped": n_dumped, "n_torn": n_torn, "drift": drift,
        "archived": sorted(m for m, c in cells.items() if any(a in str(c["dir"]) for a in ARCHIVE_ROOTS)),
        "cells": {m: {"round": c["round"], "ess": round(c["ess"] * c["n"], 1)} for m, c in cells.items()},
    }


def stage_select(args: argparse.Namespace) -> None:
    rs = [r for r in load_run_sets() if r.key == args.set][0]
    sel: dict[str, Any] = {}
    sel_path = args.work / "selection.json"
    if args.targets and sel_path.is_file():
        sel = {t: v for t, v in json.loads(sel_path.read_text()).items() if t not in args.targets}
    for t in args.targets or (BOLTZ_TARGETS + OF3P_TARGETS):
        print(f"== {t}", flush=True)
        rng = np.random.default_rng([SEED, zlib.crc32(t.encode())])
        got = select_target(args.repo_root, list(rs.ablation_roots) + list(ARCHIVE_ROOTS), t, rng,
                            estimator=args.estimator, normalization=args.normalization, bias_timing=args.bias_timing)
        if got is None:
            print("  no surface or no dumped structure in a basin")
            continue
        sel[t] = got
    jobs = [{"id": s["id"], "npz": s["npz"], "row": s["row"], "cif": s["cif"]} for got in sel.values() for b in got["basins"] for s in b["members"]]
    args.work.mkdir(parents=True, exist_ok=True)
    (args.work / "selection.json").write_text(json.dumps(sel))
    (args.work / "jobs.json").write_text(json.dumps(jobs))
    print(f"wrote {args.work}/selection.json ({len(sel)} targets) and jobs.json ({len(jobs)} structures)")


# ----------------------------------------------------------------------------- render
BASIN_COLORS = ["0x2a78d6", "0xeb6834", "0x1baf7a", "0xeda100"]  # the page's --b1..--b4 (light)


def _segments(idx: list[int]) -> str:
    """Residue numbers as ranges: [3,4,5,9] -> '3–5, 9'."""
    out, start, prev = [], None, None
    for i in sorted(idx):
        if start is None:
            start = prev = i
        elif i == prev + 1:
            prev = i
        else:
            out.append(f"{start}–{prev}" if prev > start else f"{start}")
            start = prev = i
    if start is not None:
        out.append(f"{start}–{prev}" if prev > start else f"{start}")
    return ", ".join(out)


def stage_render(args: argparse.Namespace) -> None:
    import pymol
    from PIL import Image
    from pymol import cmd

    pymol.finish_launching(["pymol", "-cq"])

    sel = json.loads((args.work / "selection.json").read_text())
    img_dir = args.work / "images"
    img_dir.mkdir(exist_ok=True)
    geo: dict[str, Any] = {}
    for t, e in sel.items():
        if args.targets and t not in args.targets:
            continue
        print(f"== {t}", flush=True)
        if True:
            cmd.reinitialize()
            cmd.set("ray_opaque_background", 1)
            cmd.bg_color("white")
            cmd.set("cartoon_transparency", 0.0)
            cmd.set("antialias", 2)
            cmd.set("ray_shadows", 0)
            cmd.set("specular", 0.2)
            names = []
            for n, b in enumerate(e["basins"], 1):
                cmd.load(b["rep"]["cif"], f"b{n}")
                names.append(f"b{n}")
            has_lig = cmd.count_atoms("b1 and not polymer") > 0
            cmd.orient("b1 and polymer")
            view = cmd.get_view()
            ca1 = {int(a.resi): np.array(a.coord) for a in cmd.get_model("b1 and name CA and polymer").atom}
            geo[t] = {"basins": [], "has_ligand": bool(has_lig)}
            for n, name in enumerate(names, 1):
                info: dict[str, Any] = {}
                if n > 1:
                    # outlier-rejecting superposition: the fit settles on the part that does not move
                    fit = cmd.super(f"{name} and name CA and polymer", "b1 and name CA and polymer", cycles=8)
                    info["core_rmsd"] = round(float(fit[0]), 2)
                    info["core_atoms"] = int(fit[1])
                    ca = {int(a.resi): np.array(a.coord) for a in cmd.get_model(f"{name} and name CA and polymer").atom}
                    disp = {r: float(np.linalg.norm(ca[r] - ca1[r])) for r in ca if r in ca1}
                    moved = [r for r, d in disp.items() if d > MOVED_A]
                    info["moved"] = _segments(moved)
                    info["n_moved"] = len(moved)
                    info["max_disp"] = round(max(disp.values()), 1)
                    info["all_ca_rmsd"] = round(float(np.sqrt(np.mean(np.square(list(disp.values()))))), 2)
                    if has_lig:
                        l1 = np.array([a.coord for a in cmd.get_model("b1 and not polymer and not elem H").atom])
                        l2 = np.array([a.coord for a in cmd.get_model(f"{name} and not polymer and not elem H").atom])
                        if l1.shape == l2.shape:
                            info["ligand_rmsd"] = round(float(np.sqrt(((l1 - l2) ** 2).sum(1).mean())), 2)
                geo[t]["basins"].append(info)
            for n, name in enumerate(names, 1):
                col = f"bc{n}"
                cmd.set_color(col, [int(BASIN_COLORS[n - 1][i:i + 2], 16) / 255 for i in (2, 4, 6)])
                cmd.hide("everything")
                cmd.show("cartoon", f"{name} and polymer")
                cmd.color("grey80", f"{name} and polymer")
                if n > 1:
                    moved = geo[t]["basins"][n - 1].get("moved", "")
                    if moved:
                        cmd.color(col, f"{name} and polymer and resi {moved.replace('–', '-').replace(', ', '+')}")
                    cmd.show("cartoon", "b1 and polymer")
                    cmd.set("cartoon_transparency", 0.75, "b1")
                    cmd.color("grey50", "b1 and polymer")
                else:
                    cmd.set("cartoon_transparency", 0.0, "b1")
                    cmd.color(col, f"{name} and polymer")
                if has_lig:
                    cmd.show("sticks", f"{name} and not polymer")
                    cmd.color("grey20", f"{name} and not polymer and elem C")
                    cmd.util.cnc(f"{name} and not polymer")
                cmd.set_view(view)
                png = img_dir / f"{t}_b{n}.png"
                cmd.png(str(png), width=720, height=540, dpi=150, ray=1)
                Image.open(png).convert("RGB").save(img_dir / f"{t}_b{n}.jpg", quality=82)
                if has_lig:
                    cmd.hide("everything")
                    cmd.set("cartoon_transparency", 0.6, name)
                    cmd.show("cartoon", f"{name} and polymer")
                    cmd.color("grey80", f"{name} and polymer")
                    pocket = f"byres ({name} and polymer within 4.5 of ({name} and not polymer))"
                    cmd.show("sticks", f"({pocket}) and not name N+C+O")
                    cmd.color(col, f"({pocket}) and elem C")
                    cmd.show("sticks", f"{name} and not polymer")
                    cmd.color("grey20", f"{name} and not polymer and elem C")
                    cmd.util.cnc(f"{name} and not polymer")
                    if n > 1:  # where the ligand sits in basin 1, same protein frame
                        cmd.show("lines", "b1 and not polymer")
                        cmd.color("grey50", "b1 and not polymer")
                    cmd.orient(f"{name} and not polymer")
                    cmd.zoom(f"{name} and not polymer", 7)
                    png = img_dir / f"{t}_b{n}_pocket.png"
                    cmd.png(str(png), width=720, height=540, dpi=150, ray=1)
                    Image.open(png).convert("RGB").save(img_dir / f"{t}_b{n}_pocket.jpg", quality=82)
                    geo[t]["basins"][n - 1]["pocket_residues"] = sorted(
                        {f"{a.resn}{a.resi}" for a in cmd.get_model(f"({pocket}) and name CA").atom}, key=lambda s: int(s[3:]))
                    cmd.set("cartoon_transparency", 0.0, name)
                print(f"  basin {n}: {geo[t]['basins'][n - 1]}", flush=True)
    old = json.loads((args.work / "geometry.json").read_text()) if (args.work / "geometry.json").is_file() else {}
    old.update(geo)
    (args.work / "geometry.json").write_text(json.dumps(old))



# ----------------------------------------------------------------------------- interactive viewer data
BB_ATOMS = ("N", "CA", "C", "O")
POCKET_A = 4.5
QUANT = 100.0  # coordinates are stored as int16 hundredths of an Å
NODATA = -32768


def _read_basin_structure(cif: str) -> dict[str, Any]:
    """Backbone, pocket-candidate side chains and ligand heavy atoms of one saved structure (Å, file frame)."""
    import gemmi

    st = gemmi.read_structure(cif)
    res_meta: list[tuple[int, str, str]] = []
    atoms: list[dict[str, tuple[float, str, np.ndarray]]] = []
    lig: list[tuple[str, str, str, np.ndarray]] = []
    for ch in st[0]:
        for r in ch:
            if r.name in PROTEIN_RES:
                res_meta.append((int(r.seqid.num), r.name, ch.name))
                atoms.append({a.name: (0.0, a.element.name, np.array([a.pos.x, a.pos.y, a.pos.z])) for a in r if a.element.name != "H"})
            elif r.name not in ("HOH", "WAT"):
                for a in r:
                    if a.element.name != "H":
                        lig.append((r.name, a.name, a.element.name, np.array([a.pos.x, a.pos.y, a.pos.z])))
    bb = np.full((len(atoms), 4, 3), np.nan)
    for i, d in enumerate(atoms):
        for k, n in enumerate(BB_ATOMS):
            if n in d:
                bb[i, k] = d[n][2]
    return {"res": res_meta, "atoms": atoms, "bb": bb, "lig": lig}


def _kabsch(mob: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mc, rc = mob.mean(0), ref.mean(0)
    u, _, vt = np.linalg.svd((mob - mc).T @ (ref - rc))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return rot, rc - rot @ mc


def superpose_outlier_rejecting(mob: np.ndarray, ref: np.ndarray, cycles: int = 8, cutoff: float = 2.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotation and translation of ``mob`` onto ``ref`` that settle on the part that does not move (atoms farther than cutoff x RMS are dropped each cycle)."""
    keep = np.isfinite(mob).all(1) & np.isfinite(ref).all(1)
    rot, tr = _kabsch(mob[keep], ref[keep])
    for _ in range(cycles):
        d = np.linalg.norm(mob @ rot.T + tr - ref, axis=1)
        rms = float(np.sqrt(np.mean(d[keep] ** 2)))
        new = keep & (d < max(cutoff * rms, 1e-6))
        if new.sum() < 3 or (new == keep).all():
            break
        keep = new
        rot, tr = _kabsch(mob[keep], ref[keep])
    return rot, tr, keep


def _expand_segments(text: str) -> list[int]:
    """'98–100, 113' -> [98, 99, 100, 113]."""
    out: list[int] = []
    for part in (text or "").replace("–", "-").split(","):
        part = part.strip()
        if not part:
            continue
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def export_target_3d(e: dict[str, Any], geo_t: dict[str, Any] | None) -> dict[str, Any] | None:
    """Aligned, centred, int16-quantised coordinates of every basin's representative, for the page's 3-D viewer."""
    import base64

    structs = []
    for b in e["basins"]:
        cif = b["rep"]["cif"]
        if not Path(cif).is_file():
            return None
        structs.append(_read_basin_structure(cif))
    ref = structs[0]
    n_res = len(ref["res"])
    if any(len(s["res"]) != n_res for s in structs):
        return None
    ca_ref = ref["bb"][:, 1, :]
    centre = np.nanmean(ca_ref, axis=0)
    basins = []
    for n, s in enumerate(structs):
        rot = np.eye(3)
        tr = np.zeros(3)
        if n > 0:
            rot, tr, _ = superpose_outlier_rejecting(s["bb"][:, 1, :], ca_ref)

        def put(x: np.ndarray) -> np.ndarray:
            return (x @ rot.T + tr) - centre

        bb = put(s["bb"].reshape(-1, 3)).reshape(-1, 4, 3)
        q = np.where(np.isfinite(bb), np.rint(bb * QUANT), NODATA).astype(np.int16)
        lig = [(rn, an, el, put(xyz)) for rn, an, el, xyz in s["lig"]]
        lig_xyz = np.array([x for *_, x in lig]) if lig else np.zeros((0, 3))
        pocket = []
        pocket_idx: list[int] = []
        if len(lig_xyz):
            for i, d in enumerate(s["atoms"]):
                xyz = put(np.array([v[2] for v in d.values()]))
                if (np.linalg.norm(xyz[:, None, :] - lig_xyz[None, :, :], axis=2) < POCKET_A).any():
                    pocket_idx.append(i)
                    for (an, v), x in zip(d.items(), xyz):
                        if an not in BB_ATOMS:
                            pocket.append([i, an, v[1], round(float(x[0]), 2), round(float(x[1]), 2), round(float(x[2]), 2)])
        basins.append({
            "bb": base64.b64encode(q.astype("<i2").tobytes()).decode(),
            "pocket": pocket,
            "pocket_res": pocket_idx,
            "lig": [[rn, an, el, round(float(x[0]), 2), round(float(x[1]), 2), round(float(x[2]), 2)] for rn, an, el, x in lig],
        })
    resnum_to_idx = {}
    for i, (num, _name, ch) in enumerate(ref["res"]):
        resnum_to_idx.setdefault(num, []).append(i)
    moved = []
    for n in range(len(structs)):
        txt = ((geo_t or {}).get("basins") or [{}] * len(structs))[n].get("moved", "") if geo_t else ""
        idx = sorted({i for num in _expand_segments(txt) for i in resnum_to_idx.get(num, [])})
        moved.append(idx)
    return {"res": [[num, name, ch] for num, name, ch in ref["res"]], "basins": basins, "moved": moved, "has_ligand": bool(ref["lig"])}


def stage_merge3d(args: argparse.Namespace) -> None:
    """Add structures3d.json to an existing basins.json (backup kept), for targets whose basins match; the static renders stay as the viewer's fallback."""
    path = args.work / "basins.json"
    page = json.loads(path.read_text())
    s3d = json.loads((args.work / "structures3d.json").read_text())
    backup = args.work / "basins_before3d.json"
    if not backup.is_file():
        backup.write_text(path.read_text())
    for t, v3 in s3d.items():
        e = page["targets"].get(t)
        if e is None or len(e["basins"]) != len(v3["basins"]):
            print(f"  {t}: basins differ from the page ({len(v3['basins'])} vs {len(e['basins']) if e else 'none'}), kept the images")
            continue
        e["viewer"] = v3
        if args.drop_images:
            for b in e["basins"]:
                b["img"] = {}
        print(f"  {t}: viewer added")
    buf = json.dumps(page, separators=(",", ":"))
    path.write_text(buf)
    print(f"wrote {path} ({len(buf) / 1e6:.2f} MB)")


def stage_export3d(args: argparse.Namespace) -> None:
    sel = json.loads((args.selection or args.work / "selection.json").read_text())
    geo = json.loads((args.geometry or args.work / "geometry.json").read_text()) if (args.geometry or (args.work / "geometry.json").is_file()) else {}
    out: dict[str, Any] = {}
    for t, e in sel.items():
        if args.targets and t not in args.targets:
            continue
        got = export_target_3d(e, geo.get(t))
        if got is None:
            print(f"  {t}: structure files missing, no 3-D data")
            continue
        out[t] = got
        nb = sum(len(b["bb"]) + len(json.dumps(b["pocket"])) + len(json.dumps(b["lig"])) for b in got["basins"])
        print(f"  {t}: {len(got['basins'])} basins, {len(got['res'])} residues, {nb / 1e3:.0f} kB")
    path = args.work / "structures3d.json"
    path.write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {path} ({path.stat().st_size / 1e6:.2f} MB, {len(out)} targets)")


# ----------------------------------------------------------------------------- assemble
def stage_assemble(args: argparse.Namespace) -> None:
    sel = json.loads((args.work / "selection.json").read_text())
    order = list(BOLTZ_TARGETS + OF3P_TARGETS)  # the page's order, whatever order targets were selected in
    sel = dict(sorted(sel.items(), key=lambda kv: order.index(kv[0]) if kv[0] in order else len(order)))
    geo = json.loads((args.work / "geometry.json").read_text()) if (args.work / "geometry.json").is_file() else {}
    energy = {r["id"]: r for r in json.loads((args.work / "energy.json").read_text())} if (args.work / "energy.json").is_file() else {}
    notes = json.loads(args.notes.read_text()) if args.notes and args.notes.is_file() else {}
    s3d_path = args.work / "structures3d.json"
    s3d = json.loads(s3d_path.read_text()) if s3d_path.is_file() else {}
    out: dict[str, Any] = {"targets": {}, "moved_A": MOVED_A, "n_energy": N_ENERGY}
    for t, e in sel.items():
        tb = []
        for n, b in enumerate(e["basins"], 1):
            g = (geo.get(t) or {}).get("basins", [{}] * n)[n - 1] if t in geo else {}
            imgs = {}
            for tag in ("", "_pocket"):
                p = args.work / "images" / f"{t}_b{n}{tag}.jpg"
                if p.is_file():
                    imgs["pocket" if tag else "full"] = "data:image/jpeg;base64," + base64.b64encode(p.read_bytes()).decode()
            rows = []
            for s in b["members"]:
                r = energy.get(s["id"])
                if not r or not r.get("ok"):
                    continue
                nres = r["n_res"]
                rows.append({
                    "w": round(s.get("wn", 1.0), 4), "m": s["method"],
                    "lj": round(r["lj_repulsive"] / nres, 2), "clash": r["n_clash_atoms"],
                    "strain": round((r["bond"] + r["angle"]) / nres, 2), "tors": round(r["torsion"] / nres, 2),
                    "ldist": None if "lig_min_dist" not in r else round(r["lig_min_dist"], 2),
                    "lclash": r.get("lig_clashes"), "worst": [w[0] for w in r.get("worst_residues", [])[:2]],
                    "llj": None if "lig_lj" not in r else round(r["lig_lj"], 1),
                    "lcoul": None if "lig_coulomb" not in r else round(r["lig_coulomb"], 1),
                    "lstrain": None if "lig_strain" not in r else round(r["lig_strain"], 1),
                })
            worst: dict[str, float] = {}
            wsum = sum(r["w"] for r in rows) or 1.0
            for r in rows:
                for name in r["worst"]:
                    worst[name] = worst.get(name, 0.0) + r["w"] / wsum
            tb.append({
                "pop": b["pop"], "fmin": round(b["fmin"], 2), "centre": b["centre"], "n_structures": b["n_structures"],
                "by_method": b["by_method"], "rep": {k: b["rep"][k] for k in ("method", "step", "cv")}, "geo": g, "img": imgs,
                "energy": [{k: v for k, v in r.items() if k != "worst"} for r in rows],
                "hot": sorted(([k, round(v, 2)] for k, v in worst.items() if v >= 0.25), key=lambda kv: -kv[1])[:6],
            })
        out["targets"][t] = {
            **{k: e[k] for k in ("cv_x", "cv_y", "x", "y", "nb", "f", "labels", "cells", "n_dumped")},
            "drift": e.get("drift", {}), "archived": e.get("archived", []),
            "has_ligand": bool((geo.get(t) or {}).get("has_ligand")), "basins": tb, "note": notes.get(t, ""),
        }
        v3 = s3d.get(t)
        if v3 and len(v3["basins"]) == len(tb):
            # the interactive viewer replaces the static renders on the page; they stay in the data as its fallback
            out["targets"][t]["viewer"] = v3
    buf = io.StringIO()
    json.dump(out, buf, separators=(",", ":"))
    (args.work / "basins.json").write_text(buf.getvalue())
    print(f"wrote {args.work}/basins.json ({len(buf.getvalue()) / 1e6:.1f} MB, {len(out['targets'])} targets)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["select", "render", "drift", "export3d", "merge3d", "assemble"])
    ap.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    ap.add_argument("--work", type=Path, default=Path("outputs/analysis/basin_structures"))
    ap.add_argument("--set", default="af3", help="run-set key whose cells are read")
    ap.add_argument("--targets", nargs="*", default=None)
    ap.add_argument("--notes", type=Path, default=Path(__file__).with_name("basin_notes.json"))
    ap.add_argument("--drop-images", action="store_true", help="merge3d: drop the static renders of targets that got a viewer (keeps the page under its size limit)")
    ap.add_argument("--selection", type=Path, default=None, help="export3d: selection file other than <work>/selection.json")
    ap.add_argument("--geometry", type=Path, default=None, help="export3d: geometry file other than <work>/geometry.json")
    from scripts.progress_report.mbar_weights import add_estimator_args

    add_estimator_args(ap)  # select / drift: the sample weights behind the maps
    args = ap.parse_args()
    {"select": stage_select, "render": stage_render, "drift": stage_drift, "export3d": stage_export3d, "merge3d": stage_merge3d, "assemble": stage_assemble}[args.stage](args)


if __name__ == "__main__":
    main()

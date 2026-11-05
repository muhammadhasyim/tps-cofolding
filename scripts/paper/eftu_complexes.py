#!/usr/bin/env python
"""EF-Tu across molecular contexts: the case-study workflow (states, strings, transition states, structures in path
order, AMARO energy along the path) on several CV planes of each of the five switch-study inputs.

Inputs (``eftu_switch_af3``): protein alone (``apo``), GDP/Mg2+ (``gdp``), GppNHp/Mg2+ (``gnp``), GppNHp/Mg2+ with
Phe-tRNA (``ternary``) and GDP/Mg2+ with aurodox (``aurodox``); five sampling methods each. The composite cells of
apo, gnp, gdp and aurodox finished on CloudRift and are read from their verified final backups.

Stages (outputs under ``outputs/analysis/eftu_complexes_20261030``):

``snapshot``  pin every cell: hard links of its newest checkpoint's small files (CV dump, journals, manifests; not
              ``state.pt``) and, for OPES cells, the live bank exported from ``state.pt``; writes ``manifest.json`` in
              the ``TPS_FES_SNAPSHOT`` format, so later stages read exactly these checkpoints while sampling goes on.
``cache``     each cell's kept replica-0 rows with the paper's weights (``experiment_ensembles.load_cell``: uniform
              for i.i.d., epoch MBAR for OPES, the untempered replica for ladders, campaign burn-in), all stored CVs
              converted to Angstrom, as ``cells/{cond}__{method}.npz``.
``planes``    one analysis target per (input, plane): ``cells/{cond}-{plane}__{method}.npz`` with the plane's two CVs.

    PYTHONPATH=src:. python -m scripts.paper.eftu_complexes snapshot
    PYTHONPATH=src:. python -m scripts.paper.eftu_complexes cache --conds ternary --methods iid
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs/analysis/eftu_complexes_20261030"
SNAP = OUT / "snapshot"
VALID = OUT / "valid"
TORCH = REPO / "outputs/eftu_switch_af3"
CLOUD = REPO / "outputs/cloudrift/analysis_cells"
CONDS = ("apo", "gdp", "gnp", "ternary", "aurodox")
METHODS = ("iid", "opes_metad", "opes_explore", "composite_metad", "composite_explore")

#: Stored CVs: name in the dump -> (name in the caches, factor to Angstrom). Every rmsd_to_* of the switch study is in
#: nm; the crystal-pose and tRNA RMSDs are in Angstrom.
CV_A = {
    "rmsd_to_gtp_form": ("dom_1exm", 10.0),      # domain I (res 1-210) after aligning II-III (211-403), to 1EXM
    "rmsd_to_gdp_form": ("dom_1tui", 10.0),      # the same, to the open GDP form 1TUI
    "rmsd_to_gtp_switch1": ("sw1_1exm", 10.0),   # switch I (45-61) after aligning domain I, to 1EXM
    "rmsd_to_gdp_switch1": ("sw1_1tui", 10.0),   # the same, to 1TUI
    "rmsd_to_apo": ("pocket_1exm", 10.0),        # cryptic-pocket residues after aligning 6-198, to the compact form
    "rmsd_to_holo": ("pocket_holo", 10.0),       # the same pocket, to the holo reference
    "trna_rmsd_xtal": ("trna_1ttt", 1.0),        # tRNA phosphorus atoms after protein alignment, to 1TTT
    "acceptor_rmsd_xtal": ("acceptor_1ttt", 1.0),  # acceptor end + esterified Phe, to 1TTT
    "ligand_rmsd_gnp_xtal": ("lig_gnp", 1.0),
    "ligand_rmsd_gdp_xtal": ("lig_gdp", 1.0),
    "ligand_rmsd_mau_xtal": ("lig_mau", 1.0),
}
LABEL = {
    "dom_1exm": "domain I, RMSD to compact 1EXM (Å)", "dom_1tui": "domain I, RMSD to open 1TUI (Å)",
    "sw1_1exm": "switch I, RMSD to 1EXM (Å)", "sw1_1tui": "switch I, RMSD to 1TUI (Å)",
    "pocket_1exm": "pocket RMSD to 1EXM (Å)", "pocket_holo": "pocket RMSD to holo (Å)",
    "trna_1ttt": "tRNA P RMSD to 1TTT (Å)", "acceptor_1ttt": "acceptor end, RMSD to 1TTT (Å)",
    "lig_gnp": "GppNHp RMSD to 1EXM pose (Å)", "lig_gdp": "GDP RMSD to crystal pose (Å)",
    "lig_mau": "aurodox RMSD to 1HA3 pose (Å)",
}
#: The planes of each input: (short name, x CV, y CV). ``swing`` is the biased plane of every cell; the others are
#: projections of the same reweighted ensembles (the bias did not act on them directly). The nucleotide pose RMSDs
#: (lig_gdp, lig_gnp) are recomputed (``NUCLEOTIDE``) with every atom ordering (the stored CV split one pose into
#: bands) and a superposition site without switch I (the stored site holds residues 45, 59 and 60, so a displaced
#: switch dragged the fit and gave GppNHp an apparent 3 A shift). The nucleotide then keeps its crystal pose in every
#: state of every input, so no plane uses it.
PLANES = {
    "apo": [("swing", "dom_1tui", "dom_1exm"), ("switch", "sw1_1tui", "sw1_1exm"),
            ("couple", "dom_1exm", "sw1_1exm"), ("pocket", "pocket_1exm", "pocket_holo")],
    "gdp": [("swing", "dom_1tui", "dom_1exm"), ("switch", "sw1_1tui", "sw1_1exm"),
            ("couple", "dom_1exm", "sw1_1exm"), ("pocket", "pocket_1exm", "pocket_holo")],
    "gnp": [("swing", "dom_1tui", "dom_1exm"), ("switch", "sw1_1tui", "sw1_1exm"),
            ("couple", "dom_1exm", "sw1_1exm"), ("pocket", "pocket_1exm", "pocket_holo")],
    "ternary": [("swing", "dom_1tui", "dom_1exm"), ("switch", "sw1_1tui", "sw1_1exm"),
                ("couple", "dom_1exm", "sw1_1exm"), ("trna", "dom_1exm", "trna_1ttt"),
                ("acceptor", "trna_1ttt", "acceptor_1ttt")],
    "aurodox": [("swing", "dom_1tui", "dom_1exm"), ("switch", "sw1_1tui", "sw1_1exm"),
                ("couple", "dom_1exm", "sw1_1exm"), ("antibiotic", "pocket_holo", "lig_mau")],
}


def log(msg: str) -> None:
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def cell_path(cond: str, method: str) -> Path:
    """The cell to read: the CloudRift final backup where one exists (the finished composites), else the Torch run."""
    cloud = CLOUD / f"eftu_{cond}" / method
    if cloud.exists():
        return cloud.resolve()
    return (TORCH / f"eftu_{cond}" / method).resolve()


# ---------------------------------------------------------------------------------------------------- snapshot
def snapshot(conds, methods) -> None:
    from scripts.plot_shoot_edm_four_fes import newest_cv_dump

    man_path = OUT / "manifest.json"
    man = json.loads(man_path.read_text()) if man_path.is_file() else {"cells": {}}
    man.setdefault("cutoff", time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    for c in conds:
        for m in methods:
            cell = cell_path(c, m)
            key = str(cell)
            if key in man["cells"]:
                log(f"have {c}/{m} (round {man['cells'][key]['dump_step']})")
                continue
            step, dump = newest_cv_dump(cell)
            ck = dump.parent
            dst = SNAP / f"eftu_{c}" / m / "checkpoints" / ck.name
            for src in ck.rglob("*"):
                if src.is_dir() or src.name == "state.pt":
                    continue
                d = dst / src.relative_to(ck)
                d.parent.mkdir(parents=True, exist_ok=True)
                if not d.exists():
                    os.link(src, d)
            if m.startswith("opes") and not (dst / "live_opes_bank.json").is_file():
                from tps_cofolding.evaluation.tps.epoch_mbar import live_bank_from_state_pt

                t0 = time.time()
                live_bank_from_state_pt(ck / "rank_000" / "state.pt").save_state(dst / "live_opes_bank.json")
                log(f"exported the live OPES bank of {c}/{m} ({time.time() - t0:.0f} s)")
            man["cells"][key] = {"target": f"eftu_{c}", "method": m, "cell": key, "dump_step": int(step),
                                 "snapshot_dump": str(dst / dump.name), "source_checkpoint": str(ck),
                                 "terminal": str(cell / "tps_terminal_ensemble.npz")}
            man_path.write_text(json.dumps(man, indent=1))
            log(f"pinned {c}/{m}: round {step} from {ck}")


def use_snapshot() -> None:
    os.environ["TPS_FES_SNAPSHOT"] = str(OUT / "manifest.json")


# ---------------------------------------------------------------------------------------------------- cache
def selection_stub() -> Path:
    """``load_cell`` reads its target's entry of the basin-structures selection (now in cold storage); the switch
    study needs none of its fields once the cell is given, so a stub with the five targets suffices."""
    p = OUT / "selection_stub.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({f"eftu_{c}": {"cv_x": "rmsd_to_gdp_form", "cv_y": "rmsd_to_gtp_form"} for c in CONDS}))
    return p


def cache(conds, methods) -> None:
    use_snapshot()
    from scripts.progress_report import basin_fes_by_method as bfm
    from scripts.progress_report.experiment_ensembles import load_cell

    bfm.SEL = selection_stub()
    (OUT / "cells").mkdir(parents=True, exist_ok=True)
    for c in conds:
        for m in methods:
            path = OUT / "cells" / f"{c}__{m}.npz"
            if path.is_file():
                log(f"have {path.name}")
                continue
            t0 = time.time()
            d = load_cell(f"eftu_{c}", m, True, cell=cell_path(c, m))
            names, cv = [], []
            for j, n in enumerate(d["names"]):
                if n in CV_A:
                    names.append(CV_A[n][0])
                    cv.append(d["cv"][:, j] * CV_A[n][1])
            np.savez(path, cv=np.column_stack(cv).astype(np.float32), lw=d["lw"], step=d["step"], walker=d["walker"],
                     names=np.array(names), estimator=json.dumps(d["info"].get("estimator")), cell=str(d["cell"]),
                     info=json.dumps(d["info"], default=str))
            ess = float(np.exp(2 * np.logaddexp.reduce(d["lw"]) - np.logaddexp.reduce(2 * d["lw"])))
            log(f"cached {c}/{m}: {len(d['lw'])} rows, rounds {int(d['step'].min())}-{int(d['step'].max())}, "
                f"Kish ESS {ess:.0f}, estimator {d['info'].get('estimator')}, {time.time() - t0:.0f} s")


def nucleotide_caches(conds) -> None:
    """Replace the stored nucleotide-pose column of each cell cache with the recomputed RMSD (``XTAL``); the stored
    column is kept as ``nucleotide_stored`` and a rerun starts from it.

    Cache rows (the snapshot's CV dump) and terminal rows are matched on (round, walker); the stored values must agree
    at every matched row before the column is replaced, and a cache row without a terminal row fails the stage."""
    from scripts.progress_report.render_paper_insets import Terminal

    for c in conds:
        for m in METHODS:
            path = OUT / "cells" / f"{c}__{m}.npz"
            if not path.is_file():
                continue
            z = dict(np.load(path, allow_pickle=False))
            names = [str(n) for n in z["names"]]
            todo = [n for n in names if n in NUCLEOTIDE]
            if not todo:
                continue
            T = Terminal(cell_path(c, m))
            stored = T.col({"lig_gdp": "ligand_rmsd_gdp_xtal", "lig_gnp": "ligand_rmsd_gnp_xtal"}[todo[0]])
            full = nucleotide_rmsd(cell_path(c, m), T.round, stored)
            key = T.round.astype(np.int64) * 100000 + T.walker
            ck = z["step"].astype(np.int64) * 100000 + z["walker"].astype(np.int64)
            order = np.argsort(key)
            pos = np.searchsorted(key[order], ck)
            hit = (pos < len(key)) & (key[order][np.minimum(pos, len(key) - 1)] == ck)
            if not hit.all():
                raise ValueError(f"{c}/{m}: {int((~hit).sum())} cache rows have no terminal row")
            row = order[pos]
            j = names.index(todo[0])
            was = z["nucleotide_stored"] if "nucleotide_stored" in z else z["cv"][:, j].copy()  # rerun: from the original
            if not np.allclose(was, stored[row], atol=1e-4):
                raise ValueError(f"{c}/{m}: cache and terminal disagree on the stored nucleotide RMSD")
            z["nucleotide_stored"] = was
            z["cv"][:, j] = full[row].astype(np.float32)
            np.savez(path, **z)
            log(f"{c}/{m}: {todo[0]} replaced on {len(row)} rows (median {np.nanmedian(full[row]):.3f} A, stored "
                f"{np.median(z['nucleotide_stored']):.3f} A)")


def planes(conds) -> None:
    """Per-plane caches in the layout ``landscape_states_analysis.load_cells`` reads."""
    for c in conds:
        for m in METHODS:
            src = OUT / "cells" / f"{c}__{m}.npz"
            if not src.is_file():
                continue
            z = dict(np.load(src, allow_pickle=False))
            for name, cx, cy in PLANES[c]:
                np.savez(OUT / "cells" / f"{c}-{name}__{m}.npz", cv=z["cv"], lw=z["lw"], step=z["step"],
                         walker=z["walker"], names=z["names"], cv_x=cx, cv_y=cy, estimator=z["estimator"],
                         cell=z["cell"])
    log("plane caches written")


def validity(conds, methods) -> None:
    """For every terminal row, whether all of the template's atoms have finite coordinates. On 30 Oct 2026 five
    5,000-round OPES cells held a block of garbage rows (rounds ~1,900-4,600: two exporters had written one temporary
    archive; the scattered NaN atoms were random float32 bits) while ``state.pt`` and the CVs were intact; their
    ensembles were rebuilt from ``state.pt`` on 31 Oct (``scripts/repair_terminal_ensemble.py``) and the mask now
    only guards against a recurrence."""
    from scripts.progress_report.render_paper_insets import Terminal

    VALID.mkdir(parents=True, exist_ok=True)
    for c in conds:
        for m in methods:
            cell = cell_path(c, m)
            vp = VALID / f"{cell.as_posix().replace('/', '_')}.npy"
            if vp.is_file():
                continue
            term = Terminal(cell)
            n_at = len(term.atom_index())
            n = len(term.round)
            ok = np.ones(n, dtype=bool)
            t0 = time.time()
            for k in range(0, n, 4000):
                X = term.coords(np.arange(k, min(n, k + 4000)))[:, :n_at]
                ok[k:k + len(X)] = np.isfinite(X).all(axis=(1, 2))
            np.save(vp, ok)
            bad = np.flatnonzero(~ok)
            log(f"{c}/{m}: {len(bad)} of {n} rows with non-finite atoms"
                + (f" (rounds {term.round[bad].min()}-{term.round[bad].max()})" if len(bad) else "")
                + f", {time.time() - t0:.0f} s")


# ---------------------------------------------------------------------------------------------------- analysis
def aliases(conds, only=None) -> list[str]:
    return [f"{c}-{name}" for c in conds for name, _x, _y in PLANES[c] if only is None or name in only]


def point_out() -> None:
    """Every case-study module reads its outputs from ``landscape_states.OUT`` (imported at their own import time),
    so it is set before any of them is imported; labels for the Angstrom CVs go into the shared label table."""
    from scripts.paper import landscape_states as ls
    from scripts.progress_report import paper_target_panels as ptp

    ls.OUT = OUT
    ptp.CV_LABEL.update(LABEL)


def analyze_planes(names) -> None:
    point_out()
    from scripts.paper.landscape_consensus import consensus, merge_scopes
    from scripts.paper.landscape_states_analysis import analyze

    for t in names:
        t0 = time.time()
        methods = sorted(p.stem.split("__", 1)[1] for p in (OUT / "cells").glob(f"{t}__*.npz"))
        for view, pre in (("full", ""), ("core", "_core")):
            analyze(t, tag=f"{pre}_pooled", view=view)
            for m in methods:
                kw = dict(min_ess=0.3, min_state_ess=3.0) if m == "iid" else {}
                analyze(t, only=(m,), tag=f"{pre}_m_{m}", view=view, **kw)
        consensus(t, scope="_full")
        consensus(t, scope="_core")
        merge_scopes(t)
        (OUT / f"{t}_strict.json").write_text((OUT / f"{t}.json").read_text())  # ``hollows`` starts from this
        doc = json.loads((OUT / f"{t}.json").read_text())
        log(f"analysed {t}: {len(doc['states'])} states, {len(doc['edges'])} edges, "
            f"{sum(len(e.get('transition_states', [])) for e in doc['edges'])} transition states "
            f"({time.time() - t0:.0f} s)")


#: Nucleotide-pose RMSDs read from ``scripts/recompute_xtal_rmsd.py`` (``run_xtal_rmsd.sh``, ``new_core``) instead of
#: the stored CV: the campaign references kept 2 of GDP's 12 (GppNHp: 2 of 24) atom orderings, so equivalent phosphate
#: oxygens split one pose into bands (GDP 0.40/0.80/1.02 A), and their superposition site includes switch-I residues
#: 45, 59 and 60. The recomputation superposes the site without 40-66 and takes the minimum over every ordering of the
#: heavy-atom graph (``new_core_min``; the sampler's CV is a softmin, tau 0.1 A, a few hundredths of an A higher).
XTAL = OUT / "xtal_rmsd"
NUCLEOTIDE = ("lig_gdp", "lig_gnp")


def nucleotide_rmsd(cell, rounds: np.ndarray, stored: np.ndarray) -> np.ndarray:
    """Recomputed nucleotide-pose RMSD (A; minimum over every atom ordering, site without switch I) of every row of
    ``cell``, NaN beyond the recomputed rows. Rows are matched by position and checked on both the round and the
    stored CV (``stored``, the campaign's ligand_rmsd_*_xtal of the same rows)."""
    cell = Path(cell).resolve()
    key = next((f"{c}__{m}" for c in CONDS for m in METHODS if cell_path(c, m) == cell), None)
    path = XTAL / f"{key}.npz"
    if key is None or not path.is_file():
        raise FileNotFoundError(f"no recomputed nucleotide RMSD for {cell}: run run_xtal_rmsd.sh")
    z = np.load(path)
    if "new_core_min" not in z or tuple(z["site_exclude"]) != (40, 66):
        raise ValueError(f"{path} lacks the switch-free hard minimum: rerun run_xtal_rmsd.sh")
    n = min(len(z["new_core_min"]), len(rounds))
    if not (np.array_equal(z["round"][:n], rounds[:n])
            and np.allclose(z["stored"][:n], stored[:n], atol=1e-5, equal_nan=True)):
        raise ValueError(f"{path} rows do not follow {cell}")
    out = np.full(len(rounds), np.nan)
    out[:n] = z["new_core_min"][:n]
    return out


_ORIG_TERMINAL = None


class _AliasTerminal:
    """``render_paper_insets.Terminal`` with the stored CVs renamed and converted to Angstrom (``CV_A``)."""

    def __new__(cls, cell):
        global _ORIG_TERMINAL
        if _ORIG_TERMINAL is None:
            from scripts.progress_report import render_paper_insets as rpi

            _ORIG_TERMINAL = rpi.Terminal if rpi.Terminal is not _AliasTerminal else None
        _T = _ORIG_TERMINAL

        class T(_T):
            def __init__(self, cell):
                super().__init__(cell)
                names, cols = [], []
                for j, n in enumerate(self.names):
                    if n in CV_A:
                        names.append(CV_A[n][0])
                        cols.append(self.cv[:, j] * CV_A[n][1])
                self.names, self.cv = names, np.column_stack(cols)
                for j, n in enumerate(self.names):
                    if n in NUCLEOTIDE:  # the stored column is in A already (factor 1)
                        self.cv[:, j] = nucleotide_rmsd(cell, self.round, self.cv[:, j].copy())
                # rows whose stored structure has a non-finite atom (``valid``) are hidden from every structure-side
                # stage by blanking their CVs: no medoid, member set or AMARO score can come from them
                vp = VALID / f"{Path(cell).resolve().as_posix().replace('/', '_')}.npy"
                if not vp.is_file():
                    raise FileNotFoundError(f"no validity mask for {cell}: run the 'valid' stage first")
                self.valid = np.load(vp)
                bad = np.ones(len(self.cv), dtype=bool)  # rows beyond the scanned ones are not trusted
                n = min(len(self.valid), len(self.cv))
                bad[:n] = ~self.valid[:n]
                self.cv[bad] = np.nan

        return T(cell)


#: Atoms that define each plane's structures (medoid comparison) and the atoms they are superposed on.
def focus_for(alias: str) -> dict:
    plane = alias.split("-", 1)[1]
    if plane in ("switch",):
        return dict(focus=((40, 66),), core=((1, 210),))           # switch I and its flanks, in the domain-I frame
    if plane in ("ligand", "antibiotic"):
        return dict(focus="ligand+near:6", core=((1, 210),))
    if plane in ("trna", "acceptor"):
        return dict(focus="chains:B,E", core=((211, 403),))        # the tRNA and esterified Phe, in the II-III frame
    return dict(focus="protein_ca", core=((211, 403),))            # domain arrangement, in the II-III frame


def structures(names) -> None:
    point_out()
    from scripts.paper import case_figures as cf
    from scripts.paper import path_structures as ps
    from scripts.progress_report import render_paper_insets as rpi

    global _ORIG_TERMINAL
    if _ORIG_TERMINAL is None:
        _ORIG_TERMINAL = rpi.Terminal
    rpi.Terminal = _AliasTerminal
    rpi.STRUCT = OUT / "structures_temp"
    cf.F_MAX = float("inf")  # every consensus state on the route; heights are reported, not used to hide states
    if not getattr(ps.atom_sets, "_chain_aware", False):
        orig = ps.atom_sets

        def chain_sets(term, t):
            """``path_structures.atom_sets`` selects residues by number only; in the complexes that also catches
            residue 1 of other chains (the esterified Phe of the ternary input). Protein specifications are kept to
            chain A; ``chains:X,Y`` selects every atom of those chains."""
            spec = ps.FOCUS[t]
            chains = None
            if isinstance(spec["focus"], str) and spec["focus"].startswith("chains:"):
                chains = set(spec["focus"].split(":", 1)[1].split(","))
                ps.FOCUS[t] = {**spec, "focus": "protein"}
            try:
                foc, core = orig(term, t)
            finally:
                ps.FOCUS[t] = spec
            ch = {i: c for (c, _r, _a), i in term.atom_index().items()}
            if chains is not None:
                foc = np.array(sorted(i for i, c in ch.items() if c in chains))
            elif not (isinstance(spec["focus"], str) and spec["focus"].startswith("ligand")):
                foc = np.array([i for i in foc if ch[i] == "A"])
            core = np.array([i for i in core if ch[i] == "A"])
            return foc, core

        chain_sets._chain_aware = True
        ps.atom_sets = chain_sets
    for t in names:
        ps.FOCUS[t] = focus_for(t)
        ps.pick(t)
        cf.route(t)
        continuous_route(t)
        thin_route(t)
        log(f"structures and route of {t}")


def routes(names) -> None:
    """Rebuild the routes alone (``case_figures.route``, ``continuous_route``, ``thin_route``) from the structures
    already picked."""
    point_out()
    from scripts.paper import case_figures as cf

    cf.F_MAX = float("inf")
    for t in names:
        cf.route(t)
        continuous_route(t)
        thin_route(t)


def continuous_route(t: str) -> None:
    """Reorder ``case_figures.route`` into one walk along the strings, so the profile has no break where the states
    branch. ``route`` walks depth-first from the most populated state; when that state sits inside a chain, or the
    states branch, consecutive steps do not join and the profile shows a gap. A chain is walked from its end nearest
    the most populated state; a tree from one end of its longest path to the other, each side branch out and back
    (the way back is a ``retrace`` step, drawn dashed). Steps of another component (no string joins them to the
    first) follow after a break; states no string reaches stay at the end of the order."""
    rp = OUT / f"{t}_route.json"
    R = json.loads(rp.read_text())
    steps = R["steps"]
    if not steps:
        return
    adj: dict[int, list[tuple[int, dict]]] = {}
    for st in steps:
        adj.setdefault(st["from"], []).append((st["to"], st))
        adj.setdefault(st["to"], []).append((st["from"], st))

    def oriented(st: dict, a: int) -> dict:
        """``st`` walked from ``a``: marks reversed when walked against its recorded direction."""
        if st["from"] == a:
            return dict(st)
        return {**st, "from": st["to"], "to": st["from"], "forward": not st["forward"],
                "transition_states": list(reversed(st["transition_states"]))}

    def far(a: int, comp: set) -> tuple[int, dict]:
        dist, todo = {a: 0}, [a]
        while todo:
            u = todo.pop()
            for v, _st in adj[u]:
                if v in comp and v not in dist:
                    dist[v] = dist[u] + 1
                    todo.append(v)
        return max(dist, key=lambda v: (dist[v], -v)), dist

    def walk(a: int, end: int, parent: int | None, out: list) -> None:
        kids = [(v, st) for v, st in adj[a] if v != parent]
        on_way = [k for k in kids if end in subtree(k[0], a)]
        for v, st in [k for k in kids if k not in on_way] + on_way:
            out.append(oriented(st, a))
            walk(v, end, a, out)
            if (v, st) not in on_way:
                out.append({**oriented(st, v), "transition_states": [], "retrace": True})

    def subtree(v: int, parent: int) -> set:
        seen, todo = {v}, [v]
        while todo:
            u = todo.pop()
            for w, _st in adj[u]:
                if w != parent and w not in seen:
                    seen.add(w)
                    todo.append(w)
        return seen

    new, done = [], set()
    comps = []
    for s0 in [R["start"]] + sorted(adj):
        if s0 in adj and s0 not in done:
            comp = subtree(s0, -1)
            done |= comp
            comps.append((s0, comp))
    for s0, comp in comps:
        deg = {v: len(adj[v]) for v in comp}
        leaves = [v for v in comp if deg[v] == 1]
        if max(deg.values()) <= 2:  # a chain: from the end nearest the reference state
            _f, dist = far(s0, comp)
            a = min(leaves, key=lambda v: (dist[v], v))
        else:  # a tree: between the ends of its longest path, the end nearer the reference first
            u, _d = far(s0, comp)
            w, _d = far(u, comp)
            _f, dist = far(s0, comp)
            a = u if dist[u] <= dist[w] else w
        b, _d = far(a, comp)
        walk(a, b, None, new)
    first = R["order"][0]  # the most populated state; first even when no string reaches it
    order, prev, last = ([first] if int(first[1:]) not in adj else []), {}, None
    for st in new:
        if last is None or f"S{st['from']}" != last:
            if f"S{st['from']}" not in order:
                order.append(f"S{st['from']}")
            last = f"S{st['from']}"
        if st.get("retrace"):
            last = f"S{st['to']}"
            continue
        for k in st["transition_states"] + [f"S{st['to']}"]:
            order.append(k)
            prev[k] = last
            last = k
    seen_keys = set(order)
    order += [k for k in R["order"] if k not in seen_keys]  # states no string reaches
    R.update(steps=new, order=order, prev=prev, start=new[0]["from"], continuous=True)
    R = independent_path_steps(t, R)
    rp.write_text(json.dumps(R, indent=1))
    log(f"{t} route: {' -> '.join(R['order'])}")


def independent_path_steps(t: str, R: dict) -> dict:
    """Where the states branch, each branch is its own path, walked once: no way back along a string. The longest chain
    through the tree of steps is path 1, in either direction; every side branch follows as a further path, starting from
    the state it leaves and from the image where its string leaves what earlier paths walked (``first_image``). States keep
    their numbers (``label_order``), so the text still reads."""
    from scripts.analysis.eftu_pooled_mbar.route_tree import OVERLAP_BINS, _overlap_mask

    steps = [st for st in R["steps"] if not st.get("retrace")]
    adj: dict[int, list[tuple[int, dict]]] = {}
    for st in steps:
        adj.setdefault(st["from"], []).append((st["to"], st))
        adj.setdefault(st["to"], []).append((st["from"], st))
    if not steps or (not any(st.get("retrace") for st in R["steps"]) and max(len(v) for v in adj.values()) <= 2):
        return R

    def oriented(st: dict, a: int) -> dict:
        if st["from"] == a:
            return dict(st)
        return {**st, "from": st["to"], "to": st["from"], "forward": not st["forward"],
                "transition_states": list(reversed(st["transition_states"]))}

    def longest(a: int, banned: set[int]) -> list[tuple[int, dict]]:
        best: list[tuple[int, dict]] = []
        for v, st in adj[a]:
            if v not in banned:
                tail = [(v, st)] + longest(v, banned | {a})
                if len(tail) > len(best):
                    best = tail
        return best

    doc = json.loads((OUT / f"{t}.json").read_text())
    z = np.load(OUT / f"{t}_surface.npz") if (OUT / f"{t}_surface.npz").is_file() else None
    every = np.vstack([np.asarray(e["string_xy"], dtype=float) for e in doc["edges"]])
    size = (np.array([z["xe"][1] - z["xe"][0], z["ye"][1] - z["ye"][0]]) if z is not None and "xe" in z.files
            else np.ptp(every, axis=0) / 120.0)

    out: list[dict] = []
    visited: set[int] = set()
    walked = np.empty((0, 2))

    def images(st: dict) -> np.ndarray:
        e = next(e for e in doc["edges"] if [e["from"], e["to"]] == list(st["edge"]))
        P = np.asarray(e["string_xy"], dtype=float) / size
        return P if st["forward"] else P[::-1]

    def add_path(a: int, chain: list[tuple[int, dict]], number: int) -> None:
        nonlocal walked
        here = a
        for j, (v, st) in enumerate(chain):
            step = {**oriented(st, here), "path": number}
            P = images(step)
            if j == 0 and number > 1 and len(walked):
                over = _overlap_mask(P, walked, OVERLAP_BINS)
                first = 0
                while first < len(P) - 2 and over[first]:
                    first += 1
                if first:
                    step["first_image"] = first
                    P = P[first:]
            out.append(step)
            walked = np.vstack([walked, P])
            visited.update({here, v})
            here = v

    component_paths = 0
    for s0 in [R["start"]] + sorted(adj):
        if s0 in visited or s0 not in adj:
            continue
        ends = [(len(longest(n, set())), -n, n) for n in sorted(_reach(adj, s0))]
        a = max(ends)[2]
        component_paths += 1
        add_path(a, longest(a, set()), component_paths)
        pending = True
        while pending:
            pending = False
            for u in [x for x in sorted(visited) if x in _reach(adj, s0)]:
                free = [(v, st) for v, st in adj[u] if v not in visited]
                if free:
                    side = longest(u, {x for x in visited if x != u})
                    component_paths += 1
                    add_path(u, side, component_paths)
                    pending = True
                    break
    label_order = R.get("label_order") or [k for k in R["order"] if k.startswith("S")]
    order: list[str] = []
    prev: dict[str, str] = {}
    last = None
    for st in out:
        start = f"S{st['from']}"
        if last != start:
            if start not in order:
                order.append(start)
            last = start
        for k in st["transition_states"] + [f"S{st['to']}"]:
            order.append(k)
            prev[k] = last
            last = k
    order += [k for k in R["order"] if k not in order]
    return {**R, "steps": out, "order": order, "prev": prev, "start": out[0]["from"], "label_order": label_order,
            "independent_paths": component_paths}


def _reach(adj: dict[int, list], a: int) -> set[int]:
    seen, todo = {a}, [a]
    while todo:
        for v, _st in adj[todo.pop()]:
            if v not in seen:
                seen.add(v)
                todo.append(v)
    return seen


MAX_MARKS = 10


def thin_route(t: str) -> None:
    """A route with more than MAX_MARKS marks cannot be drawn legibly in one row of insets (aurodox pose plane: 17);
    its figure then shows the states only, in route order, each over the previous state. The full route is kept as
    ``{t}_route_full.json``; transition states remain in the analysis document and the tables."""
    rp = OUT / f"{t}_route.json"
    R = json.loads(rp.read_text())
    if len(R["order"]) <= MAX_MARKS:
        return
    (OUT / f"{t}_route_full.json").write_text(json.dumps(R, indent=1))
    order = [k for k in R["order"] if k.startswith("S")]
    R["prev"] = {b: a for a, b in zip(order, order[1:])}
    R["order"] = order
    R["steps"] = [{**st, "transition_states": []} for st in R["steps"]]
    R["thinned"] = "states only; transition states in the tables"
    rp.write_text(json.dumps(R, indent=1))
    log(f"{t}: route thinned to its {len(order)} states")


# ---------------------------------------------------------------------------------------------------- AMARO
R_E = 2.5        # bins of the full-view grid: draws this close to a string image are "nearby" (case_figure_draw.R_E)
K_PATH = 12      # draws scored per string image
K_STATE = 40     # draws scored per state
N_BASE = 1500    # uniform independent draws per input (the baseline of its ensemble)


def _cells_of(cond: str) -> dict:
    """Method -> (terminal ensemble with Angstrom CVs, last kept round) for one input."""
    out = {}
    for m in METHODS:
        p = OUT / "cells" / f"{cond}__{m}.npz"
        if not p.is_file():
            continue
        z = np.load(p)
        out[m] = (_AliasTerminal(Path(str(z["cell"]))), int(z["step"].max()))
    return out


def amaro_select(cond: str) -> Path:
    """The draws to score for one input: the K_PATH nearest to every image of every string and the K_STATE nearest to
    every state, on every plane of the input (union, any method; a structure is a structure whatever drew it)."""
    point_out()
    cells = _cells_of(cond)
    pick = {m: set() for m in cells}
    for name, cx, cy in PLANES[cond]:
        t = f"{cond}-{name}"
        dp = OUT / f"{t}.json"
        if not dp.is_file():
            continue
        doc = json.loads(dp.read_text())
        bx = (doc["x"][1] - doc["x"][0]) / doc["nb"]
        by = (doc["y"][1] - doc["y"][0]) / doc["nb"]
        pts = [(p, K_PATH) for e in doc["edges"] for p in e.get("string_xy", [])]
        pts += [(s_["xy"], K_STATE) for s_ in doc["states"]]
        XY = {m: np.column_stack([term.col(cx), term.col(cy)]) for m, (term, _r) in cells.items()}
        for (x, y), k in pts:
            cand = []
            for m, (term, last) in cells.items():
                d = np.hypot((XY[m][:, 0] - x) / bx, (XY[m][:, 1] - y) / by)
                ok = np.flatnonzero((d <= R_E) & (term.round <= last))
                cand += [(float(d[i]), m, int(i)) for i in ok]
            cand.sort()
            for _d, m, i in cand[:k]:
                pick[m].add(i)
    if "iid" in cells:  # a uniform baseline of the input's whole independent ensemble
        term, last = cells["iid"]
        ok = np.flatnonzero(term.round <= last)
        pick["iid"] |= set(int(i) for i in np.random.default_rng(20261030).choice(ok, min(N_BASE, len(ok)), replace=False))
    rows = [(m, i) for m in sorted(pick) for i in sorted(pick[m])]
    path = OUT / "amaro" / f"{cond}_selection.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"cond": cond, "rows": rows, "cells": {m: str(cells[m][0].cell) for m in cells}}))
    log(f"{cond}: {len(rows)} draws to score ({', '.join(f'{m} {len(v)}' for m, v in pick.items())})")
    return path


def amaro_score(cond: str, device: str, chunk: int) -> None:
    """AMARO energy (protein heavy atoms; nucleotides, Mg2+, tRNA and antibiotic masked) of every selected draw,
    resumable, with the draws' Angstrom CVs alongside."""
    import torch

    from scripts.eval_cvs_on_checkpoints import _snapshot_table
    from tps_cofolding.physics.cv import amaro_energy as ae

    sel = json.loads((OUT / "amaro" / f"{cond}_selection.json").read_text())
    path = OUT / "amaro" / f"{cond}_amaro.npz"
    rows = sel["rows"]
    method = np.array([m for m, _i in rows])
    trow = np.array([i for _m, i in rows], dtype=np.int64)
    old = dict(np.load(path)) if path.is_file() else {}
    done = {"method": method, "trow": trow, "energy": np.full(len(rows), np.nan)}
    if "energy" in old:  # keep every score of an earlier selection (a selection only grows)
        prev = {(str(m), int(i)): e for m, i, e in zip(old["method"], old["trow"], old["energy"])}
        done["energy"] = np.array([prev.get((m, int(i)), np.nan) for m, i in zip(method, trow)])
    dev = torch.device(device)
    model = ae.load_amaro_model(device=dev)
    cvs = None
    for m in sorted(set(method)):
        cell = Path(sel["cells"][m])
        term = _AliasTerminal(cell)
        if cvs is None:
            cvs = {n: np.full(len(rows), np.nan) for n in term.names}
        idx = np.flatnonzero(method == m)
        for n in term.names:
            cvs.setdefault(n, np.full(len(rows), np.nan))[idx] = term.col(n)[trow[idx]]
        todo = idx[np.isnan(done["energy"][idx])]
        if not len(todo):
            continue
        table, n_live = _snapshot_table(cell)
        z, mask = ae.amaro_bead_types(table)
        ev = ae.AmaroEvaluator(z, mask, device=dev, model=model, hutchinson_probes=1, max_atoms_per_call=1 << 14, seed=0)
        t0 = time.time()
        for k in range(0, len(todo), chunk):
            ii = todo[k:k + chunk]
            x = term.coords(trow[ii]).astype(np.float32)
            if x.shape[1] != n_live:
                raise RuntimeError(f"{cell}: terminal width {x.shape[1]} != snapshot width {n_live}")
            done["energy"][ii] = ev.evaluate(torch.as_tensor(x, device=dev), need=["amaro_energy"])["amaro_energy"] \
                .detach().cpu().numpy()
            if (k // chunk) % 20 == 0 or k + chunk >= len(todo):
                np.savez(path, **done, **{f"cv:{n}": v for n, v in cvs.items()})
                log(f"{cond}/{m}: {k + len(ii)}/{len(todo)}, {(time.time() - t0) / (k + len(ii)):.3f} s/structure "
                    f"({int(ev.n_atoms)} AMARO atoms)")
    np.savez(path, **done, **{f"cv:{n}": v for n, v in (cvs or {}).items()})
    log(f"{cond}: AMARO done, {int(np.isfinite(done['energy']).sum())}/{len(rows)} scored")


def energy_along(t: str, D: dict, path: dict) -> dict | None:
    """AMARO energy of the scored draws within R_E bins of each point of the route (median and interquartile band,
    at least five draws), relative to the first point that has them: ``case_figure_draw.energetics_along`` for the
    switch-study inputs, which keep their scores per input rather than per cell."""
    cond = t.split("-", 1)[0]
    p = OUT / "amaro" / f"{cond}_amaro.npz"
    if not p.is_file():
        return None
    z = np.load(p)
    cx, cy = D["doc"]["cv_x"], D["doc"]["cv_y"]
    S = D["S"]
    bx, by = S["xe"][1] - S["xe"][0], S["ye"][1] - S["ye"][0]
    ok = np.isfinite(z["energy"])
    XY = np.column_stack([z[f"cv:{cx}"], z[f"cv:{cy}"]])[ok]
    V = z["energy"][ok]
    med, q1, q3, n = (np.full(len(path["s"]), np.nan) for _ in range(4))
    for i, q in enumerate(path["xy"]):
        if not np.isfinite(q).all():
            continue
        near = V[np.hypot((XY[:, 0] - q[0]) / bx, (XY[:, 1] - q[1]) / by) <= R_E]
        n[i] = len(near)
        if len(near) >= 5:
            med[i], q1[i], q3[i] = np.median(near), np.quantile(near, 0.25), np.quantile(near, 0.75)
    if not np.isfinite(med).any():
        return None
    ref = med[np.isfinite(med)][0]
    return {"kind": "amaro", "med": med - ref, "q1": q1 - ref, "q3": q3 - ref, "n": n}


# ---------------------------------------------------------------------------------------------------- shallow hollows
MIN_HOLLOW_METHODS = 3
MIN_HOLLOW_RIDGE = 0.5  # the string's top must stand this far above the hollow, or it is flat land


def hollows(names) -> None:
    """Strings to the shallow hollows of a plane. The consensus keeps a hollow reproduced by several methods but merges
    it into a deeper state when the ridge between them is below the merge level (max(1, 3 err)), so the standard route
    has no string to it. Here every hollow reproduced by at least MIN_HOLLOW_METHODS methods is connected exactly as
    ``landscape_states_analysis.run_layer`` connects two states: the merged surface is divided into watershed basins
    of the plane's states and the hollow; the hollow is joined to the neighbour reached at the lowest boundary level by
    the valley route relaxed into a zero-temperature string; the string is rejected if it leaves the support or passes
    through a third basin; its maxima go through the same transition-state tests (``classify``), and a candidate below
    either end, or within one bin of a saddle already on another string, is dropped. The hollow is kept only if the
    string's top lies inside it and stands at least MIN_HOLLOW_RIDGE above the higher end; it is then a ``shallow``
    state (a dotted circle, no population). The ridge is also read on every method's own surface. The strict
    consensus is kept as ``{t}_strict.json`` (rewritten by every ``analyze``)."""
    point_out()
    from scipy.ndimage import map_coordinates

    from scripts.paper import landscape_states_analysis as A
    from scripts.paper.landscape_saddles import valley_path

    for t in names:
        src = OUT / f"{t}_strict.json"
        if not src.is_file():
            src.write_text((OUT / f"{t}.json").read_text())
        doc = json.loads(src.read_text())
        hs = [h for h in doc.get("shallow_hollows", []) if len(h.get("methods", [])) >= MIN_HOLLOW_METHODS]
        if not hs:
            (OUT / f"{t}.json").write_text(src.read_text())
            log(f"{t}: no reproduced shallow hollow")
            continue
        S = dict(np.load(OUT / f"{t}_surface.npz"))
        sup = S["sup"].astype(bool)
        F = np.where(sup, S["F"], np.nan)
        fld = A.Field(F, sup)
        old_ts = [A.to_u(S, ts["xy"]) for e in doc["edges"] for ts in e.get("transition_states", [])]
        nid = max(st["id"] for st in doc["states"]) + 1

        def binof(u):
            return tuple(int(np.clip(round(v), 0, A.NB - 1)) for v in u)

        for h in hs:
            uh = A.to_u(S, h["xy"])
            if any(np.hypot(*(A.to_u(S, st["xy"]) - uh)) <= 3 for st in doc["states"]):
                continue  # already a state (or another hollow promoted at the same place)
            basins = [{"id": st["id"], "bin": binof(A.to_u(S, st["xy"]))} for st in doc["states"]]
            basins.append({"id": nid, "bin": binof(uh)})
            basins = [b for b in basins if sup[b["bin"]]]
            if not any(b["id"] == nid for b in basins):
                log(f"{t}: hollow at ({h['xy'][0]:.2f}, {h['xy'][1]:.2f}) is outside the merged support")
                continue
            lab = A.watershed(F, sup, basins)
            nb = sorted(((lev, hb, (a if b == nid else b)) for (a, b), (lev, hb) in A.neighbours(F, lab).items()
                         if nid in (a, b)), key=lambda x: x[0])
            if not nb:
                log(f"{t}: hollow at ({h['xy'][0]:.2f}, {h['xy'][1]:.2f}) has no neighbouring basin")
                continue
            lev, hb, other = nb[0]
            target = next(st for st in doc["states"] if st["id"] == other)
            ua = A.to_u(S, target["xy"])
            ba = binof(ua)
            path = valley_path(np.where(np.isin(lab, (other, nid)), F, np.nan), ba, binof(uh), lev)
            phi, fv, it, conv = A.relax_string(fld, path, (ua, uh))
            ii = np.clip(np.round(phi).astype(int), 0, A.NB - 1)
            labs = lab[ii[:, 0], ii[:, 1]]
            inside = bool(sup[ii[:, 0], ii[:, 1]].all())
            others = sorted(set(labs.tolist()) - {other, nid, 0})
            kmax = int(np.argmax(fv))
            ridge = float(fv[kmax] - max(fv[0], fv[-1]))
            why = []
            if not conv:
                why.append("string not converged")
            if not inside:
                why.append("the string leaves the supported region")
            if others:
                why.append(f"the string passes through basin {others}")
            if not (0 < kmax < len(fv) - 1) or ridge < MIN_HOLLOW_RIDGE:
                why.append(f"the string's top is only {ridge:.2f} above its higher end (flat land, not a hollow)")
            if why:
                log(f"{t}: hollow at ({h['xy'][0]:.2f}, {h['xy'][1]:.2f}) left merged: {'; '.join(why)}")
                continue
            cl = A.classify({"err": S["err"]}, fld, phi, fv, None)
            kept_ts = []
            for rec in cl["transition_states"] + cl["rejected_maxima"] + cl["intermediates"]:
                rec["xy"] = A.to_cv(S, rec["u"])
                rec["height_above"] = {str(other): float(rec["F"] - fv[0]), str(nid): float(rec["F"] - fv[-1])}
            for ts in cl["transition_states"]:
                if min(ts["height_above"].values()) <= 0:
                    cl["rejected_maxima"].append({**ts, "why": "below one of its end states"})
                elif any(np.hypot(*(np.array(ts["u"]) - u0)) <= 1.0 for u0 in old_ts):
                    cl["rejected_maxima"].append({**ts, "why": "the saddle of another string"})
                else:
                    kept_ts.append(ts)
            cl["transition_states"] = kept_ts
            for r in cl["intermediates"]:
                r["persistence"] = 0.0 if r.get("persistence") is None else r["persistence"]  # no bootstrap here
            per_m = {}
            for k in [k for k in S if k.startswith("F_")]:
                fm = map_coordinates(S[k], phi.T, order=1, mode="nearest")
                if np.isfinite(fm).all():
                    per_m[k[2:]] = {"from": float(fm[0]), "to": float(fm[-1]), "ridge": float(fm.max()),
                                    "above_from": float(fm.max() - fm[0]), "above_to": float(fm.max() - fm[-1])}
            state = {"id": nid, "u": uh.tolist(), "xy": h["xy"], "F": float(fv[-1]), "F_by_method": h.get("F_by_method"),
                     "F_range": [min(h["F_by_method"].values()), max(h["F_by_method"].values())] if h.get("F_by_method")
                     else None, "methods": h["methods"], "layer": target.get("layer"), "iid_count": None,
                     "population_pooled": 0.0, "shallow": True, "promoted_hollow": True,
                     "barrier_to_merge": h.get("barrier_to_merge"), "scale": "full"}
            edge = {"from": other, "to": nid, "valid": True, "reading": "merged surface", "readings": h["methods"],
                    "boundary_level": float(lev), "string_xy": [A.to_cv(S, q) for q in phi], "F": fv.tolist(),
                    "s": cl["s"], "string_converged": bool(conv), "iterations": int(it),
                    "transition_states": cl["transition_states"], "rejected_maxima": cl["rejected_maxima"],
                    "intermediates": cl["intermediates"], "plateaus": cl["plateaus"],
                    "ridge": {"F": float(fv[kmax]), "s": cl["s"][kmax], "xy": A.to_cv(S, phi[kmax]),
                              "above_from": float(fv[kmax] - fv[0]), "above_to": float(fv[kmax] - fv[-1])},
                    "ridge_by_method": per_m, "to_shallow_hollow": True, "scale": "full"}
            doc["states"].append(state)
            doc["edges"].append(edge)
            old_ts += [np.array(ts["u"]) for ts in cl["transition_states"]]
            log(f"{t}: hollow S{nid} at ({h['xy'][0]:.2f}, {h['xy'][1]:.2f}), {len(h['methods'])} methods, F {fv[-1]:.2f}; "
                f"joined to S{other} (boundary {lev:.2f}), ridge +{fv[kmax] - fv[0]:.2f} / +{fv[kmax] - fv[-1]:.2f}, "
                f"{len(cl['transition_states'])} transition states")
            nid += 1
        (OUT / f"{t}.json").write_text(json.dumps(doc, indent=1, default=float))


# ---------------------------------------------------------------------------------------------------- figures
TITLE = {"apo": "EF-Tu, protein alone", "gdp": "EF-Tu·GDP·Mg²⁺", "gnp": "EF-Tu·GppNHp·Mg²⁺",
         "ternary": "EF-Tu·GppNHp·Mg²⁺·Phe-tRNA", "aurodox": "EF-Tu·GDP·Mg²⁺·aurodox"}
PLANE_TITLE = {"swing": "domain swing", "switch": "switch I", "couple": "domain vs switch I", "pocket": "pocket",
               "ligand": "nucleotide pose", "trna": "domain vs tRNA", "acceptor": "tRNA body vs acceptor end",
               "antibiotic": "aurodox pose"}
#: Model residue numbers (UniProt = model + 3): P-loop Lys22/Thr23, switch I Thr60, switch II Gly82.
SITE = "resi 22+23+60+82"


def inset_cfg(alias: str) -> dict:
    cond, plane = alias.split("-", 1)
    labels = {"I": "chain A and resi 1-210", "II": "chain A and resi 211-300", "III": "chain A and resi 301-403"}
    if cond == "ternary":
        labels["tRNA"] = "chain B"
    if cond == "aurodox":
        labels["aurodox"] = "resn MAU"
    if plane == "switch":
        return dict(core="chain A and name CA and resi 1-210", view="region:(chain A and resi 15-90) or resn GNP+GDP+MG",
                    moving={"switch I": "chain A and resi 40-66"}, sticks=SITE, labels={"switch I": "chain A and resi 52"},
                    min_arrow=0.5)
    if plane in ("ligand", "antibiotic"):
        lig = "resn MAU" if plane == "antibiotic" else "resn GNP+GDP"
        return dict(core="chain A and name CA and resi 1-210", view=f"region:({lig}) or (chain A and resi 40-66)",
                    moving={"ligand": lig, "switch I": "chain A and resi 40-66"}, sticks=SITE,
                    labels={"switch I": "chain A and resi 52", ("aurodox" if plane == "antibiotic" else "nucleotide"): lig},
                    min_arrow=0.5)
    if plane in ("trna", "acceptor"):
        return dict(core="chain A and name CA and resi 211-403", view="whole",
                    moving={"tRNA": "chain B", "domain I": "chain A and resi 1-210"},
                    rotate={"domain I": "chain A and name CA and resi 1-210"}, min_angle=3.0, sticks="",
                    labels=labels, min_arrow=0.8)
    return dict(core="chain A and name CA and resi 211-403", view="whole",
                moving={"domain I": "chain A and resi 1-210", "switch I": "chain A and resi 40-66"},
                rotate={"domain I": "chain A and name CA and resi 1-210"}, min_angle=3.0, sticks="", labels=labels,
                min_arrow=0.8)


def render(names) -> None:
    point_out()
    import pymol
    from pymol import cmd

    from scripts.paper import render_path_insets as rp
    from scripts.progress_report import render_paper_insets as rpi

    pymol.finish_launching(["pymol", "-qc"])
    rpi.cmd = cmd
    rpi.OUT = OUT / "insets"
    rpi.TMP = rpi.OUT / "layers"
    rpi.STRUCT = OUT / "structures_temp"
    rpi.OUT.mkdir(parents=True, exist_ok=True)
    rpi.TMP.mkdir(parents=True, exist_ok=True)
    for t in names:
        rp.CFG[t] = inset_cfg(t)
        res = rp.render_target(t)
        (OUT / f"{t}_insets.json").write_text(json.dumps(res, indent=1))
        log(f"rendered {len(res)} insets of {t}")


def setup_draw():
    point_out()
    from scripts.paper import case_figure_draw as draw

    draw.INS = OUT / "insets"
    draw.FIGS = OUT / "figures"

    def capped_permutations(seq):
        """The leader-line search tries every order of each band (``itertools.permutations``); a route with many
        marks (aurodox pose plane: 17) makes that 8! x 9! layouts. Up to six leaders per band every order is tried;
        beyond that the given order, its reverse and 300 random orders."""
        from itertools import permutations as _all

        seq = tuple(seq)
        if len(seq) <= 6:
            yield from _all(seq)
            return
        yield seq
        yield seq[::-1]
        rng = np.random.default_rng(0)
        for _ in range(300):
            yield tuple(rng.permutation(seq).tolist())

    draw.permutations = capped_permutations
    draw.energetics_along = energy_along
    draw.CV_EXTRA.update(LABEL)
    for c in CONDS:
        for name, _x, _y in PLANES[c]:
            t = f"{c}-{name}"
            draw.TITLE[t] = f"{TITLE[c]}: {PLANE_TITLE[name]}"
            labs = {"lab:I": "I", "lab:II": "II", "lab:III": "III"}
            if name == "switch":
                labs = {"lab:switch I": "switch I"}
            elif name == "ligand":
                labs = {"lab:switch I": "switch I", "lab:nucleotide": "nucleotide"}
            elif name == "antibiotic":
                labs = {"lab:switch I": "switch I", "lab:aurodox": "aurodox"}
            else:
                if c == "ternary":
                    labs["lab:tRNA"] = "tRNA"
                if c == "aurodox":
                    labs["lab:aurodox"] = "aurodox"
            draw.LABELS[t] = labs
    return draw


def figures(names) -> None:
    draw = setup_draw()
    for t in names:
        try:
            log(f"figure {draw.figure(t)}")
        except Exception as exc:  # noqa: BLE001 - one plane without a route must not stop the others
            log(f"FAILED figure {t}: {type(exc).__name__}: {exc}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["snapshot", "cache", "nucleotide", "planes", "analyze", "routes", "structures", "amaro_select",
                                          "amaro", "render", "figures", "hollows", "valid"])
    ap.add_argument("--conds", nargs="+", default=list(CONDS))
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--planes", nargs="+", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--chunk", type=int, default=16)
    a = ap.parse_args()
    if a.stage == "snapshot":
        snapshot(a.conds, a.methods)
    elif a.stage == "cache":
        cache(a.conds, a.methods)
    elif a.stage == "planes":
        planes(a.conds)
    elif a.stage == "analyze":
        analyze_planes(aliases(a.conds, a.planes))
    elif a.stage == "structures":
        structures(aliases(a.conds, a.planes))
    elif a.stage == "amaro_select":
        for c in a.conds:
            amaro_select(c)
    elif a.stage == "amaro":
        for c in a.conds:
            amaro_score(c, a.device, a.chunk)
    elif a.stage == "routes":
        routes(aliases(a.conds, a.planes))
    elif a.stage == "nucleotide":
        nucleotide_caches(a.conds)
    elif a.stage == "valid":
        validity(a.conds, a.methods)
    elif a.stage == "hollows":
        hollows(aliases(a.conds, a.planes))
    elif a.stage == "render":
        render(aliases(a.conds, a.planes))
    else:
        figures(aliases(a.conds, a.planes))


if __name__ == "__main__":
    main()

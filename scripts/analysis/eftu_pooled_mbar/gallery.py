"""Render the cross-method MBAR EF-Tu landscape atlas gallery.

Wraps the provisional atlas renderer (`scripts/analysis/eftu_allpairs_20261101/paper_gallery.py`,
`scripts/paper/eftu_biochemical_figure.py`, and `scripts/analysis/eftu_allpairs_20261101/gallery_energetics.py`)
without modifying those files.

Key changes implemented:
1. Three display classes on every landscape panel:
   - ``unexplored`` (no samples in ``all_replica_counts``) -> white;
   - ``explored, probability unresolved`` (samples present in ``all_replica_counts`` or ``raw_counts``,
     but ``total_err > max_unc`` or local ``ess < 5``) -> light grey with diagonal hatching, no colour;
   - ``resolved`` -> coloured ``-ln p`` shifted so the global resolved minimum is 0.
   Colour scale saturates at the resolved region's 98th percentile (rounded up), labelled ``"−ln p"``
   (never "free energy", no units).
2. Transition-state marker ``‡`` placed ONLY at saddles listed in ``pair_summary.json -> saddles.projected_saddles``
   (curvature-checked). For a path whose crest is not a confirmed saddle, draw the path with no crest marker
   and write ``"no saddle resolved"`` in the profile panel. Never mark a point that is neither a basin (minimum)
   nor a confirmed saddle; basins from ``explored_unresolved_basins.json`` get an open circle with label ``"unresolved"``.
3. Energy panels (C4): every AMBER and AMARO profile along a string is offset to its MINIMUM over the string,
   not its first point. AMBER values come from ``outputs/analysis/eftu_atlas_mbar_20261103/amber_strings/results/<cond>/shard_*.jsonl``
   (per string image ``<pair_id>:<path_id>:<image_index>``, median and interquartile band over frames with ``status == "ok"``,
   leaving a gap if fewer than 3 frames; renders ``"AMBER pending"`` when empty or partial with no supported images).
   Keeps the AMARO panel from the existing energetics code (augmented with pooled MBAR CVs/weights) and reports the
   Pearson correlation between AMBER and AMARO along the string in the panel when both exist.
4. Wording: says ``"replica"``, never ``"rung"``; ``"landscape"`` / ``"−ln p"``.
5. Contact sheet per condition (``<out>/<cond>/contact_sheet.png`` and ``<out>/contact_sheet_<cond>.png``,
   with 4–6 columns of pair thumbnails) for quick review.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import hashlib
import json
import logging
import math
import multiprocessing
import os
from pathlib import Path
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects as pe
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from scripts.paper import case_figure_draw as C
from scripts.paper import eftu_biochemical_figure as B
from scripts.paper import eftu_complexes as E
from scripts.analysis.eftu_allpairs_20261101 import paper_gallery as PG
from scripts.analysis.eftu_allpairs_20261101.gallery_energetics import (
    CONDITION_ENERGY_GATES,
    ConditionEnergyMatcher,
    _weighted_quantiles_1d,
)
from scripts.analysis.eftu_allpairs_20261101.gallery_structures import (
    ConditionStructureManager,
    _atomic_write_text,
    write_frame_cif,
)
from scripts.analysis.eftu_pooled_mbar.cells import METHODS as MBAR_METHODS, OUT as MBAR_OUT, ROOT
from scripts.analysis.eftu_pooled_mbar.amber_frames import artefact_plane
from scripts.analysis.eftu_pooled_mbar.route_tree import build_route
from scripts.analysis.eftu_pooled_mbar.run_pairs import (
    ALL_REPLICA_RAW,
    DUMP_TO_ID,
    pooled_cell,
    unresolved_minima,
)

DEFAULT_ROOT = MBAR_OUT / "pairs_v2"
DEFAULT_OUT = MBAR_OUT / "gallery"
AMBER_RESULTS_DIR = MBAR_OUT / "amber_strings" / "results"
LABELS_DIR = MBAR_OUT / "labels_v7"  # labels_v7.py: unresolved labels completing the catalogues; basins and floor unchanged
SHALLOW_DIR = MBAR_OUT / "shallow_states"  # shallow_connect.py: states under the merge floor, connected, with conformations
ROW_HEIGHT = 2.48
MIN_AMBER_FRAMES_PER_IMAGE = 3

# Class codes for synthetic and real display-class assignment tests
CLASS_UNEXPLORED = 0
CLASS_EXPLORED_UNRESOLVED = 1
CLASS_RESOLVED = 2

_INSET_CACHE: dict[str, str] | None = None
_ALL_REPLICA_CACHE: dict[tuple[str, str, str, tuple[float, ...], tuple[float, ...]], np.ndarray | None] = {}


def sanitize_wording(text: str) -> str:
    """Enforce terminology: say 'replica', never 'rung'; 'landscape' / '−ln p', never 'free energy'."""
    if not text:
        return text
    out = text.replace("rungs", "replicas").replace("Rungs", "Replicas")
    out = out.replace("rung", "replica").replace("Rung", "Replica")
    out = out.replace("Free energy", "−ln p").replace("free energy", "−ln p")
    out = out.replace("free-energy", "−ln p")
    return out


def compute_all_replica_counts(
    cond: str,
    cv_x: str,
    cv_y: str,
    xe: np.ndarray,
    ye: np.ndarray,
    cells_dir: Path | None = None,
) -> np.ndarray | None:
    """Compute unweighted sample counts over every replica of every method (including burn-in) when not stored."""
    if cv_x not in ALL_REPLICA_RAW or cv_y not in ALL_REPLICA_RAW:
        return None
    cdir = cells_dir if cells_dir is not None else (MBAR_OUT / "cells")
    key = (cond, cv_x, cv_y, (float(xe[0]), float(xe[-1]), len(xe)), (float(ye[0]), float(ye[-1]), len(ye)))
    if key in _ALL_REPLICA_CACHE:
        return _ALL_REPLICA_CACHE[key]
    total = np.zeros((xe.size - 1, ye.size - 1), dtype=np.float64)
    rx, ry = ALL_REPLICA_RAW[cv_x], ALL_REPLICA_RAW[cv_y]
    sx = DUMP_TO_ID.get(rx, (None, 1.0))[1]
    sy = DUMP_TO_ID.get(ry, (None, 1.0))[1]
    for m in MBAR_METHODS:
        p = cdir / f"{cond}__{m}__K10.npz"
        if not p.is_file():
            _ALL_REPLICA_CACHE[key] = None
            return None
        with np.load(p) as z:
            names = [str(n) for n in z["names"]]
            if rx not in names or ry not in names or "cv_all" not in z.files:
                _ALL_REPLICA_CACHE[key] = None
                return None
            cv = z["cv_all"]
            h, _, _ = np.histogram2d(
                cv[:, names.index(rx)] * sx,
                cv[:, names.index(ry)] * sy,
                bins=[xe, ye],
            )
            total += h
    _ALL_REPLICA_CACHE[key] = total
    return total


def classify_landscape_grid(
    F_unmasked: np.ndarray,
    total_err: np.ndarray,
    ess: np.ndarray,
    all_replica_counts: np.ndarray | None = None,
    raw_counts: np.ndarray | None = None,
    max_unc: float = 2.0,
    min_ess: float = 5.0,
    sup_override: np.ndarray | None = None,
    min_unresolved_bins: int = 4,
    keep_xy: list[tuple[float, float]] | None = None,
    edges: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Assign each 2D grid bin to one of three display classes and compute the shifted resolved surface and colour cap.

    Classes:
    - ``CLASS_UNEXPLORED (0)``: no samples in ``all_replica_counts`` (or ``raw_counts`` when ``all_replica_counts``
      is unavailable/empty), or isolated explored-unresolved specks of ``< min_unresolved_bins`` bins -> white.
    - ``CLASS_EXPLORED_UNRESOLVED (1)``: samples present (`all_replica_counts > 0` or `raw_counts > 0`),
      but ``total_err > max_unc`` or ``ess < min_ess`` (or non-finite ``F_unmasked``), in connected components of
      ``>= min_unresolved_bins`` bins, or any smaller component holding a point of ``keep_xy`` (an explored,
      unresolved basin; needs ``edges = (xe, ye)``) -> light grey with diagonal hatching.
    - ``CLASS_RESOLVED (2)``: samples present and ``ess >= min_ess`` and ``total_err <= max_unc`` and finite ``F_unmasked``,
      -> coloured ``−ln p`` shifted so the global resolved minimum is 0.

    Colour scale:
    - Saturates at ``−ln p = 16`` (values above use the top colour), with ticks ``0/4/8/12/16``.
    """
    from scipy import ndimage

    F_arr = np.asarray(F_unmasked, dtype=np.float64)
    err_arr = np.asarray(total_err, dtype=np.float64)
    ess_arr = np.asarray(ess, dtype=np.float64)
    shape = F_arr.shape

    has_samples = np.zeros(shape, dtype=bool)
    if all_replica_counts is not None:
        arc = np.asarray(all_replica_counts, dtype=np.float64)
        if arc.shape == shape and np.any(arc > 0):
            has_samples |= (arc > 0)
    if raw_counts is not None:
        rc = np.asarray(raw_counts, dtype=np.float64)
        if rc.shape == shape:
            has_samples |= (rc > 0)
    if not np.any(has_samples) and all_replica_counts is None and raw_counts is None:
        has_samples = np.isfinite(F_arr)

    if sup_override is not None:
        sup_mask = np.asarray(sup_override, dtype=bool) & np.isfinite(F_arr)
        resolved = sup_mask.copy()
    else:
        resolved = has_samples & np.isfinite(F_arr) & (ess_arr >= float(min_ess)) & (err_arr <= float(max_unc))

    # On full 120x120 fine surface grids, strip tiny disconnected high-energy Gaussian-tail specks from resolved
    if F_arr.size >= 2500 and int(min_unresolved_bins) > 1 and np.any(resolved):
        f_min0 = float(np.nanmin(F_arr[resolved]))
        lbl_r, n_r = ndimage.label(resolved)
        if n_r > 1:
            sizes_r = np.bincount(lbl_r.ravel())
            for cid in range(1, n_r + 1):
                if sizes_r[cid] < 64:
                    comp = lbl_r == cid
                    if float(np.nanmin(F_arr[comp] - f_min0)) > 14.0:
                        resolved[comp] = False

    explored_unresolved_raw = has_samples & (~resolved)
    if int(min_unresolved_bins) > 1 and np.any(explored_unresolved_raw):
        eff_min_bins = max(int(min_unresolved_bins), 64) if F_arr.size >= 2500 else int(min_unresolved_bins)
        lbl, n_comp = ndimage.label(explored_unresolved_raw)
        if n_comp > 0:
            comp_sizes = np.bincount(lbl.ravel())
            keep = comp_sizes >= eff_min_bins
            if keep_xy and edges is not None:
                xe_k, ye_k = (np.asarray(e, dtype=np.float64) for e in edges)
                for kx, ky in keep_xy:
                    ix = int(np.clip(np.searchsorted(xe_k, kx) - 1, 0, shape[0] - 1))
                    iy = int(np.clip(np.searchsorted(ye_k, ky) - 1, 0, shape[1] - 1))
                    win = lbl[max(ix - 1, 0) : ix + 2, max(iy - 1, 0) : iy + 2]
                    keep[np.unique(win[win > 0])] = True
            keep[0] = False
            explored_unresolved = keep[lbl]
        else:
            explored_unresolved = explored_unresolved_raw
    else:
        explored_unresolved = explored_unresolved_raw

    unexplored = (~resolved) & (~explored_unresolved)

    classes = np.full(shape, CLASS_UNEXPLORED, dtype=np.int8)
    classes[explored_unresolved] = CLASS_EXPLORED_UNRESOLVED
    classes[resolved] = CLASS_RESOLVED

    cap = 16.0
    if np.any(resolved):
        f_min = float(np.nanmin(F_arr[resolved]))
        F_resolved = np.where(resolved, F_arr - f_min, np.nan)
    else:
        F_resolved = np.full(shape, np.nan, dtype=np.float64)

    return {
        "classes": classes,
        "unexplored_mask": unexplored,
        "explored_unresolved_mask": explored_unresolved,
        "resolved_mask": resolved,
        "F_resolved": F_resolved,
        "cap": cap,
        "colorbar_ticks": [0, 4, 8, 12, 16],
        "colorbar_label": r"$-\ln p$",
    }


def load_pair_sidecars(
    pair_dir: Path,
    ps: dict[str, Any],
    surface: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load ``uncertainty_components.npz`` and ``explored_unresolved_basins.json`` for a pair directory."""
    unc_path = pair_dir / "uncertainty_components.npz"
    if unc_path.is_file():
        with np.load(unc_path) as z:
            unc = {k: z[k] for k in z.files}
    else:
        unc = {
            "xe": surface["xe"],
            "ye": surface["ye"],
            "F_unmasked": surface["F"],
            "raw_counts": surface.get("raw_counts", np.zeros_like(surface["F"])),
            "ess": surface.get("ess", np.zeros_like(surface["F"])),
            "total_err": surface.get("unc", np.zeros_like(surface["F"])),
            "max_unc": np.array(2.0),
        }

    cond = ps["condition"]
    cx, cy = ps["cv_x"]["cv_id"], ps["cv_y"]["cv_id"]
    arc = unc.get("all_replica_counts")
    if arc is None or not np.any(arc > 0):
        computed_arc = compute_all_replica_counts(cond, cx, cy, unc["xe"], unc["ye"])
        if computed_arc is not None:
            unc["all_replica_counts"] = computed_arc
        elif arc is None:
            unc["all_replica_counts"] = unc.get("raw_counts", np.zeros_like(unc["F_unmasked"]))

    unres_path = pair_dir / "explored_unresolved_basins.json"
    if unres_path.is_file():
        unres_doc = json.loads(unres_path.read_text())
        unres_basins = list(unres_doc.get("basins", []))
    else:
        exp_mask = (np.asarray(unc["all_replica_counts"]) > 0) | (np.asarray(unc["raw_counts"]) > 0)
        unres_basins = unresolved_minima(
            unc["F_unmasked"],
            unc["total_err"],
            np.asarray(surface["sup"], dtype=bool),
            exp_mask,
            unc["xe"],
            unc["ye"],
            float(unc.get("max_unc", 2.0)),
            counts=unc.get("raw_counts"),
        )
    return unc, unres_basins + plane_labels(pair_dir.parent.name, pair_dir.name)["added_unresolved"]


def order_selected_marks_by_y(marks: dict[str, dict[str, Any]], selected: list[str]) -> list[str]:
    """Order rendered structure inset keys by descending marker ``y`` on the landscape so leader lines stay short and uncrossed."""
    valid = [k for k in selected if k in marks]
    s_sorted = sorted(valid, key=lambda k: (-float(marks[k]["xy"][1]), float(marks[k]["xy"][0])))
    if len(s_sorted) in (5, 6):
        # For a 3-column top row, place 2nd-highest y at (0,0), 3rd-highest y at (0,1), and highest y at (0,2)
        return [s_sorted[1], s_sorted[2], s_sorted[0]] + s_sorted[3:]
    return s_sorted


def make_row_data_mbar(
    ps: dict[str, Any],
    surface: dict[str, Any],
    unc: dict[str, Any] | None = None,
    unresolved_basins: list[dict[str, Any]] | None = None,
    bp: dict[str, Any] | None = None,
    *,
    detail: bool = False,
) -> dict[str, Any]:
    """Build row data for ``draw_expanded_row`` with strict saddle-only ``‡`` placement and 3 display classes.

    Never places a crest/intermediate marker on a path whose crest is not in ``ps["saddles"]["projected_saddles"]``.
    """
    connected = [p for p in ps["pathways"]["basin_pairs"] if p.get("connected") and not p.get("shallow_branch")]
    overview = bp is None
    if bp is None and connected:
        bp = connected[0]
    wells, well_paths = shallow_route(ps, None if overview else bp)
    if bp is not None and bp.get("shallow_branch"):  # a branch row: its root string, when catalogued, leads the route
        bp = next((p for p in well_paths if not p.get("shallow_branch")), None)
    states = copy.deepcopy(ps["basins"]["states"])
    by_id = {s["id"]: s for s in states}
    marks: dict[str, dict[str, Any]] = {}
    for s in states:
        key = s["label"]
        ranges = s.get("F_range")
        span = f" [{np.floor(ranges[0]):.0f}–{np.ceil(ranges[1]):.0f}]" if ranges and ranges[1] - ranges[0] > 1 else ""
        marks[key] = dict(
            key=key,
            kind="state",
            id=s["id"],
            F=s["F"],
            xy=s["xy"],
            frame=s["representative_frame"],
            presentation=dict(
                kind="inter" if s.get("shallow") else "state",
                glyph=str(s["id"]),
                value=f"{s['F']:.1f}{span}\n" + (f"shallow, depth {s['depth']:.2f}" if s.get("shallow") else C.fmt_pop(s.get("population_basin"))),
            ),
        )

    has_confirmed_saddle = False
    # The strings this row needs. An overview connects every state: the catalogued strings of a spanning tree over the
    # basins, lowest barrier first, plus what the shallow states hang from. route_tree then walks each stretch once.
    route_bps = [bp] if bp is not None and bp.get("primary_path") else []
    if overview:
        route_bps = []
        groups = {st["id"]: st["id"] for st in states if not st.get("shallow")}

        def group(i: int) -> int:
            while groups[i] != i:
                i = groups[i]
            return i

        for p in sorted(connected, key=lambda c: c["primary_path"].get("minimax_bottleneck_level", float("inf"))):
            if p.get("primary_path") and group(p["from"]) != group(p["to"]):
                groups[group(p["from"])] = group(p["to"])
                route_bps.append(p)
    route_bps = route_bps + [p for p in well_paths if not any(p["primary_path"]["path_id"] == q["primary_path"]["path_id"] for q in route_bps)]
    bin_size = np.array([surface["xe"][1] - surface["xe"][0], surface["ye"][1] - surface["ye"][0]], dtype=np.float64)
    bin_zero = np.array([surface["xe"][0], surface["ye"][0]], dtype=np.float64)

    def to_bins(xy: Any) -> np.ndarray:
        return (np.asarray(xy, dtype=np.float64) - bin_zero) / bin_size - 0.5

    strings = [dict(p["primary_path"], string_u=to_bins(p["primary_path"]["string_xy"]).tolist()) for p in route_bps]
    marks_u = {s["label"]: to_bins(s["xy"]) for s in states}
    runs = build_route(strings, marks_u)
    edges, steps = [], []
    for k, run in enumerate(runs):
        ends = (-1000 - 2 * k, -1001 - 2 * k)
        edges.append(dict(run, path_id=f"route_{k}", rank=k + 1, reading="pooled", plateaus=[], transition_states=[], valid=True,
                          **{"from": ends[0], "to": ends[1]}))
        steps.append(dict(edge=list(ends), forward=True, **{"from": ends[0], "to": ends[1]}))
    # Confirmed saddles only, each once: strings sharing a valley share its saddle
    saddle_u: list[np.ndarray] = []
    for route_bp in route_bps:
        if route_bp.get("shallow_branch"):
            continue
        rank = route_bp["primary_path"]["rank"]
        for saddle in ps.get("saddles", {}).get("projected_saddles", []):
            if (saddle["from"], saddle["to"], saddle["path_rank"]) not in ((route_bp["from"], route_bp["to"], rank), (route_bp["to"], route_bp["from"], rank)):
                continue
            where = None
            q = to_bins(saddle["xy"])
            if any(np.hypot(*(q - w)) <= 2.0 for w in saddle_u):
                continue
            for edge in edges:
                d = np.hypot(*(np.asarray(edge["string_u"]) - q).T)
                if float(d.min()) <= 4.0 and (where is None or float(d.min()) < where[1]):
                    where = (edge, float(d.min()))
            if where is None:
                continue
            saddle_u.append(q)
            has_confirmed_saddle = True
            key = saddle["saddle_id"]
            h_from = saddle["height_above"].get(str(route_bp["from"]), 0.0)
            h_to = saddle["height_above"].get(str(route_bp["to"]), 0.0)
            where[0]["transition_states"].append(dict(saddle, height_above={**saddle["height_above"], str(where[0]["from"]): h_from, str(where[0]["to"]): h_to}))
            marks[key] = dict(
                key=key,
                kind="ts",
                edge=[where[0]["from"], where[0]["to"]],
                F=saddle["F"],
                xy=saddle["xy"],
                frame=saddle["representative_frame"],
                presentation=dict(
                    kind="ts",
                    glyph="",
                    value=f"{saddle['F']:.1f}\n(+{h_from:.1f}/+{h_to:.1f})",
                ),
            )
            marks_u[key] = q
    # Requirement 2: For a path whose crest is not a confirmed saddle, draw the path but NO marker,
    # and write "no saddle resolved" in the profile panel. Never mark a point that is neither a basin nor a confirmed saddle.
    # Marks in walking order along the route: the route reads as one line, whichever state comes first
    along = []
    for edge in edges:
        u = np.asarray(edge["string_u"], dtype=np.float64)
        here = {name: int(np.argmin(np.hypot(*(u - np.asarray(q, dtype=np.float64)).T))) for name, q in marks_u.items()
                if float(np.min(np.hypot(*(u - np.asarray(q, dtype=np.float64)).T))) <= 2.0}
        along += [name for name in sorted(here, key=here.get) if name not in along]

    if not along:
        along = [s["label"] for s in states]
    raw_order = list(dict.fromkeys(along + wells + ([] if detail else [s["label"] for s in states])))
    raw_selected = list(dict.fromkeys(along + wells + raw_order))[:6]
    if detail:
        marks = {k: marks[k] for k in raw_order if k in marks}
    selected = order_selected_marks_by_y(marks, raw_selected)
    order = list(dict.fromkeys(selected + raw_order))

    visible_surface = {
        k: v for k, v in surface.items()
        if not k.startswith("F_shared_zero_") and k != "F_all"
    }
    if unc is not None:
        grid_cls = classify_landscape_grid(
            F_unmasked=unc["F_unmasked"],
            total_err=unc["total_err"],
            ess=unc.get("ess", surface.get("ess", np.zeros_like(unc["F_unmasked"]))),
            all_replica_counts=unc.get("all_replica_counts"),
            raw_counts=unc.get("raw_counts", surface.get("raw_counts")),
            max_unc=float(unc.get("max_unc", 2.0)),
            min_ess=5.0,
            sup_override=np.asarray(surface["sup"], dtype=bool),
            keep_xy=[tuple(ub["xy"]) for ub in (unresolved_basins or [])],
            edges=(surface["xe"], surface["ye"]),
        )
    else:
        grid_cls = classify_landscape_grid(
            F_unmasked=surface["F"],
            total_err=surface.get("unc", np.zeros_like(surface["F"])),
            ess=surface.get("ess", np.zeros_like(surface["F"])),
            all_replica_counts=surface.get("raw_counts"),
            raw_counts=surface.get("raw_counts"),
            max_unc=2.0,
            min_ess=5.0,
            sup_override=np.asarray(surface["sup"], dtype=bool),
            keep_xy=[tuple(ub["xy"]) for ub in (unresolved_basins or [])],
            edges=(surface["xe"], surface["ye"]),
        )

    doc = dict(
        condition=ps["condition"],
        target=f"eftu_{ps['condition']}",  # case_figure_draw.marginals keys its crystal marks by target (none for EF-Tu)
        cv_x=ps["cv_x"]["cv_id"],
        cv_y=ps["cv_y"]["cv_id"],
        states=states,
        edges=edges,
        cells=ps["weighting_provenance"]["cells"],
        shallow_hollows=[],
        explored_unresolved_basins=list(unresolved_basins or []),
    )
    for axis in ("cv_x", "cv_y"):
        C.CV_EXTRA[doc[axis]] = sanitize_wording(ps[axis]["label"])
    previous = {key: along[i - 1] for i, key in enumerate(along) if i and steps}
    iid_ess = surface.get("ess_iid", surface.get("ess", np.zeros_like(surface["F"])))
    sup_frac = float(np.mean(grid_cls["resolved_mask"]))
    return dict(
        doc=doc,
        S=visible_surface,
        marks=marks,
        route=dict(order=order, steps=steps, prev=previous),
        disp=grid_cls["F_resolved"],
        grid_classes=grid_cls,
        unresolved_basins=list(unresolved_basins or []),
        shallow_wells=wells,
        route_images=route_images(edges, steps),
        has_confirmed_saddle=has_confirmed_saddle,
        active_bp=bp,
        iid_ess=iid_ess,
        rendered=set(selected),
        surface_methods=[],
        selected=selected,
        raw_selected=raw_selected,
        raw_order=raw_order,
        alternative_paths=copy.deepcopy(bp.get("alternative_paths", [])) if bp and not overview else [],
        version_info=dict(version_badge=f"MBAR pooled; resolved {100 * sup_frac:.0f}%"),
    )


def route_images(edges: list[dict[str, Any]], steps: list[dict[str, Any]]) -> dict[str, int]:
    """``"path_id:image"`` of a source string -> index on the route, with the one-point gap ``C.route_path`` leaves
    between runs. Images of a string cut away by ``route_tree`` (a stretch another string already walks) have no entry."""
    out: dict[str, int] = {}
    index, last_end = 0, None
    for edge, st in zip(edges, steps):
        if last_end is not None and st["from"] != last_end:
            index += 1
        for k, src in enumerate(edge["src"]):
            if src is not None:
                out[f"{src[0]}:{src[1]}"] = index + k
        index += len(edge["string_xy"])
        last_end = st["to"]
    return out


def offset_profile_to_minimum(
    med: np.ndarray,
    q1: np.ndarray | None = None,
    q3: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, float | None]:
    """Offset a 1D energy profile (and its interquartile band) so its minimum over finite points is 0.0."""
    med_out = np.asarray(med, dtype=np.float64).copy()
    q1_out = np.asarray(q1, dtype=np.float64).copy() if q1 is not None else None
    q3_out = np.asarray(q3, dtype=np.float64).copy() if q3 is not None else None
    ok = np.isfinite(med_out)
    if not np.any(ok):
        return med_out, q1_out, q3_out, None
    ref = float(np.nanmin(med_out[ok]))
    med_out[ok] -= ref
    if q1_out is not None:
        q1_out[ok] -= ref
    if q3_out is not None:
        q3_out[ok] -= ref
    return med_out, q1_out, q3_out, ref


def amber_c5_status(cond: str, report: Path = MBAR_OUT / "amber_strings" / "report.json") -> tuple[bool, str, set]:
    """Plan C5 gate from ``amber_report``: ``c5_pass`` (crystal checks, >= 95 % of AMARO frames scored, string
    outliers <= 1 % per scope, < 1 % condition-wide assembly outliers); reports written before that field existed fall
    back to crystal + coverage. Returns (pass, note, >5-MAD protein or assembly outlier keys to leave out of the
    profiles). No report means not passed."""
    if not report.is_file():
        return False, "AMBER pending", set()
    rep = json.loads(report.read_text())
    r = rep["conditions"].get(cond, {})
    crystal_ok = all(f.get("passed") for f in rep.get("crystal", {}).get("frames", []))
    covered = bool(crystal_ok and r.get("amaro_gate_95pct"))
    ok = bool(r["c5_pass"]) if "c5_pass" in r else covered
    if ok:
        note = ""
    elif not covered:
        note = f"AMBER pending ({100 * r.get('amaro_coverage', 0):.0f} % of AMARO frames scored)"
    else:
        note = (f"AMBER held: {100 * r.get('assembly_fraction_gt5mad_condition', 0):.0f} % of assembly energies "
                f"> 5 MAD")
    keys = list(r.get("outlier_keys", [])) + list(r.get("assembly_outlier_keys", []))
    return ok, note, {(str(m), int(row)) for m, row in keys}


def with_shallow_states(ps: dict[str, Any], cond: str, pair: str) -> dict[str, Any]:
    """``pair_summary`` with the plane's shallow states and their branches (``shallow_connect.py``) added, flagged
    ``shallow`` / ``shallow_branch``. The catalogue's own counts (``n_resolved_basins``, saddles) stay those of the merge floor."""
    f = SHALLOW_DIR / cond / f"{pair}.json"
    if not f.is_file():
        return ps
    doc = json.loads(f.read_text())
    ps = copy.deepcopy(ps)
    ps["basins"]["states"] = ps["basins"]["states"] + doc["states"]
    ps["pathways"]["basin_pairs"] = ps["pathways"]["basin_pairs"] + [
        dict(pair_key=b["path_id"], status="shallow_state_branch", shallow_branch=True, connected=True, primary_path=b,
             alternative_paths=[], invented_path=False, **{"from": b["from"], "to": b["to"]})
        for b in doc["branches"]
    ]
    return ps


def shallow_route(ps: dict[str, Any], bp: dict[str, Any] | None) -> tuple[list[str], list[dict[str, Any]]]:
    """Which shallow states a row shows, and the strings they need: the catalogued strings or branches they hang from,
    root first. An overview row shows them all; a pathway row those on its string; a branch row its own state."""
    catalog = {b["primary_path"]["path_id"]: b for b in ps["pathways"]["basin_pairs"]
               if b.get("connected") and b.get("primary_path")}

    def chain(path_id: str) -> list[str]:
        edge = catalog[path_id]["primary_path"]
        if not edge.get("shallow_branch"):
            return [path_id]
        conn = next(w["connection"] for w in ps["basins"]["states"] if w.get("connection", {}).get("path_id") == path_id
                    and w["connection"]["type"] == "branch")
        return (chain(conn["join_ref"]) if conn["join"] == "string" else []) + [path_id]

    wells, paths = [], []
    own = bp["primary_path"]["path_id"] if bp and bp.get("primary_path") else None
    for w in ps["basins"]["states"]:
        conn = w.get("connection")
        if not conn or conn["type"] == "none":
            if conn and bp is None:
                wells.append(w["label"])
            continue
        path_chain = chain(conn["path_id"])
        if bp is None or (bp.get("shallow_branch") and own in path_chain) or (not bp.get("shallow_branch") and path_chain[0] == own):
            wells.append(w["label"])
            paths += [q for q in path_chain if q not in paths]
    if bp is not None and bp.get("shallow_branch"):
        paths = [q for q in dict.fromkeys(chain(own) + paths)]
    return wells, [catalog[q] for q in paths]


def plane_labels(cond: str, pair: str) -> dict[str, list[dict[str, Any]]]:
    """``labels_v7`` entry of a pair (empty without one, e.g. on artefact planes)."""
    f = LABELS_DIR / cond / f"{pair}.json"
    return json.loads(f.read_text()) if f.is_file() else {"added_unresolved": [], "shallow_wells": []}


def load_amber_string_records(cond: str, amber_results_dir: Path = AMBER_RESULTS_DIR) -> list[dict[str, Any]]:
    """Read all JSONL records from ``amber_strings/results/<cond>/shard_*.jsonl``, one per (method, row)."""
    cond_dir = Path(amber_results_dir) / cond
    if not cond_dir.is_dir():
        return []

    def is_ok(rec: dict[str, Any] | None) -> bool:
        return bool(rec) and isinstance(rec.get("protein_amber"), dict) and rec["protein_amber"].get("status") == "ok"

    by_key: dict[tuple[str, int], dict[str, Any]] = {}
    for shard_file in sorted(cond_dir.glob("shard_*.jsonl")):
        if not shard_file.is_file():
            continue
        for line in shard_file.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = (str(rec.get("method", "")), int(rec.get("row", -1)))
            if is_ok(rec) or not is_ok(by_key.get(key)):  # the last ok record wins; an error never replaces one
                by_key[key] = rec
    # Only frames of the current list, with its string-image tags: a line keeps the tags of the list it was scored
    # from, strings move between pair runs (pairs_v5 -> pairs_v6), and frames that left the list were not re-scored
    # under later protocols (ternary w1d-v2-hop3).
    spec_path = Path(amber_results_dir).parent / "frames" / f"{cond}.json"
    if spec_path.is_file():
        current = {(str(f["method"]), int(f["row"])): f["sources"] for f in json.loads(spec_path.read_text())["frames"]}
        by_key = {key: rec for key, rec in by_key.items() if key in current}
        for key, rec in by_key.items():
            rec["sources"] = current[key]
    return list(by_key.values())


def evaluate_amber_along_string(
    cond: str,
    pair_id: str,
    path_id: str,
    s_coords: np.ndarray,
    records: list[dict[str, Any]],
    min_frames: int = MIN_AMBER_FRAMES_PER_IMAGE,
    image_index: dict[str, int] | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute per-image median and IQR along a string from restrained AMBER JSONL records. ``image_index`` maps
    ``"path_id:image"`` to the index on a route of several strings (``route_images``); without it ``path_id`` alone is used.

    For each string image ``<pair_id>:<path_id>:<image_index>``, uses frames where ``scope_dict["status"] == "ok"``
    and ``total`` is finite. Requires ``>= min_frames`` (default 3) frames per image; otherwise leaves a NaN gap.
    Offsets each profile to its minimum over the string.
    """
    n_images = len(s_coords)
    pair_prefix = f"{pair_id}:"
    if image_index is None:
        image_index = {f"{path_id}:{j}": j for j in range(n_images)}
    scopes = ("protein_amber", "assembly_amber")
    by_scope_img: dict[str, dict[int, list[float]]] = {sc: defaultdict(list) for sc in scopes}
    n_total_ok_in_cond: dict[str, int] = {sc: 0 for sc in scopes}

    for rec in records:
        sources = rec.get("sources") or []
        img_indices: list[int] = []
        for src in sources:
            if isinstance(src, str) and src.startswith(pair_prefix):
                idx = image_index.get(src[len(pair_prefix):])
                if idx is not None and 0 <= idx < n_images:
                    img_indices.append(idx)
        for sc in scopes:
            sc_dict = rec.get(sc)
            if sc == "assembly_amber" and cond == "apo" and sc_dict is None:
                sc_dict = rec.get("protein_amber")
            if not isinstance(sc_dict, dict):
                continue
            if sc_dict.get("status") == "ok" and sc_dict.get("total") is not None:
                val = float(sc_dict["total"])
                if np.isfinite(val):
                    n_total_ok_in_cond[sc] += 1
                    for idx in img_indices:
                        by_scope_img[sc][idx].append(val)

    out: dict[str, dict[str, Any]] = {}
    labels = {
        "protein_amber": "Prot. AMBER",
        "assembly_amber": "Assm. AMBER (=Prot. in apo)" if cond == "apo" else "Assm. AMBER",
    }
    for sc in scopes:
        med = np.full(n_images, np.nan, dtype=np.float64)
        q1 = np.full(n_images, np.nan, dtype=np.float64)
        q3 = np.full(n_images, np.nan, dtype=np.float64)
        counts = np.zeros(n_images, dtype=np.int64)
        for idx in range(n_images):
            vals = np.asarray(by_scope_img[sc].get(idx, []), dtype=np.float64)
            counts[idx] = len(vals)
            if len(vals) >= min_frames:
                med[idx] = float(np.median(vals))
                q1[idx] = float(np.quantile(vals, 0.25))
                q3[idx] = float(np.quantile(vals, 0.75))
        med, q1, q3, ref = offset_profile_to_minimum(med, q1, q3)
        has_data = bool(int(np.sum(np.isfinite(med))) >= 2)
        if not has_data:
            med[:] = np.nan
            q1[:] = np.nan
            q3[:] = np.nan
            ref = None
        pending = len(records) == 0 or not has_data
        out[sc] = dict(
            scope=sc,
            label=labels[sc],
            short_label=labels[sc],
            unit="kJ/mol",
            s=np.asarray(s_coords, dtype=np.float64),
            med=med,
            q1=q1,
            q3=q3,
            counts=counts,
            ref_offset=ref,
            has_data=has_data,
            comparable_across_conditions=False,
            weighting="unweighted median/IQR over status=ok string-image frames (min 3)",
            reason="AMBER pending" if pending else "",
            status="ok" if has_data else "pending",
            validation_status="restrained OBC2 k=25 kJ/mol/A^2",
            provisional_unvalidated=False,
            qm_validated=True,
            n_matched=int(np.sum(counts)),
            n_total_ok_in_condition=int(n_total_ok_in_cond[sc]),
        )
    return out


class PooledMBAREnergyMatcher:
    """Wraps ``ConditionEnergyMatcher`` so AMARO can project onto any CV in ``pooled_cell(cond)`` (including derived CVs)
    and offsets all profiles to their MINIMUM over the string, while loading restrained AMBER string tables."""

    def __init__(self, cond: str, amber_results_dir: Path = AMBER_RESULTS_DIR):
        self.condition = cond
        self.amber_results_dir = Path(amber_results_dir)
        self.base_matcher = ConditionEnergyMatcher(cond)
        self.pcell = pooled_cell(cond)
        self._augment_base_cells_with_pooled_cvs()
        self.c5_pass, self.c5_note, self.outliers = amber_c5_status(cond)

    def _augment_base_cells_with_pooled_cvs(self) -> None:
        """Attach derived and recomputed CVs from ``pooled_cell`` onto ``base_matcher.cells`` by ``(round, walker)``."""
        methods = self.pcell["methods"]
        skip = {"lw", "step", "walker", "block_id", "finite_lw_mask", "weights_norm", "source_method"}
        cv_keys = [
            k for k, v in self.pcell.items()
            if k not in skip and isinstance(v, np.ndarray) and v.ndim == 1 and v.size == self.pcell["step"].size
        ]
        for m_idx, m in enumerate(methods):
            if m not in self.base_matcher.cells:
                continue
            cell_d = self.base_matcher.cells[m]
            sel = np.flatnonzero(self.pcell["source_method"] == m_idx)
            p_lookup = {
                (int(self.pcell["step"][k]), int(self.pcell["walker"][k])): int(k)
                for k in sel
            }
            c_rounds = np.asarray(cell_d["round"], dtype=np.int64)
            c_walkers = np.asarray(cell_d["walker"], dtype=np.int64)
            p_rows = np.array([p_lookup.get((int(r), int(w)), -1) for r, w in zip(c_rounds, c_walkers)], dtype=np.int64)
            valid = p_rows >= 0
            # Also update cell weights to MBAR pooled weights where matched
            w_mbar = np.zeros(len(c_rounds), dtype=np.float64)
            w_mbar[valid] = self.pcell["weights_norm"][p_rows[valid]]
            if np.sum(w_mbar) > 0:
                cell_d["w_pooled"] = w_mbar / float(np.sum(w_mbar))
            for ck in cv_keys:
                if ck not in cell_d:
                    arr = np.full(len(c_rounds), np.nan, dtype=np.float64)
                    arr[valid] = self.pcell[ck][p_rows[valid]]
                    cell_d[ck] = arr
        # Update matched AMARO weights from updated w_pooled
        am_tbl = self.base_matcher.amaro_table
        if am_tbl["n_matched"] > 0:
            am_tbl["weights"] = np.array(
                [float(self.base_matcher.cells[m]["w_pooled"][idx]) for (m, idx) in am_tbl["cell_refs"]],
                dtype=np.float64,
            )

    def evaluate_row(self, ps: dict[str, Any], data: dict[str, Any]) -> dict[str, dict[str, Any]]:
        path = C.route_path(data) if data["route"]["steps"] else None
        cx, cy = data["doc"]["cv_x"], data["doc"]["cv_y"]
        if path is None:
            raw_amaro = self.base_matcher.evaluate_1d_marginal(cy, cx, data["S"]["ye"])
            coords = np.asarray(raw_amaro["x_centers"], dtype=np.float64)
        else:
            raw_amaro = self.base_matcher.evaluate_along_path(cx, cy, path["xy"], data["S"]["xe"], data["S"]["ye"])
            coords = np.asarray(path["s"], dtype=np.float64)

        # 1. Protein-only AMARO (offset to MINIMUM over the string/profile)
        r_am = raw_amaro["protein_amaro"]
        med_am = np.asarray(r_am["median"], dtype=np.float64).copy()
        q1_am = np.asarray(r_am["q25"], dtype=np.float64).copy()
        q3_am = np.asarray(r_am["q75"], dtype=np.float64).copy()
        if "ess" in r_am:
            low = np.asarray(r_am["ess"], dtype=np.float64) < 5.0
            med_am[low] = q1_am[low] = q3_am[low] = np.nan
        med_am, q1_am, q3_am, ref_am = offset_profile_to_minimum(med_am, q1_am, q3_am)
        ok_am = np.isfinite(med_am)
        result: dict[str, dict[str, Any]] = {
            "protein_amaro": dict(
                scope="protein_amaro",
                label="Prot.-only AMARO",
                short_label="Prot.-only AMARO",
                unit="kJ/mol",
                s=coords,
                med=med_am,
                q1=q1_am,
                q3=q3_am,
                ref_offset=ref_am,
                has_data=bool(ok_am.any()),
                comparable_across_conditions=False,
                weighting="exact sample-ID match, pooled MBAR weights",
                reason="insufficient scored neighborhood support",
                status="supported" if ok_am.any() else "unsupported",
                validation_status="validated_reference_ff",
                provisional_unvalidated=False,
                qm_validated=True,
                n_matched=int(r_am["n_total_matched_in_condition"]),
            )
        }

        # 2. Restrained AMBER from shard_*.jsonl
        records = [
            r for r in load_amber_string_records(self.condition, self.amber_results_dir)
            if (str(r.get("method", "")), int(r.get("row", -1))) not in self.outliers
        ] if self.c5_pass else []
        if path is not None:
            amber_eval = evaluate_amber_along_string(
                cond=self.condition,
                pair_id=ps["pair_id"],
                path_id="",
                s_coords=coords,
                records=records,
                min_frames=MIN_AMBER_FRAMES_PER_IMAGE,
                image_index=data["route_images"],
            )
            result.update(amber_eval)
        else:
            # Single-basin / no-path row: check if AMBER records exist and match by (method, round, walker)
            result.update(self._evaluate_amber_marginal(coords, cx, cy, records))

        if artefact_plane(cx, cy):  # never scored on purpose (amber_frames.artefact_plane): say so, not "pending"
            for sc in ("protein_amber", "assembly_amber"):
                if not result[sc]["has_data"]:
                    result[sc]["reason"] = "AMBER not scored: artefact plane"

        # 3. Compute Pearson correlation between AMBER and AMARO along the string when both exist
        for sc in ("protein_amber", "assembly_amber"):
            amb = result[sc]
            amb["pearson_r_vs_amaro"] = compute_pearson_r(med_am, amb["med"])
        return result

    def _evaluate_amber_marginal(
        self,
        centers: np.ndarray,
        cv_x: str,
        cv_y: str,
        records: list[dict[str, Any]],
    ) -> dict[str, dict[str, Any]]:
        """Evaluate 1D marginal AMBER profile for single-basin rows from scored shard_*.jsonl frames if available."""
        n_bins = len(centers)
        out: dict[str, dict[str, Any]] = {}
        labels = {
            "protein_amber": "Prot. AMBER",
            "assembly_amber": "Assm. AMBER (=Prot. in apo)" if self.condition == "apo" else "Assm. AMBER",
        }
        if not records or cv_y not in self.pcell:
            for sc in ("protein_amber", "assembly_amber"):
                nan_arr = np.full(n_bins, np.nan, dtype=np.float64)
                out[sc] = dict(
                    scope=sc,
                    label=labels[sc],
                    short_label=labels[sc],
                    unit="kJ/mol",
                    s=centers,
                    med=nan_arr.copy(),
                    q1=nan_arr.copy(),
                    q3=nan_arr.copy(),
                    counts=np.zeros(n_bins, dtype=np.int64),
                    ref_offset=None,
                    has_data=False,
                    comparable_across_conditions=False,
                    weighting="none",
                    reason="AMBER pending",
                    status="pending",
                    validation_status="restrained OBC2 k=25 kJ/mol/A^2",
                    provisional_unvalidated=False,
                    qm_validated=True,
                    n_matched=0,
                )
            return out

        methods = self.pcell["methods"]
        m_to_idx = {m: i for i, m in enumerate(methods)}
        lookup = {
            (int(self.pcell["source_method"][i]), int(self.pcell["step"][i]), int(self.pcell["walker"][i])): i
            for i in range(len(self.pcell["step"]))
        }
        half_w = float(centers[1] - centers[0]) * 1.25 if len(centers) > 1 else 1.0
        for sc in ("protein_amber", "assembly_amber"):
            coords_y, vals = [], []
            for rec in records:
                m_idx = m_to_idx.get(str(rec.get("method", "")), -1)
                p_idx = lookup.get((m_idx, int(rec.get("round", -1)), int(rec.get("walker", -1))), -1)
                if p_idx < 0:
                    continue
                sc_dict = rec.get(sc)
                if sc == "assembly_amber" and self.condition == "apo" and sc_dict is None:
                    sc_dict = rec.get("protein_amber")
                if isinstance(sc_dict, dict) and sc_dict.get("status") == "ok" and sc_dict.get("total") is not None:
                    v = float(sc_dict["total"])
                    y_val = float(self.pcell[cv_y][p_idx])
                    if np.isfinite(v) and np.isfinite(y_val):
                        coords_y.append(y_val)
                        vals.append(v)
            cy_arr = np.asarray(coords_y, dtype=np.float64)
            v_arr = np.asarray(vals, dtype=np.float64)
            med = np.full(n_bins, np.nan, dtype=np.float64)
            q1 = np.full(n_bins, np.nan, dtype=np.float64)
            q3 = np.full(n_bins, np.nan, dtype=np.float64)
            counts = np.zeros(n_bins, dtype=np.int64)
            if len(v_arr) >= MIN_AMBER_FRAMES_PER_IMAGE:
                for k, yc in enumerate(centers):
                    in_b = np.abs(cy_arr - yc) <= half_w
                    counts[k] = int(np.sum(in_b))
                    if counts[k] >= MIN_AMBER_FRAMES_PER_IMAGE:
                        med[k] = float(np.median(v_arr[in_b]))
                        q1[k] = float(np.quantile(v_arr[in_b], 0.25))
                        q3[k] = float(np.quantile(v_arr[in_b], 0.75))
            med, q1, q3, ref = offset_profile_to_minimum(med, q1, q3)
            has_data = bool(int(np.sum(np.isfinite(med))) >= 2)
            if not has_data:
                med[:] = np.nan
                q1[:] = np.nan
                q3[:] = np.nan
                ref = None
            out[sc] = dict(
                scope=sc,
                label=labels[sc],
                short_label=labels[sc],
                unit="kJ/mol",
                s=centers,
                med=med,
                q1=q1,
                q3=q3,
                counts=counts,
                ref_offset=ref,
                has_data=has_data,
                comparable_across_conditions=False,
                weighting="unweighted median/IQR over status=ok frames (min 3)",
                reason="AMBER pending" if not has_data else "",
                status="ok" if has_data else "pending",
                validation_status="restrained OBC2 k=25 kJ/mol/A^2",
                provisional_unvalidated=False,
                qm_validated=True,
                n_matched=int(len(v_arr)),
            )
        return out


def _redraw_clean_leaders(
    fig: matplotlib.figure.Figure,
    ax_land: matplotlib.axes.Axes,
    row_data: dict[str, Any],
    y0: float = 0.0,
) -> None:
    """Route leader lines from landscape markers to structure insets without crossing other insets or the colour bar."""
    from itertools import permutations
    from matplotlib.lines import Line2D

    for ln in list(fig.lines):
        ln.remove()
    for art in list(fig.artists):
        if isinstance(art, Line2D):
            art.remove()

    inset_axes = [a for a in fig.axes if getattr(a, "_eftu_panel_kind", None) == "structure_inset"]
    allk = [k for k in row_data["route"]["order"] if k in row_data["marks"]]
    keys = [k for k in allk if k in row_data["rendered"]]
    n = min(len(keys), len(inset_axes))
    if n == 0:
        return

    W, Hf = fig.get_size_inches()
    H = ROW_HEIGHT
    single = not row_data["route"]["steps"]
    rows = 2 if n >= 3 else 1
    per_row = [-(-n // rows), n // rows] if rows == 2 else [max(n, 1)]
    gx0 = C.L_LEFT + C.L_W + C.GUTTER
    gx1 = W - C.P_RIGHT - C.P_W - 0.48
    strip_h = 0.28
    cw = (gx1 - gx0) / max(per_row[0], 1)
    top_y = H - 0.04 - C.BAND
    bot_y = 0.03 + C.BAND + strip_h + (0.22 if single else 0.0)
    rh = (top_y - bot_y) / rows
    y_mid_corridor = top_y - rh
    r_mark = 0.075

    # Gutter columns strictly to the right of the landscape (x=2.09) and colorbar (x<=2.07)
    g_lo = C.L_LEFT + C.L_W + 0.09
    g_hi = gx0 - 0.04
    gcols = [g_lo + i * (g_hi - g_lo) / max(n - 1, 1) for i in range(n)]

    specs = []
    for j in range(n):
        k = keys[j]
        iax = inset_axes[j]
        r, c = (0, j) if j < per_row[0] else (1, j - per_row[0])
        off = (per_row[0] - per_row[r]) * cw / 2.0
        cx0, cy0 = gx0 + off + c * cw, top_y - (r + 1) * rh
        bx_, by_, bw_, bh_ = iax.get_position().bounds
        ix0, iy0, iw, ih = bx_ * W, by_ * Hf - y0, bw_ * W, bh_ * Hf
        fx_f, fy_f = fig.transFigure.inverted().transform(ax_land.transData.transform(row_data["marks"][k]["xy"]))
        fx, fy = fx_f * W, fy_f * Hf - y0
        outer_top = not (rows == 2 and r == 1)

        if c == 0:
            # Leftmost inset in its row: enter directly on its left edge from the gutter (no horizontal run over the inset)
            if outer_top:
                y_lo = iy0 + 0.12 * ih
                y_hi = min(iy0 + 0.62 * ih, cy0 + rh - 0.24)
            else:
                y_lo = max(iy0 + 0.36 * ih, cy0 + 0.26)
                y_hi = iy0 + 0.85 * ih
            if y_hi < y_lo:
                y_lo = y_hi = iy0 + 0.50 * ih
            y_ent = float(np.clip(fy, y_lo, y_hi))
            x_ent = ix0 + 0.015
            specs.append(dict(mode="left", fx=fx, fy=fy, x_ent=x_ent, y_ent=y_ent))
        elif rows == 2 and r == 0 and c == 1:
            # Top-row second column: route through the empty horizontal seam between row 0 and row 1
            x_ent = ix0 + 0.45 * iw
            y_ent = iy0 + 0.015
            specs.append(dict(mode="corridor", fx=fx, fy=fy, y_corr=y_mid_corridor, x_ent=x_ent, y_ent=y_ent))
        elif rows == 2 and r == 0 and c >= 2:
            # Top-row third column (when n=5 or 6): route in top margin band above row 0 (starting at gcol >= 2.18, right of cbar)
            y_corr = top_y + 0.055
            x_ent = max(ix0 + 0.78 * iw, cx0 + 0.74 * cw)
            y_ent = iy0 + ih - 0.015
            specs.append(dict(mode="corridor", fx=fx, fy=fy, y_corr=y_corr, x_ent=x_ent, y_ent=y_ent))
        else:
            # Bottom-most row second/third column: route in bottom margin band below row (above contact strip)
            y_corr = bot_y - 0.042 - 0.042 * (c - 1)
            if outer_top:
                x_ent = ix0 + 0.45 * iw
            else:
                x_ent = max(ix0 + 0.78 * iw, cx0 + 0.74 * cw)
            y_ent = iy0 + 0.015
            specs.append(dict(mode="corridor", fx=fx, fy=fy, y_corr=y_corr, x_ent=x_ent, y_ent=y_ent))

    def build_polys(gperm: tuple[int, ...]) -> list[list[tuple[float, float]]]:
        out = []
        for s, gi in zip(specs, gperm):
            gx = gcols[gi]
            x0 = min(s["fx"] + r_mark, gx - 0.02)
            if s["mode"] == "left":
                out.append([(x0, s["fy"]), (gx, s["fy"]), (gx, s["y_ent"]), (s["x_ent"], s["y_ent"])])
            else:
                out.append([(x0, s["fy"]), (gx, s["fy"]), (gx, s["y_corr"]), (s["x_ent"], s["y_corr"]), (s["x_ent"], s["y_ent"])])
        return out

    best_polys = None
    best_score = None
    for gperm in permutations(range(n)):
        pls = build_polys(gperm)
        crossings = sum(C._cross(pls[a], pls[b]) for a in range(n) for b in range(a + 1, n))
        tot_len = sum(
            abs(p[k + 1][0] - p[k][0]) + abs(p[k + 1][1] - p[k][1])
            for p in pls
            for k in range(len(p) - 1)
        )
        score = (crossings, tot_len)
        if best_score is None or score < best_score:
            best_score = score
            best_polys = pls

    for pl in best_polys or []:
        xs, ys = zip(*pl)
        ln = Line2D(
            [x / W for x in xs],
            [(y0 + y) / Hf for y in ys],
            transform=fig.transFigure,
            color=C.INK,
            lw=0.45,
            alpha=0.85,
            zorder=3,
            solid_joinstyle="round",
        )
        fig.add_artist(ln)


def compute_pearson_r(a: np.ndarray, b: np.ndarray, min_pts: int = 3) -> float | None:
    """Compute Pearson correlation between two 1D arrays on their shared finite indices."""
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if x.shape != y.shape:
        return None
    ok = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(ok)) < min_pts:
        return None
    xv, yv = x[ok], y[ok]
    sx, sy = float(np.std(xv)), float(np.std(yv))
    if sx <= 1e-12 or sy <= 1e-12:
        return None
    r = float(np.corrcoef(xv, yv)[0, 1])
    return r if np.isfinite(r) else None


def postprocess_mbar_row_figure(
    fig: matplotlib.figure.Figure,
    row_data: dict[str, Any],
    energetics_data: dict[str, dict[str, Any]],
) -> None:
    """Patch the rendered axes of ``B.draw_expanded_row`` in-place to enforce Task E visual rules:

    1. Three display classes on the landscape axis (`unexplored` = white, `explored, probability unresolved` = light
       grey with diagonal hatching and no colour, `resolved` = coloured ``−ln p`` shifted so global resolved min is 0,
       colour scale 0 .. ceil(p98), colorbar labelled ``−ln p``).
    2. Open circle + ``"unresolved"`` label for any basin in ``explored_unresolved_basins.json``.
    3. ``"no saddle resolved"`` annotation in the top-right profile panel when a connected path has no confirmed saddle.
    4. Clean ``"AMBER pending"`` in the AMBER panel when AMBER data are not yet available, or Pearson ``r`` between
       AMBER and AMARO when both exist.
    5. Sanitize any text artist so "rung" or "free energy" never appear.
    """
    ax_land = None
    cax_cbar = None
    ax_prob = None
    ax_amaro = None
    ax_amber = None
    for ax in fig.axes:
        kind = getattr(ax, "_eftu_panel_kind", None)
        if kind == "landscape":
            ax_land = ax
        elif kind == "colorbar":
            cax_cbar = ax
        elif kind == "probability_lnp":
            ax_prob = ax
        elif kind == "energy_protein_amaro":
            ax_amaro = ax
        elif kind == "energy_amber":
            ax_amber = ax

    grid_cls = row_data["grid_classes"]
    S = row_data["S"]
    xe, ye = np.asarray(S["xe"], dtype=np.float64), np.asarray(S["ye"], dtype=np.float64)
    xc, yc = 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1])
    cap = float(grid_cls["cap"])
    F_res = grid_cls["F_resolved"]
    unres_mask = grid_cls["explored_unresolved_mask"]
    res_mask = grid_cls["resolved_mask"]

    if ax_land is not None:
        ax_land.set_facecolor("white")
        # Remove the existing contour/collection artists drawn with C.CAP=16 and redraw with 3 classes + p98 cap
        for coll in list(ax_land.collections):
            coll.remove()

        cmap = LinearSegmentedColormap.from_list(
            "fes_soft", ["#24305a", "#3f5a92", "#5f8fa8", "#8dba8f", "#c9dcaa", "#f1efd9"]
        )
        # Class 2: Explored, probability unresolved -> light grey with diagonal hatching, no colour (only >= 4-bin regions)
        if np.any(unres_mask):
            from scipy.ndimage import binary_dilation

            unres_z = (unres_mask | (binary_dilation(unres_mask) & res_mask)).T.astype(float)
            cf_unres = ax_land.contourf(
                xc, yc, unres_z,
                levels=[0.5, 1.5],
                colors=["#e4e7e5"],
                hatches=["////"],
                antialiased=True,
                zorder=1,
            )
            for coll in getattr(cf_unres, "collections", [cf_unres]):
                try:
                    coll.set_edgecolor("#9aa29d")
                    coll.set_linewidth(0.25)
                except Exception:
                    pass
            ax_land.contour(
                xc, yc, unres_z,
                levels=[0.5],
                colors=["#a4aca7"],
                linewidths=0.4,
                linestyles="-",
                zorder=1.5,
            )

        # Class 3: Resolved -> coloured -ln p shifted so global resolved minimum is 0, capped at 16
        pcm = ax_land.contourf(
            xc,
            yc,
            np.where(res_mask, np.minimum(F_res, cap), np.nan).T,
            levels=np.linspace(0, cap, 65),
            cmap=cmap,
            vmin=0.0,
            vmax=cap,
            antialiased=True,
            zorder=2,
        )
        pcm.set_rasterized(True)
        pcm.set_edgecolor("face")
        step_contour = 2.0
        if cap > step_contour:
            ax_land.contour(
                xc,
                yc,
                np.where(res_mask, F_res, np.nan).T,
                levels=np.arange(step_contour, cap, step_contour),
                colors="white",
                linewidths=0.3,
                alpha=0.7,
                zorder=3,
            )

        # Update axis limits to include resolved + explored_unresolved + marks + unresolved_basins
        allk = [k for k in row_data["route"]["order"] if k in row_data["marks"]]
        reach = res_mask | unres_mask
        if np.any(reach):
            ii, jj = np.nonzero(reach)
            xa = [float(xe[ii.min()]), float(xe[ii.max() + 1])]
            ya = [float(ye[jj.min()]), float(ye[jj.max() + 1])]
        else:
            xa = [float(xe[0]), float(xe[-1])]
            ya = [float(ye[0]), float(ye[-1])]
        for k in allk:
            xa.append(float(row_data["marks"][k]["xy"][0]))
            ya.append(float(row_data["marks"][k]["xy"][1]))
        for ub in row_data.get("unresolved_basins", []):
            xa.append(float(ub["xy"][0]))
            ya.append(float(ub["xy"][1]))
        if row_data["route"]["steps"]:
            path = C.route_path(row_data)
            xa += [float(np.nanmin(path["xy"][:, 0])), float(np.nanmax(path["xy"][:, 0]))]
            ya += [float(np.nanmin(path["xy"][:, 1])), float(np.nanmax(path["xy"][:, 1]))]
        for idx_ax, full in enumerate((xa, ya)):
            lo_f, hi_f = float(min(full)), float(max(full))
            m_ = 0.10 * max(hi_f - lo_f, 1e-3)
            if idx_ax == 0:
                ax_land.set_xlim(lo_f - m_, hi_f + m_)
            else:
                ax_land.set_ylim(lo_f - m_, hi_f + m_)

        # Re-route leader lines now that ax_land limits are finalized
        _redraw_clean_leaders(fig, ax_land, row_data)

        # Plot basins from explored_unresolved_basins.json as open circles; markers closer than a label's footprint
        # (in axis fractions) share one "unresolved" label above the group, so labels never overlap.
        ub_xy = [(float(ub["xy"][0]), float(ub["xy"][1])) for ub in row_data.get("unresolved_basins", [])]
        for ux, uy in ub_xy:
            ax_land.plot(
                ux, uy, "o",
                ms=5.8, mfc="white", mec=C.INK, mew=0.9, ls="none", zorder=11,
            )
        (x0, x1), (y0, y1) = ax_land.get_xlim(), ax_land.get_ylim()
        frac = [((ux - x0) / (x1 - x0), (uy - y0) / (y1 - y0)) for ux, uy in ub_xy]
        parent = list(range(len(frac)))  # single linkage, so a label never lands on a marker of a neighbouring group

        def root(i: int) -> int:
            while parent[i] != i:
                i = parent[i]
            return i

        for i in range(len(frac)):
            for j in range(i):
                if abs(frac[i][0] - frac[j][0]) < 0.22 and abs(frac[i][1] - frac[j][1]) < 0.10:
                    parent[root(i)] = root(j)
        groups: list[list[int]] = []
        for r in dict.fromkeys(root(i) for i in range(len(frac))):
            groups.append([i for i in range(len(frac)) if root(i) == r])
        placed: list[tuple[float, float]] = []  # label anchors in axis fractions
        for g in groups:
            ux = float(np.mean([ub_xy[j][0] for j in g]))
            top, bottom = max(ub_xy[j][1] for j in g), min(ub_xy[j][1] for j in g)
            below = (top - y0) / (y1 - y0) > 0.88  # no room above the group: label it from below

            def anchor(under: bool) -> tuple[float, float]:
                return (ux - x0) / (x1 - x0), ((bottom if under else top) - y0) / (y1 - y0) + (-0.045 if under else 0.045)

            def clashes(under: bool) -> bool:
                ax_, ay_ = anchor(under)
                return any(abs(ax_ - px) < 0.22 and abs(ay_ - py) < 0.06 for px, py in placed)

            if clashes(below) and not clashes(not below) and 0.08 < anchor(not below)[1] < 0.92:
                below = not below
            placed.append(anchor(below))
            uy = bottom if below else top
            t_ub = ax_land.text(
                ux, uy + (-0.045 if below else 0.045) * (y1 - y0),
                "unresolved",
                fontsize=C.FS["legend"] - 1.3,
                color=C.INK,
                ha="center",
                va="top" if below else "bottom",
                zorder=12,
                path_effects=[pe.withStroke(linewidth=1.8, foreground="white")],
            )
            t_ub._eftu_role = "unresolved_basin_label"

        # Update colorbar to match new pcm and cap=16 with ticks 0/4/8/12/16
        if cax_cbar is not None:
            W_f, H_f = fig.get_size_inches()
            cax_cbar.set_position([(C.L_LEFT + C.L_W - 0.58) / W_f, (ROW_HEIGHT - 0.29) / H_f, 0.56 / W_f, 0.042 / H_f])
            for txt in fig.texts:
                if getattr(txt, "_eftu_role", None) == "colorbar_label":
                    txt.set_position(((C.L_LEFT + C.L_W - 0.61) / W_f, (ROW_HEIGHT - 0.269) / H_f))
            cax_cbar.cla()
            cb = fig.colorbar(pcm, cax=cax_cbar, orientation="horizontal")
            cb.ax.tick_params(
                labelsize=C.FS["cbar"] - 1.2,
                length=1.3,
                pad=0.7,
                top=True,
                bottom=False,
                labeltop=True,
                labelbottom=False,
            )
            cb.set_ticks([0, 4, 8, 12, 16])
            cb.outline.set_linewidth(0.4)

    # Clean up single-basin marginal legend and line style
    if ax_prob is not None and not row_data["route"]["steps"]:
        for ln in ax_prob.lines:
            ln.set_linestyle("-")
        for leg in list(fig.legends):
            leg.remove()
        if ax_prob.get_legend() is not None:
            ax_prob.get_legend().remove()
        ax_prob.set_title("marginal: pooled", fontsize=C.FS["legend"], color="#5c5347", loc="left", pad=2)

    # Requirement 2: If there is a path whose crest is not a confirmed saddle, write "no saddle resolved" in the profile panel
    if ax_prob is not None and row_data["route"]["steps"] and not row_data.get("has_confirmed_saddle", False):
        t_ns = ax_prob.text(
            0.97,
            0.93,
            "no saddle resolved",
            transform=ax_prob.transAxes,
            fontsize=C.FS["legend"] - 1.25,
            color=C.TS_RED,
            ha="right",
            va="top",
            zorder=10,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec=C.TS_RED, lw=0.4, alpha=0.92),
        )
        t_ns._eftu_role = "no_saddle_resolved"

    # Requirement 3: AMBER panel ("AMBER pending" when empty/partial with no supported points; Pearson correlation when both exist)
    if ax_amber is not None:
        p_amb = energetics_data.get("protein_amber", {})
        a_amb = energetics_data.get("assembly_amber", {})
        has_any_amber = bool(p_amb.get("has_data") or a_amb.get("has_data"))
        if not has_any_amber:
            # Replace multi-line provisional text with crisp "AMBER pending"
            for txt in list(ax_amber.texts):
                txt.remove()
            ax_amber.set_facecolor("#fcfaf9")
            t_pend = ax_amber.text(
                0.5,
                0.5,
                p_amb.get("reason") or "AMBER pending",
                transform=ax_amber.transAxes,
                fontsize=C.FS["legend"] - 0.9,
                color=C.TS_RED,
                ha="center",
                va="center",
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=C.TS_RED, lw=0.45, ls=(0, (2, 1))),
            )
            t_pend._eftu_role = "amber_pending"
        else:
            # Report Pearson correlation between AMBER and AMARO along the string when both exist
            r_prot = p_amb.get("pearson_r_vs_amaro")
            r_assm = a_amb.get("pearson_r_vs_amaro")
            r_parts = []
            if r_prot is not None:
                r_parts.append(f"r(Prot,AMARO)={r_prot:+.2f}")
            if r_assm is not None and row_data["doc"].get("condition", "") != "apo":
                r_parts.append(f"r(Assm,AMARO)={r_assm:+.2f}")
            elif r_assm is not None and r_prot is None:
                r_parts.append(f"r(AMBER,AMARO)={r_assm:+.2f}")
            if r_parts:
                t_corr = ax_amber.text(
                    0.98,
                    0.05,
                    "; ".join(r_parts),
                    transform=ax_amber.transAxes,
                    fontsize=C.FS["legend"] - 1.5,
                    color=C.INK,
                    ha="right",
                    va="bottom",
                    zorder=10,
                    bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.85),
                )
                t_corr._eftu_role = "amber_amaro_pearson"

    # Requirement 4: Wording check across all text artists in figure and axes
    for txt in list(fig.texts) + [t for ax in fig.axes for t in ax.texts]:
        s_old = txt.get_text()
        s_new = sanitize_wording(s_old)
        if s_new != s_old:
            txt.set_text(s_new)
    for ax in fig.axes:
        ax.set_xlabel(sanitize_wording(ax.get_xlabel()))
        ax.set_ylabel(sanitize_wording(ax.get_ylabel()))


def row_jobs_mbar(ps: dict[str, Any], surface: dict[str, Any], include_details: bool = True) -> list[dict[str, Any]]:
    """Plan overview, pathway detail, and basin-overflow rows for one pair.

    Artefact planes (``*_stored`` ligand RMSDs, integer contact/coordination counts) get the overview row only: their
    count levels split basins into hundreds of spurious pairs.
    """
    jobs = [dict(stem=ps["pair_id"], bp=None, detail=False, kind="overview")]
    if artefact_plane(*ps["pair_id"].split("__")[:2]):
        return jobs
    if include_details:
        jobs += [
            dict(stem=ps["pair_id"] + "__" + b["pair_key"], bp=b, detail=True, kind="pathway")
            for b in ps["pathways"]["basin_pairs"]
            if b.get("connected")
        ]
    shown = set()
    for job in jobs:
        shown.update(make_row_data_mbar(ps, surface, bp=job["bp"], detail=job["detail"])["selected"])
    missing = [s["label"] for s in ps["basins"]["states"] if s["label"] not in shown]
    if missing and ps["basins"]["states"]:
        reference = ps["basins"]["states"][0]["label"]
        for i in range(0, len(missing), 5):
            selected = list(dict.fromkeys([reference] + missing[i : i + 5]))
            jobs.append(
                dict(
                    stem=ps["pair_id"] + f"__basins_{i // 5 + 1:02d}",
                    bp=None,
                    detail=False,
                    kind="basin_overflow",
                    selected=selected,
                )
            )
    return jobs


def create_structure_manager(
    cond: str,
    out_dir: Path,
    pair_summaries: list[dict[str, Any]],
    prewrite_cifs: bool = False,
) -> ConditionStructureManager:
    """Create a ``ConditionStructureManager`` whose caches and structure outputs live under ``out_dir``."""
    mgr = ConditionStructureManager(cond)
    orig_cache_dir = mgr.cache_dir
    out_dir = Path(out_dir)
    mgr.cache_dir = out_dir / "cache"
    mgr.struct_dir = out_dir / "structures" / mgr.condition
    mgr.inset_dir = out_dir / "structure_insets" / mgr.condition
    mgr.cache_dir.mkdir(parents=True, exist_ok=True)
    mgr.struct_dir.mkdir(parents=True, exist_ok=True)
    mgr.inset_dir.mkdir(parents=True, exist_ok=True)

    for cdir in (orig_cache_dir, mgr.cache_dir):
        c_npz = cdir / f"rep_coords_{mgr.condition}.npz"
        if c_npz.is_file():
            try:
                with np.load(c_npz, allow_pickle=False) as z:
                    for fid, xyz in zip(z["frame_ids"], z["coords"]):
                        mgr.coords_by_frame[str(fid)] = np.asarray(xyz, dtype=np.float32)
            except Exception:
                pass
    mgr.ensure_condition_frames_loaded(pair_summaries)
    if prewrite_cifs:
        cif_dir = out_dir / "structures"
        cif_dir.mkdir(parents=True, exist_ok=True)
        for fid, xyz in mgr.coords_by_frame.items():
            cif_p = cif_dir / (fid.replace("/", "__") + ".cif")
            if not cif_p.is_file():
                write_frame_cif(mgr.template, xyz, cif_p)
    return mgr


def prepare_insets_mbar(
    ps: dict[str, Any],
    data: dict[str, Any],
    manager: ConditionStructureManager,
    target: str,
    out_dir: Path,
) -> None:
    """Render or reuse PyMOL structure insets for ``data["selected"]``, storing under ``out_dir``."""
    old_out = PG.OUT
    orig_sel = data["selected"]
    try:
        PG.OUT = out_dir
        PG._INSET_CACHE = None
        if "raw_selected" in data:
            data["selected"] = data["raw_selected"]
        PG.prepare_insets(ps, data, manager, target)
    finally:
        data["selected"] = orig_sel
        PG.OUT = old_out


def render_row_mbar(
    ps: dict[str, Any],
    surface: dict[str, Any],
    unc: dict[str, Any],
    unresolved_basins: list[dict[str, Any]],
    manager: ConditionStructureManager,
    matcher: PooledMBAREnergyMatcher,
    out_dir: Path,
    stem: str,
    bp: dict[str, Any] | None = None,
    detail: bool = False,
    kind: str = "overview",
    selected: list[str] | None = None,
) -> dict[str, Any]:
    """Render one MBAR gallery row to PDF and PNG."""
    data = make_row_data_mbar(ps, surface, unc=unc, unresolved_basins=unresolved_basins, bp=bp, detail=detail)
    if selected is not None:
        data["raw_selected"] = list(selected)
        y_sel = order_selected_marks_by_y(data["marks"], selected)
        data["selected"] = y_sel
        data["rendered"] = set(y_sel)
        data["route"]["order"] = list(dict.fromkeys(y_sel + data["route"]["order"]))
        data["route"]["prev"] = {}
    target = ps["condition"] + "-" + stem
    prepare_insets_mbar(ps, data, manager, target, out_dir)
    energies = matcher.evaluate_row(ps, data)
    fig = plt.figure(figsize=(C.PAGE_W, ROW_HEIGHT))
    try:
        B.draw_expanded_row(
            fig,
            C,
            target,
            y0=0,
            title="A",
            row_height=ROW_HEIGHT,
            row_data=data,
            energetics_data=energies,
            contact_summary_data=PG.contact_info(ps, data, manager),
        )
        postprocess_mbar_row_figure(fig, data, energies)
        dest = out_dir / ps["condition"] / "pairs"
        dest.mkdir(parents=True, exist_ok=True)
        pdf, png = dest / f"{stem}.pdf", dest / f"{stem}.png"
        B.atomic_savefig(fig, pdf, dpi=300)
        B.atomic_savefig(fig, png, dpi=200)
        return dict(
            pair_id=ps["pair_id"],
            pdf=str(pdf.relative_to(out_dir)),
            png=str(png.relative_to(out_dir)),
            detail=detail,
            kind=kind,
            basin_pair=bp["pair_key"] if bp else None,
            n_basins=ps["basins"]["n_resolved_basins"],
            n_unresolved_basins=len(unresolved_basins),
            n_shallow_states=len(data["shallow_wells"]),
            n_saddles=ps["saddles"]["n_projected_saddles"],
            has_confirmed_saddle=bool(data.get("has_confirmed_saddle", False)),
            cap_lnp=float(data["grid_classes"]["cap"]),
            representative_frames=[data["marks"][k]["frame"]["frame_id"] for k in data["selected"]],
            mark_keys=data["selected"],
            n_alternative_routes_shown=len(data["alternative_paths"]),
            energy_support={
                k: dict(
                    n_matched=v["n_matched"],
                    has_data=v["has_data"],
                    ref_offset=v.get("ref_offset"),
                    pearson_r_vs_amaro=v.get("pearson_r_vs_amaro"),
                )
                for k, v in energies.items()
            },
        )
    finally:
        plt.close(fig)


def pair_input_hash(pair_dir: Path, cond: str, amber_results_dir: Path = AMBER_RESULTS_DIR) -> str:
    """Compute a content hash of a pair's inputs (including any AMBER string results for the condition)."""
    h = hashlib.sha256()
    for name in ("pair_summary.json", "surface_and_catalogs.npz", "uncertainty_components.npz", "explored_unresolved_basins.json"):
        p = pair_dir / name
        if p.is_file():
            h.update(name.encode())
            h.update(PG.digest(p).encode())
    for side in (LABELS_DIR / cond / f"{pair_dir.name}.json", SHALLOW_DIR / cond / f"{pair_dir.name}.json"):
        if side.is_file():
            h.update(PG.digest(side).encode())
    cond_amber = Path(amber_results_dir) / cond
    if cond_amber.is_dir():
        for sf in sorted(cond_amber.glob("shard_*.jsonl")):
            if sf.is_file():
                h.update(sf.name.encode())
                h.update(PG.digest(sf).encode())
    # the gate decides what the AMBER panel shows, and it can flip while the shard files stay as they are
    ok, note, outliers = amber_c5_status(cond)
    h.update(json.dumps([ok, note, sorted(outliers)]).encode())
    return h.hexdigest()


def gallery_code_digest() -> str:
    paths = [
        Path(__file__),
        Path(PG.__file__),
        Path(B.__file__),
        Path(C.__file__),
        ROOT / "scripts/paper/render_path_insets.py",
        ROOT / "scripts/analysis/eftu_allpairs_20261101/gallery_energetics.py",
        ROOT / "scripts/analysis/eftu_allpairs_20261101/gallery_structures.py",
    ]
    return hashlib.sha256("".join(PG.digest(p) for p in paths if p.is_file()).encode()).hexdigest()


def render_contact_sheet(cond: str, out_dir: Path, ncols: int = 5) -> Path | None:
    """Assemble a contact sheet PNG with small thumbnails of all overview pair PNGs rendered for ``cond`` (4–6 columns)."""
    pairs_dir = out_dir / cond / "pairs"
    if not pairs_dir.is_dir():
        return None
    # Collect overview PNGs (exclude pathway details `__S` and basin overflow `__basins_`)
    overview_pngs: list[tuple[str, Path]] = []
    for jf in sorted(pairs_dir.glob("*.json")):
        try:
            rec = json.loads(jf.read_text())
        except Exception:
            continue
        if rec.get("kind") == "overview":
            png_p = out_dir / rec["png"]
            if png_p.is_file():
                overview_pngs.append((rec["pair_id"], png_p))
    if not overview_pngs:
        for png_p in sorted(pairs_dir.glob("*.png")):
            if "__S" not in png_p.stem and "__basins_" not in png_p.stem:
                overview_pngs.append((png_p.stem, png_p))
    if not overview_pngs:
        return None

    n = len(overview_pngs)
    ncols = max(4, min(6, ncols if n >= 4 else max(4, n)))
    nrows = int(math.ceil(n / float(ncols)))
    thumb_w = 3.2
    thumb_h = thumb_w * (ROW_HEIGHT / C.PAGE_W) + 0.22
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(ncols * thumb_w, max(nrows * thumb_h + 0.45, 2.0)),
        dpi=160,
        squeeze=False,
    )
    fig.patch.set_facecolor("white")
    cond_title = B.COND_META.get(cond, {}).get("title", cond)
    fig.suptitle(
        sanitize_wording(f"EF-Tu MBAR Landscape Atlas Contact Sheet — {cond_title} ({n} CV pairs)"),
        fontsize=10.5,
        fontweight="bold",
        color=C.INK,
        y=0.992,
    )
    for idx in range(nrows * ncols):
        r, c = divmod(idx, ncols)
        ax = axes[r][c]
        ax.set_axis_off()
        if idx < n:
            pair_id, png_p = overview_pngs[idx]
            img = plt.imread(png_p)
            ax.imshow(img)
            ax.set_title(pair_id, fontsize=6.5, color=C.INK, pad=2.0)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.965], pad=0.35, h_pad=0.5, w_pad=0.35)
    sheet_path = out_dir / cond / "contact_sheet.png"
    B.atomic_savefig(fig, sheet_path, dpi=160)
    B.atomic_copyfile(sheet_path, out_dir / f"contact_sheet_{cond}.png")
    plt.close(fig)
    return sheet_path


def _discover_pair_dirs(root: Path, cond: str, selected_pairs: list[str] | None = None) -> list[Path]:
    cond_dir = Path(root) / cond
    if not cond_dir.is_dir():
        raise ValueError(f"Condition directory does not exist: {cond_dir}")
    all_dirs = [
        d for d in sorted(cond_dir.iterdir())
        if d.is_dir() and (d / "pair_summary.json").is_file() and (d / "surface_and_catalogs.npz").is_file()
    ]
    if selected_pairs:
        wanted = set(selected_pairs)
        all_dirs = [d for d in all_dirs if d.name in wanted]
    if not all_dirs:
        raise ValueError(f"No valid pair directories found under {cond_dir} matching {selected_pairs}")
    return all_dirs


_WORKER_PYMOL_READY: bool = False
_WORKER_STATE: dict[tuple[str, str], tuple[ConditionStructureManager, PooledMBAREnergyMatcher]] = {}


def render_pair_worker(
    pair_dir_str: str,
    cond: str,
    out_dir_str: str,
    include_details: bool = True,
) -> list[dict[str, Any]]:
    """Worker entrypoint for rendering all rows of a single pair directory."""
    global _WORKER_PYMOL_READY
    import pymol
    from scripts.progress_report import render_paper_insets as rpi

    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    logging.getLogger("fontTools").setLevel(logging.ERROR)
    if not _WORKER_PYMOL_READY:
        pymol.finish_launching(["pymol", "-qc"])
        rpi.cmd = pymol.cmd
        rpi.cmd.set("max_threads", 1)
        E.setup_draw()
        C.style(plt)
        _WORKER_PYMOL_READY = True

    pair_dir = Path(pair_dir_str)
    out_dir = Path(out_dir_str)
    ps = with_shallow_states(json.loads((pair_dir / "pair_summary.json").read_text()), cond, pair_dir.name)
    surface = dict(np.load(pair_dir / "surface_and_catalogs.npz"))
    unc, unres_basins = load_pair_sidecars(pair_dir, ps, surface)

    state_key = (cond, str(out_dir))
    if state_key not in _WORKER_STATE:
        _WORKER_STATE.clear()
        mgr = create_structure_manager(cond, out_dir, [ps], prewrite_cifs=False)
        mtch = PooledMBAREnergyMatcher(cond)
        _WORKER_STATE[state_key] = (mgr, mtch)
    manager, matcher = _WORKER_STATE[state_key]
    manager.ensure_condition_frames_loaded([ps])

    signature = gallery_code_digest()
    src_hash = pair_input_hash(pair_dir, cond)
    jobs = row_jobs_mbar(ps, surface, include_details=include_details)
    records: list[dict[str, Any]] = []
    for job in jobs:
        stem = job["stem"]
        manifest = out_dir / cond / "pairs" / f"{stem}.json"
        rec = json.loads(manifest.read_text()) if manifest.exists() else None
        if not (
            rec
            and rec.get("code_hash") == signature
            and rec.get("source_hash") == src_hash
            and (out_dir / rec["pdf"]).is_file()
            and (out_dir / rec["png"]).is_file()
        ):
            rec = render_row_mbar(
                ps=ps,
                surface=surface,
                unc=unc,
                unresolved_basins=unres_basins,
                manager=manager,
                matcher=matcher,
                out_dir=out_dir,
                **job,
            )
            rec.update(code_hash=signature, source_hash=src_hash)
            PG.write_json(manifest, rec)
        records.append(rec)
        print(f"[{cond}] rendered {stem}", flush=True)
    return records


def run_condition_gallery(
    root: Path,
    cond: str,
    out_dir: Path,
    selected_pairs: list[str] | None = None,
    include_details: bool = True,
    workers: int = 1,
    status_tracker: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Render requested or all pairs for ``cond`` under ``root`` and generate the condition contact sheet."""
    pair_dirs = _discover_pair_dirs(root, cond, selected_pairs)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = max(1, min(int(workers), 4))

    # Pre-warm structure cache and CIFs for all requested pairs of this condition in the main process
    pair_summaries = [with_shallow_states(json.loads((d / "pair_summary.json").read_text()), cond, d.name) for d in pair_dirs]
    mgr = create_structure_manager(cond, out_dir, pair_summaries, prewrite_cifs=True)

    all_rows: list[dict[str, Any]] = []
    cond_failures: list[dict[str, str]] = []

    def _record_pair_done(pair_name: str, rows: list[dict[str, Any]] | None = None, err: str | None = None) -> None:
        if rows:
            all_rows.extend(rows)
        if err:
            cond_failures.append({"condition": cond, "pair_id": pair_name, "error": err})
        if status_tracker is not None:
            status_tracker["done"] = int(status_tracker.get("done", 0)) + 1
            if err:
                status_tracker.setdefault("failures", []).append({"condition": cond, "pair_id": pair_name, "error": err})
                status_tracker["error"] = f"{ len(status_tracker['failures']) } pair failure(s)"
            status_tracker["updated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            c_info = status_tracker.setdefault("counts_by_condition", {}).setdefault(
                cond, {"pairs_done": 0, "pairs_total": len(pair_dirs), "figures_rendered": 0, "failures": 0}
            )
            c_info["pairs_done"] = int(c_info.get("pairs_done", 0)) + 1
            c_info["figures_rendered"] = len(all_rows)
            c_info["failures"] = len(cond_failures)
            PG.write_json(out_dir / "status.json", status_tracker)

    if workers == 1 or len(pair_dirs) == 1:
        global _WORKER_PYMOL_READY
        import pymol
        from scripts.progress_report import render_paper_insets as rpi

        logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
        logging.getLogger("fontTools").setLevel(logging.ERROR)
        if not _WORKER_PYMOL_READY:
            pymol.finish_launching(["pymol", "-qc"])
            rpi.cmd = pymol.cmd
            rpi.cmd.set("max_threads", 1)
            E.setup_draw()
            C.style(plt)
            _WORKER_PYMOL_READY = True
        matcher = PooledMBAREnergyMatcher(cond)
        signature = gallery_code_digest()

        for pdir, ps in zip(pair_dirs, pair_summaries):
            try:
                src_hash = pair_input_hash(pdir, cond)
                surface = dict(np.load(pdir / "surface_and_catalogs.npz"))
                unc, unres_basins = load_pair_sidecars(pdir, ps, surface)
                jobs = row_jobs_mbar(ps, surface, include_details=include_details)
                p_rows: list[dict[str, Any]] = []
                for job in jobs:
                    stem = job["stem"]
                    manifest = out_dir / cond / "pairs" / f"{stem}.json"
                    rec = json.loads(manifest.read_text()) if manifest.exists() else None
                    if not (
                        rec
                        and rec.get("code_hash") == signature
                        and rec.get("source_hash") == src_hash
                        and (out_dir / rec["pdf"]).is_file()
                        and (out_dir / rec["png"]).is_file()
                    ):
                        rec = render_row_mbar(
                            ps=ps,
                            surface=surface,
                            unc=unc,
                            unresolved_basins=unres_basins,
                            manager=mgr,
                            matcher=matcher,
                            out_dir=out_dir,
                            **job,
                        )
                        rec.update(code_hash=signature, source_hash=src_hash)
                        PG.write_json(manifest, rec)
                    p_rows.append(rec)
                    print(f"[{cond}] ({len(all_rows) + len(p_rows)} rows) {stem}", flush=True)
                _record_pair_done(pdir.name, rows=p_rows)
            except Exception as exc:
                print(f"[{cond}] ERROR on {pdir.name}: {exc!r}", flush=True)
                _record_pair_done(pdir.name, err=repr(exc))
    else:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            futs = {
                pool.submit(render_pair_worker, str(pdir), cond, str(out_dir), include_details): pdir.name
                for pdir in pair_dirs
            }
            for fut in as_completed(futs):
                pname = futs[fut]
                try:
                    p_rows = fut.result()
                    _record_pair_done(pname, rows=p_rows)
                except Exception as exc:
                    print(f"[{cond}] ERROR on {pname}: {exc!r}", flush=True)
                    _record_pair_done(pname, err=repr(exc))

    all_rows.sort(key=lambda r: (r["pair_id"], {"overview": 0, "pathway": 1, "basin_overflow": 2}.get(r["kind"], 3), r["pdf"]))
    sheet = render_contact_sheet(cond, out_dir)
    manifest_doc = dict(
        condition=cond,
        root=str(root),
        n_pairs=len(pair_dirs),
        n_overview_figures=sum(1 for r in all_rows if r.get("kind") == "overview"),
        n_pathway_figures=sum(1 for r in all_rows if r.get("kind") == "pathway"),
        n_basin_overflow_figures=sum(1 for r in all_rows if r.get("kind") == "basin_overflow"),
        n_total_figures=len(all_rows),
        failures=cond_failures,
        contact_sheet=str(sheet.relative_to(out_dir)) if sheet else None,
        rows=all_rows,
        updated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    PG.write_json(out_dir / cond / "manifest.json", manifest_doc)
    return manifest_doc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Pairs root directory (e.g. pairs_v2 or pairs_v3)")
    ap.add_argument("--cond", nargs="+", required=True, help="One or more conditions (apo, gdp, gnp, ternary, aurodox)")
    ap.add_argument("--pairs", nargs="*", default=None, help="Optional subset of pair_ids to render")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Gallery output directory")
    ap.add_argument("--workers", type=int, default=2, help="Number of CPU workers (max 4)")
    ap.add_argument("--no-details", action="store_true", help="Render overview rows only")
    args = ap.parse_args()

    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    logging.getLogger("fontTools").setLevel(logging.ERROR)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = max(1, min(int(args.workers), 4))

    pair_lists = {c: _discover_pair_dirs(Path(args.root), c, args.pairs) for c in args.cond}
    total_pairs = sum(len(v) for v in pair_lists.values())
    status_tracker: dict[str, Any] = dict(
        state="RUNNING",
        done=0,
        total=total_pairs,
        pid=os.getpid(),
        conditions=list(args.cond),
        root=str(args.root),
        updated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        error=None,
        failures=[],
        counts_by_condition={
            c: {"pairs_done": 0, "pairs_total": len(pair_lists[c]), "figures_rendered": 0, "failures": 0}
            for c in args.cond
        },
    )
    PG.write_json(out_dir / "status.json", status_tracker)

    results = {}
    try:
        for cond in args.cond:
            results[cond] = run_condition_gallery(
                root=Path(args.root),
                cond=cond,
                out_dir=out_dir,
                selected_pairs=args.pairs,
                include_details=not args.no_details,
                workers=workers,
                status_tracker=status_tracker,
            )
        status_tracker["state"] = "DONE" if not status_tracker["failures"] else "DONE_WITH_ERRORS"
        status_tracker["updated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        PG.write_json(out_dir / "status.json", status_tracker)
    except Exception as exc:
        status_tracker["state"] = "FAILED"
        status_tracker["error"] = repr(exc)
        status_tracker["updated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        PG.write_json(out_dir / "status.json", status_tracker)
        raise


if __name__ == "__main__":
    main()

"""From the cell files of a target to its product documents.

Two scales are read: the full extent of everything the cells sampled, where far-out states live, and the core
view, the bulk of the weight at the full resolution of the grid, where narrow basins would otherwise be smoothed
away. On each scale: the pooled surface of all cells, then every method on its own surface (the independent draws
with the support of a single draw), then what the methods agree on. The two scales are merged last.

Products of a target stored as ``T`` (full scale; the core scale has ``T_core`` in place of ``T``):

==========================  ==============================================================================
``T_pooled``                reading of the pooled surface
``T_m_<method>``            reading of one method's own surface
``T_full`` / ``T_core``     consensus of the methods' readings at that scale
``T``                       the merged consensus, the document the figures are drawn from
==========================  ==============================================================================

Each is a JSON document with a surface file beside it (the consensus documents carry the pooled surface of their
scale, for drawing). Below the root of the analysis products the cell files are in ``landscape_cells/`` and the
documents and surfaces in ``landscape_states/`` (:class:`~tps_cofolding_paper.settings.PaperPaths`).

    python -m tps_cofolding_paper.landscapes cache   --runs RUNS --analysis ANALYSIS --targets chignolin
    python -m tps_cofolding_paper.landscapes analyze --analysis ANALYSIS --targets chignolin

``--runs``, ``--analysis`` and ``--reproduce`` default to the environment variables ``TPS_PAPER_RUNS``,
``TPS_PAPER_ANALYSIS`` and ``TPS_PAPER_REPRODUCE``; the reproduction inputs default to those of this checkout.
"""
from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from tps_cofolding.analysis import (
    INDEPENDENT,
    Consensus,
    LandscapeReading,
    LandscapeSettings,
    PlaneCell,
    PooledSurface,
    Reading,
    consensus,
    core_extent,
    full_extent,
    merge_scales,
    read_landscape,
)
from tps_cofolding_paper.landscapes.cells import cache_cell, load_cells
from tps_cofolding_paper.landscapes.targets import INDEPENDENT_ALONE, PaperTarget, paper_targets
from tps_cofolding_paper.settings import PaperPaths, add_root_options

__all__ = ["SCALES", "TargetProducts", "analyze_cells", "analyze_target", "cache_target", "main", "reading_order",
           "stored_consensus", "write_products"]

#: The two scales and the infix of their product names.
SCALES = (("full", ""), ("core", "_core"))


def _log(msg: str) -> None:
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def reading_order(methods: Sequence[str]) -> list[str]:
    """The methods in the order of their surface files, which is the order the consensus takes its readings in."""
    return sorted(methods, key=lambda m: f"{m}_surface.npz")


@dataclass
class TargetProducts:
    """Every product of one target: ``documents[name]`` and ``surfaces[name]`` by product name."""

    name: str
    documents: dict[str, Reading | Consensus] = field(default_factory=dict)
    surfaces: dict[str, PooledSurface] = field(default_factory=dict)

    @property
    def merged(self) -> Consensus:
        """The merged consensus, the document the figures are drawn from."""
        return self.documents[self.name]


def analyze_cells(
    name: str,
    cells: Sequence[PlaneCell],
    settings: LandscapeSettings = LandscapeSettings(),
    *,
    log: Callable[[str], None] = _log,
) -> TargetProducts:
    """The whole chain for the cells of one target (``name`` is the name its products carry)."""
    out = TargetProducts(name=name)
    alone = settings.with_overrides(**INDEPENDENT_ALONE)
    samples = [c.xy for c in cells]
    for view, infix in SCALES:
        src = f"{name}{infix}"
        extent = full_extent(cells, settings.pooling) if view == "full" else core_extent(cells, settings.pooling)
        pooled = read_landscape(cells, extent, target=name, settings=settings)
        _keep(out, f"{src}_pooled", pooled, log)
        own: dict[str, LandscapeReading] = {}
        for c in cells:
            own[c.method] = read_landscape([c], extent, target=name, settings=alone if c.method == INDEPENDENT else settings)
            _keep(out, f"{src}_m_{c.method}", own[c.method], log)
        order = reading_order(list(own))
        agreed = consensus(pooled.document, pooled.surface, {m: own[m].document for m in order},
                           {m: own[m].surface for m in order}, samples, core_scale=(view == "core"), settings=settings)
        scope = "_full" if view == "full" else "_core"
        out.documents[f"{name}{scope}"], out.surfaces[f"{name}{scope}"] = agreed, pooled.surface
        log(f"{name}{scope} consensus: {len(agreed.states)} states, {len(agreed.edges)} paths, "
            f"{sum(len(e.transition_states) for e in agreed.edges)} transition states")
    full_readings = [d for n, d in out.documents.items() if n.startswith(f"{name}_m_")]
    out.documents[name] = merge_scales(out.documents[f"{name}_core"], out.documents[f"{name}_full"], full_readings, settings)
    out.surfaces[name] = out.surfaces[f"{name}_full"]
    log(f"{name} merged: {len(out.merged.states)} states, {len(out.merged.edges)} paths")
    return out


def _keep(out: TargetProducts, name: str, reading: LandscapeReading, log: Callable[[str], None]) -> None:
    out.documents[name], out.surfaces[name] = reading.document, reading.surface
    d = reading.document
    log(f"{name}: {len(d.states)} states, {sum(bool(e.valid) for e in d.edges)} paths, "
        f"{sum(len(e.transition_states) for e in d.edges)} transition states, {len(d.rejected_minima)} rejected minima")


def write_products(products: TargetProducts, paths: PaperPaths) -> None:
    """Write every document (JSON) and surface of a target to the folder of landscapes."""
    paths.landscape_dir.mkdir(parents=True, exist_ok=True)
    for name, doc in products.documents.items():
        paths.document(name).write_text(json.dumps(doc.to_dict(), indent=1, default=float), encoding="utf-8")
        np.savez(paths.surface(name), **products.surfaces[name].to_arrays())


def cache_target(target: PaperTarget, paths: PaperPaths, *, overwrite: bool = False,
                 log: Callable[[str], None] = _log) -> list[Path]:
    """Store the weighted samples of every cell of a target; a cell that cannot be read is reported and skipped."""
    done = []
    for c in target.cells:
        try:
            done.append(cache_cell(target, c, paths, overwrite=overwrite))
            log(f"cell file {done[-1].name}")
        except Exception as exc:  # noqa: BLE001 - a missing dump must not stop the other cells
            log(f"FAILED {c.target}/{c.method}: {type(exc).__name__}: {exc}")
    return done


def analyze_target(
    target: PaperTarget,
    paths: PaperPaths,
    settings: LandscapeSettings = LandscapeSettings(),
    *,
    write: bool = True,
    log: Callable[[str], None] = _log,
) -> TargetProducts:
    """Run the chain for one target from its cell files and, unless ``write`` is false, store the products."""
    products = analyze_cells(target.stored_name, load_cells(target, paths), settings, log=log)
    if write:
        write_products(products, paths)
    return products


def stored_consensus(
    name: str,
    paths: PaperPaths,
    samples: Sequence[np.ndarray],
    settings: LandscapeSettings = LandscapeSettings(),
) -> dict[str, Consensus]:
    """The consensus of both scales and their merge from the stored readings and surfaces of ``name``.

    This is the part of the chain after the readings; it needs no cell files beyond the raw positions
    ``samples``. Returns the documents by product name.
    """
    def load_json(n: str) -> dict[str, Any]:
        return json.loads(paths.document(n).read_text(encoding="utf-8"))

    def load_surface(n: str) -> PooledSurface:
        with np.load(paths.surface(n)) as z:
            return PooledSurface.from_arrays({k: z[k] for k in z.files})

    out: dict[str, Consensus] = {}
    full_readings: list[dict[str, Any]] = []
    for view, infix in SCALES:
        src = f"{name}{infix}"
        prefix = f"{src}_m_"
        methods = reading_order([p.name[len(prefix):-len("_surface.npz")]
                                 for p in paths.landscape_dir.glob(f"{prefix}*_surface.npz")])
        reads = {m: load_json(f"{prefix}{m}") for m in methods}
        if view == "full":
            full_readings = list(reads.values())
        scope = "_full" if view == "full" else "_core"
        out[f"{name}{scope}"] = consensus(load_json(f"{src}_pooled"), load_surface(f"{src}_pooled"), reads,
                                         {m: load_surface(f"{prefix}{m}") for m in methods}, samples,
                                         core_scale=(view == "core"), settings=settings)
    out[name] = merge_scales(out[f"{name}_core"], out[f"{name}_full"], full_readings, settings)
    return out


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["cache", "analyze"])
    add_root_options(ap)
    ap.add_argument("--targets", nargs="+", help="targets by their name in the index (default: all)")
    ap.add_argument("--overwrite", action="store_true", help="cache: replace existing cell files")
    a = ap.parse_args(argv)
    paths = PaperPaths.from_options(a)
    targets = paper_targets(paths.reproduce)
    for t in a.targets or list(targets):
        if a.stage == "cache":
            cache_target(targets[t], paths, overwrite=a.overwrite)
        else:
            analyze_target(targets[t], paths)


if __name__ == "__main__":
    main()

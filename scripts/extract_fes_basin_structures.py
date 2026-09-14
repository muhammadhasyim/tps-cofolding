#!/usr/bin/env python3
"""Pick a representative terminal structure for each resolved FES basin.

Joins local minima on the dumped 2D FES to the nearest sample in
``all_replicas_cv_dump.json`` by the first two CVs, then to the co-temporal
(or latest earlier) ``checkpoints/step_*/structures/`` snapshot via
``(replica_idx, walker_idx)``. Copies the matching mmCIF and writes a
manifest for the Boltz-2 one-page figure leader lines.

Example::

    pixi run python scripts/extract_fes_basin_structures.py \\
        --run-dir outputs/ablation_5x11/chignolin/composite_explore \\
        --out-dir outputs/analysis/basin_reps/chignolin
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import label, minimum_filter

logger = logging.getLogger(__name__)

_STEP_RE = re.compile(r"step_0*(\d+)")
_DEFAULT_MAX_FES_KBT = 12.0


@dataclass(frozen=True)
class ResolvedStructure:
    """One walker snapshot that matches a terminal sample."""

    snapshot_step: int
    cif_path: Path
    coords: np.ndarray
    replica_idx: int
    walker_idx: int


def nearest_sample(
    samples: list[dict[str, Any]],
    cv_xy: tuple[float, float],
) -> dict[str, Any]:
    """Return the sample whose first two CVs are closest to ``cv_xy``.

    Parameters
    ----------
    samples
        Dump ``samples`` rows. Each must carry a length-``>=2`` ``cv`` list.
    cv_xy
        Target point on the dumped 2D plane, same units as the dump CVs.

    Returns
    -------
    dict
        The closest sample row.

    Raises
    ------
    ValueError
        Empty list, or a row without a two-dimensional ``cv``.
    """
    if not samples:
        raise ValueError("samples is empty")
    target = np.asarray(cv_xy, dtype=np.float64).reshape(2)
    best: dict[str, Any] | None = None
    best_d2 = float("inf")
    for row in samples:
        cv = row.get("cv")
        if cv is None or len(cv) < 2:
            raise ValueError("sample is missing a length-2 cv")
        xy = np.asarray(cv[:2], dtype=np.float64)
        d2 = float(np.sum((xy - target) ** 2))
        if d2 < best_d2:
            best_d2 = d2
            best = row
    assert best is not None
    return best


def _count_local_minima(
    fes: np.ndarray,
    *,
    max_fes_kbt: float,
) -> list[tuple[int, int, float]]:
    """Local minima with ``F <= max_fes_kbt`` via a 3x3 neighborhood test."""
    finite = np.isfinite(fes)
    work = np.where(finite, fes, np.inf)
    neigh = minimum_filter(work, size=3, mode="nearest")
    is_min = finite & (work <= neigh + 1e-9) & (work <= float(max_fes_kbt))
    labeled, nlab = label(is_min)
    minima: list[tuple[int, int, float]] = []
    for lab_id in range(1, nlab + 1):
        mask = labeled == lab_id
        vals = work[mask]
        flat_idx = int(np.argmin(vals))
        ys, xs = np.where(mask)
        y, x = int(ys[flat_idx]), int(xs[flat_idx])
        minima.append((y, x, float(work[y, x])))
    minima.sort(key=lambda item: item[2])
    return minima


def basin_minima_from_dump(
    dump: dict[str, Any],
    *,
    max_fes_kbt: float = _DEFAULT_MAX_FES_KBT,
) -> list[dict[str, Any]]:
    """Resolved wells on the pre-baked dump FES.

    ``fes_kbt[y, x]`` is the free energy at ``(grid0[x], grid1[y])``, matching
    ``scripts/fes_structure_report.py``.

    Parameters
    ----------
    dump
        Parsed ``all_replicas_cv_dump.json``.
    max_fes_kbt
        Wells deeper than this cutoff (kBT) are ignored.

    Returns
    -------
    list of dict
        Each item has ``iy``, ``ix``, ``fes_kbt``, and ``cv``.

    Raises
    ------
    ValueError
        Missing ``grid0`` / ``grid1`` / ``fes_kbt``.
    """
    grid0 = dump.get("grid0")
    grid1 = dump.get("grid1")
    fes_raw = dump.get("fes_kbt")
    if grid0 is None or grid1 is None or fes_raw is None:
        raise ValueError("dump missing grid0/grid1/fes_kbt")
    ax0 = np.asarray(grid0, dtype=np.float64)
    ax1 = np.asarray(grid1, dtype=np.float64)
    fes = np.asarray(fes_raw, dtype=np.float64)
    if fes.ndim != 2:
        raise ValueError(f"expected 2D fes_kbt, got shape {fes.shape}")
    out: list[dict[str, Any]] = []
    for iy, ix, energy in _count_local_minima(fes, max_fes_kbt=max_fes_kbt):
        out.append(
            {
                "iy": iy,
                "ix": ix,
                "fes_kbt": energy,
                "cv": [float(ax0[ix]), float(ax1[iy])],
            }
        )
    return out


def _snapshot_steps(run_dir: Path) -> list[tuple[int, Path]]:
    root = Path(run_dir) / "checkpoints"
    if not root.is_dir():
        return []
    found: list[tuple[int, Path]] = []
    for ckpt in root.iterdir():
        match = _STEP_RE.search(ckpt.name)
        if match is None or not ckpt.is_dir():
            continue
        dest = ckpt / "structures"
        if dest.is_dir():
            found.append((int(match.group(1)), dest))
    found.sort(key=lambda item: item[0])
    return found


def _row_in_snapshot(dest: Path, replica_idx: int, walker_idx: int) -> int | None:
    cif = dest / f"r{int(replica_idx):03d}_w{int(walker_idx):03d}.cif"
    npz_path = dest / "all_walkers.npz"
    if npz_path.is_file():
        payload = np.load(npz_path)
        reps = np.asarray(payload["replica_idx"], dtype=np.int32)
        walks = np.asarray(payload["walker_idx"], dtype=np.int32)
        hits = np.where((reps == int(replica_idx)) & (walks == int(walker_idx)))[0]
        if hits.size:
            return int(hits[0])
    if cif.is_file():
        return 0
    return None


def resolve_structure(
    run_dir: Path,
    *,
    replica_idx: int,
    walker_idx: int,
    mc_step: int,
) -> ResolvedStructure:
    """Locate the snapshot for ``(replica_idx, walker_idx)`` at or before ``mc_step``.

    Prefers an exact ``mc_step`` match. If that snapshot is missing or does not
    contain the walker, falls back to the latest earlier structures directory.

    Parameters
    ----------
    run_dir
        OneOPES run root (contains ``checkpoints/``).
    replica_idx, walker_idx, mc_step
        Join key from a dump sample, dimensionless indices and MC round.

    Returns
    -------
    ResolvedStructure
        CIF path and coordinate row.

    Raises
    ------
    FileNotFoundError
        No ``structures/`` snapshot contains that walker at or before ``mc_step``.
    """
    snapshots = [(step, dest) for step, dest in _snapshot_steps(run_dir) if step <= int(mc_step)]
    if not snapshots:
        raise FileNotFoundError(
            f"no checkpoints/step_*/structures under {run_dir} at or before mc_step={mc_step}"
        )
    snapshots.reverse()
    for step, dest in snapshots:
        row = _row_in_snapshot(dest, replica_idx, walker_idx)
        if row is None:
            continue
        cif_path = dest / f"r{int(replica_idx):03d}_w{int(walker_idx):03d}.cif"
        npz_path = dest / "all_walkers.npz"
        coords = np.zeros((0, 3), dtype=np.float64)
        if npz_path.is_file():
            payload = np.load(npz_path)
            reps = np.asarray(payload["replica_idx"], dtype=np.int32)
            walks = np.asarray(payload["walker_idx"], dtype=np.int32)
            hits = np.where((reps == int(replica_idx)) & (walks == int(walker_idx)))[0]
            if hits.size:
                coords = np.asarray(payload["coords"][int(hits[0])], dtype=np.float64)
        if not cif_path.is_file():
            raise FileNotFoundError(
                f"snapshot {dest} has walker r{replica_idx:03d}_w{walker_idx:03d} "
                "in the npz but no mmCIF"
            )
        return ResolvedStructure(
            snapshot_step=step,
            cif_path=cif_path,
            coords=coords,
            replica_idx=int(replica_idx),
            walker_idx=int(walker_idx),
        )
    raise FileNotFoundError(
        f"no structures snapshot for replica={replica_idx} walker={walker_idx} "
        f"at or before mc_step={mc_step} under {run_dir}"
    )


def _latest_dump(run_dir: Path) -> tuple[int, dict[str, Any]]:
    root = Path(run_dir) / "checkpoints"
    if not root.is_dir():
        raise FileNotFoundError(f"no checkpoints/ under {run_dir}")
    found: list[tuple[int, Path]] = []
    for ckpt in root.iterdir():
        match = _STEP_RE.search(ckpt.name)
        dump = ckpt / "all_replicas_cv_dump.json"
        if match is not None and dump.is_file():
            found.append((int(match.group(1)), dump))
    if not found:
        raise FileNotFoundError(f"no all_replicas_cv_dump.json under {run_dir}")
    found.sort(key=lambda item: item[0])
    step, path = found[-1]
    return step, json.loads(path.read_text(encoding="utf-8"))


def extract_basin_structures(
    run_dir: Path | str,
    out_dir: Path | str,
    *,
    max_fes_kbt: float = _DEFAULT_MAX_FES_KBT,
) -> dict[str, Any]:
    """Write one mmCIF per resolved basin and a JSON manifest.

    Parameters
    ----------
    run_dir
        OneOPES run root.
    out_dir
        Destination for ``basin_*.cif`` and ``basin_representatives.json``.
    max_fes_kbt
        Well-depth cutoff passed to :func:`basin_minima_from_dump`.

    Returns
    -------
    dict
        Manifest payload (also written to disk).
    """
    run_dir = Path(run_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dump_step, dump = _latest_dump(run_dir)
    minima = basin_minima_from_dump(dump, max_fes_kbt=max_fes_kbt)
    samples = list(dump.get("samples") or [])
    basins: list[dict[str, Any]] = []
    for index, well in enumerate(minima):
        sample = nearest_sample(samples, (float(well["cv"][0]), float(well["cv"][1])))
        resolved = resolve_structure(
            run_dir,
            replica_idx=int(sample["replica_idx"]),
            walker_idx=int(sample["walker_idx"]),
            mc_step=int(sample["mc_step"]),
        )
        dest_cif = out_dir / (
            f"basin_{index:02d}_r{resolved.replica_idx:03d}"
            f"_w{resolved.walker_idx:03d}_step{resolved.snapshot_step:012d}.cif"
        )
        shutil.copy2(resolved.cif_path, dest_cif)
        basins.append(
            {
                "basin_index": index,
                "fes_kbt": float(well["fes_kbt"]),
                "cv": [float(v) for v in well["cv"]],
                "replica_idx": resolved.replica_idx,
                "walker_idx": resolved.walker_idx,
                "sample_mc_step": int(sample["mc_step"]),
                "snapshot_step": resolved.snapshot_step,
                "cif_path": str(dest_cif),
                "source_cif": str(resolved.cif_path),
            }
        )
    manifest: dict[str, Any] = {
        "run_dir": str(run_dir),
        "dump_step": dump_step,
        "dump_cvs": list(dump.get("dump_cvs") or [])[:2],
        "max_fes_kbt": float(max_fes_kbt),
        "n_basins": len(basins),
        "basins": basins,
    }
    (out_dir / "basin_representatives.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-fes-kbt", type=float, default=_DEFAULT_MAX_FES_KBT)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    manifest = extract_basin_structures(
        args.run_dir,
        args.out_dir,
        max_fes_kbt=float(args.max_fes_kbt),
    )
    logger.info(
        "wrote %s basins from dump step %s to %s",
        manifest["n_basins"],
        manifest["dump_step"],
        args.out_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

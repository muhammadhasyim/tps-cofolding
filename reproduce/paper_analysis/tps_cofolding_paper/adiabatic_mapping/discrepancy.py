"""How far the dragged structures are from the model's own structures at the same points of the string.

    python -m tps_cofolding_paper.adiabatic_mapping.discrepancy <system> <amber|amaro>

Model structures are the structures every cell of the target dumped for replica 0; they are read once and kept in
``<output>/<system>/model_pool.npz`` with their plane coordinates. The comparison is
:func:`tps_cofolding.adiabatic_mapping.discrepancy.compare`; the result goes to
``<output>/<system>/<backend>/discrepancy.json``.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from tps_cofolding.adiabatic_mapping import discrepancy as D
from tps_cofolding.adiabatic_mapping import report as R
from tps_cofolding.forcefields.structure import read_heavy_atoms
from tps_cofolding_paper.adiabatic_mapping import systems
from tps_cofolding_paper.settings import PaperPaths


def model_pool(S: systems.System, paths: PaperPaths) -> tuple[np.ndarray, np.ndarray]:
    """Coordinates (N, n, 3) and plane coordinates (N, 2) of the replica-0 structures of every cell of the target."""
    files = sorted(S.pool)
    if files:
        target = Path(files[0].split("/checkpoints/")[0]).parent  # .../<target>/<method>/checkpoints/...
        files = sorted(glob.glob(str(target / "*/checkpoints/step_*/structures/r000_w*.cif")))
    cache = paths.output_dir / S.name / "model_pool.npz"
    if cache.exists():
        z = np.load(cache)
        if int(z["n_files"]) == len(files):
            return z["coords"].astype(float), z["cv"]
    n = len(S.atoms)
    coords = []
    for f in files:
        a, x = read_heavy_atoms(f)
        if len(a) == n:
            coords.append(x.astype(np.float32))
    coords = np.array(coords) if coords else np.zeros((0, n, 3), np.float32)
    cv = np.array([S.cv(x.astype(float))[0] for x in coords]) if len(coords) else np.zeros((0, 2))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, coords=coords, cv=cv, n_files=len(files))
    return coords.astype(float), cv


def bin_widths(name: str, path: np.ndarray, paths: PaperPaths) -> np.ndarray:
    """Widths of a bin of the landscape grid of the system's plane ("x" and "y" of the landscape document are the
    two ends of the grid, "nb" its number of bins); without a grid, :func:`default_bin_widths` of the path."""
    walks = systems.landscape_walks(paths)
    if name in walks:
        d = json.load(Path(walks[name][0]).open())
        if "x" in d and "y" in d and d.get("nb"):
            nb = np.broadcast_to(np.asarray(d["nb"], dtype=float), (2,))
            return np.array([abs(d["x"][-1] - d["x"][0]) / nb[0], abs(d["y"][-1] - d["y"][0]) / nb[1]])
    return D.default_bin_widths(path)


def analyse(name: str, backend: str, paths: PaperPaths) -> dict:
    S = systems.build(name, paths)
    path = np.asarray(S.path)
    folder = paths.output_dir / name / backend
    drag = []
    for f in sorted(glob.glob(str(folder / "rep*.npz"))):
        z = np.load(f)
        if "ref_xh" in z.files and R.geometry_ok(S.atoms, [z["xh"], z["ref_xh"]])[0]:
            drag.append(z["ref_xh"].astype(float))
    if not drag:
        raise R.NoUsableDrag(f"no usable refined drag in {folder}")
    pool, pool_cv = model_pool(S, paths)
    res = D.compare(S.atoms, path, S.medoid, S.refs, np.array(drag), pool, pool_cv, bin_widths(name, path, paths), S.marks)
    return {"system": name, "backend": backend, **res}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("system")
    ap.add_argument("backend")
    a = ap.parse_args(argv)
    paths = PaperPaths.from_env()
    res = analyse(a.system, a.backend, paths)
    (paths.output_dir / a.system / a.backend / "discrepancy.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"moving_part": res["moving_part"], "model structures per point (min, median, max)":
                      [int(np.min(res["n_model"])), int(np.median(res["n_model"])), int(np.max(res["n_model"]))],
                      "at marks": {k: {q: res[q][i] for q in ("n_model", "cross_heavy", "model_heavy", "drag_heavy", "cross_moving", "model_moving",
                                                              "drag_moving", "q_drag", "q_model")} for k, i in res["marks"].items()},
                      "last_point_per_residue": res["last_point_per_residue"][:8]}, indent=1))


if __name__ == "__main__":
    main()

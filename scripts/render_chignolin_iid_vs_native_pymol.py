#!/usr/bin/env python3
"""Render Kabsch-aligned IID vs native chignolin overlay with PyMOL open-source.

Reads ``iid_sample_near_min_coords.npz`` from
``scripts/visualize_chignolin_iid_vs_native.py``, writes aligned PDBs, and
renders cartoon overlays (native blue / IID orange) plus Hill-CV atoms.

Usage:
  pixi run python scripts/render_chignolin_iid_vs_native_pymol.py \\
      --structure-dir outputs/boltz_iid/chignolin_hill_cuda0/structure_vs_native \\
      --topo-npz cache/boltz_prep/torchmd/boltz_prep_chignolin/processed/structures/chignolin.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tps_cofolding.io.boltz_npz_export import load_topo
from tps_cofolding.physics.openmm.boltz_pdb import boltz_coords_to_pdb_string
from tps_cofolding.paths import repo_root


def write_aligned_pdbs(
    *,
    coords_npz: Path,
    topo_npz: Path,
    out_dir: Path,
) -> tuple[Path, Path, dict[str, float]]:
    """Write native + Kabsch-aligned sample PDBs in a shared COM frame."""
    data = np.load(coords_npz)
    native = np.asarray(data["native"], dtype=np.float64)
    sample = np.asarray(data["sample_aligned"], dtype=np.float64)
    if native.shape != sample.shape or native.ndim != 2 or native.shape[1] != 3:
        raise ValueError(f"bad coords shapes: native={native.shape} sample={sample.shape}")

    structure, n_struct = load_topo(topo_npz)
    n = min(n_struct, native.shape[0], sample.shape[0])
    native_f = np.zeros((n_struct, 3), dtype=np.float64)
    sample_f = np.zeros((n_struct, 3), dtype=np.float64)
    native_f[:n] = native[:n]
    sample_f[:n] = sample[:n]

    # Shared centering so PyMOL overlay matches Kabsch frame.
    com = native_f[:n].mean(axis=0)
    native_f[:n] = native_f[:n] - com
    sample_f[:n] = sample_f[:n] - com

    out_dir.mkdir(parents=True, exist_ok=True)
    native_pdb = out_dir / "native_aligned.pdb"
    sample_pdb = out_dir / "iid_sample_aligned.pdb"
    remark = (
        f"REMARK   1 Shared COM shift removed (Å): "
        f"{com[0]:.3f} {com[1]:.3f} {com[2]:.3f}\n"
        f"REMARK   2 Kabsch-aligned overlay frame for PyMOL\n"
    )
    native_pdb.write_text(
        remark + boltz_coords_to_pdb_string(structure, n_struct, native_f),
        encoding="utf-8",
    )
    sample_pdb.write_text(
        remark + boltz_coords_to_pdb_string(structure, n_struct, sample_f),
        encoding="utf-8",
    )
    meta = {
        "rmsd_angstrom": float(np.asarray(data["rmsd"]).reshape(-1)[0]),
        "sample_cv_x": float(np.asarray(data["cv"])[0]),
        "sample_cv_y": float(np.asarray(data["cv"])[1]),
        "native_cv_x": float(np.asarray(data["native_cv"])[0]),
        "native_cv_y": float(np.asarray(data["native_cv"])[1]),
        "n_atoms": int(n),
    }
    return native_pdb, sample_pdb, meta


def render_pymol_overlay(
    *,
    native_pdb: Path,
    sample_pdb: Path,
    out_png: Path,
    out_pse: Path | None = None,
    width: int = 1400,
    height: int = 1000,
    ray: bool = True,
) -> Path:
    """Cartoon overlay: native=marine, IID=tv_orange; highlight Hill atoms."""
    try:
        import pymol
        from pymol import cmd
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "PyMOL is required. Install with: pixi add pymol-open-source",
        ) from exc

    # Headless / non-interactive.
    if not getattr(pymol, "_tps_launched", False):
        pymol.finish_launching(["pymol", "-cq"])
        pymol._tps_launched = True  # type: ignore[attr-defined]

    cmd.reinitialize()
    cmd.set("ray_opaque_background", 1)
    cmd.set("antialias", 2)
    cmd.set("orthoscopic", 1)
    cmd.set("depth_cue", 0)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("ray_shadows", 0)
    cmd.bg_color("white")

    cmd.load(str(native_pdb.resolve()), "native")
    cmd.load(str(sample_pdb.resolve()), "iid")
    cmd.hide("everything", "all")
    cmd.show("cartoon", "native")
    cmd.show("cartoon", "iid")
    cmd.color("marine", "native")
    cmd.color("tv_orange", "iid")
    cmd.set("cartoon_transparency", 0.15, "native")
    cmd.set("cartoon_transparency", 0.05, "iid")

    # Hill CV atoms: Asp3 N, Gly7 O, Thr8 O
    hill = "(resi 3 and name N) or (resi 7 and name O) or (resi 8 and name O)"
    cmd.select("hill_native", f"native and ({hill})")
    cmd.select("hill_iid", f"iid and ({hill})")
    cmd.show("spheres", "hill_native")
    cmd.show("spheres", "hill_iid")
    cmd.set("sphere_scale", 0.35, "hill_native")
    cmd.set("sphere_scale", 0.35, "hill_iid")
    cmd.color("density", "hill_native")
    cmd.color("oxygen", "hill_iid")
    cmd.distance(
        "d_asp3n_gly7o_native",
        "native and resi 3 and name N",
        "native and resi 7 and name O",
    )
    cmd.distance(
        "d_asp3n_thr8o_native",
        "native and resi 3 and name N",
        "native and resi 8 and name O",
    )
    cmd.hide("labels", "d_asp3n_gly7o_native")
    cmd.hide("labels", "d_asp3n_thr8o_native")
    cmd.color("green", "d_asp3n_gly7o_native")
    cmd.color("purple", "d_asp3n_thr8o_native")

    cmd.orient("native or iid")
    cmd.zoom("native or iid", 2.0)
    cmd.turn("y", 25)
    cmd.turn("x", 10)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    cmd.png(str(out_png.resolve()), width=width, height=height, ray=int(ray), dpi=150)
    if out_pse is not None:
        cmd.save(str(out_pse.resolve()))
    return out_png


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--structure-dir",
        type=Path,
        default=Path("outputs/boltz_iid/chignolin_hill_cuda0/structure_vs_native"),
    )
    p.add_argument(
        "--topo-npz",
        type=Path,
        default=Path(
            "cache/boltz_prep/torchmd/boltz_prep_chignolin/processed/structures/chignolin.npz",
        ),
    )
    p.add_argument("--width", type=int, default=1400)
    p.add_argument("--height", type=int, default=1000)
    p.add_argument("--no-ray", action="store_true", help="Faster OpenGL png (no ray)")
    args = p.parse_args(argv)

    root = repo_root()
    struct_dir = args.structure_dir
    if not struct_dir.is_absolute():
        struct_dir = (root / struct_dir).resolve()
    topo = args.topo_npz
    if not topo.is_absolute():
        topo = (root / topo).resolve()
    coords_npz = struct_dir / "iid_sample_near_min_coords.npz"
    if not coords_npz.is_file():
        raise FileNotFoundError(
            f"Missing {coords_npz}; run scripts/visualize_chignolin_iid_vs_native.py first",
        )

    pymol_dir = struct_dir / "pymol"
    native_pdb, sample_pdb, meta = write_aligned_pdbs(
        coords_npz=coords_npz,
        topo_npz=topo,
        out_dir=pymol_dir,
    )
    out_png = pymol_dir / "iid_vs_native_pymol.png"
    out_pse = pymol_dir / "iid_vs_native_overlay.pse"
    render_pymol_overlay(
        native_pdb=native_pdb,
        sample_pdb=sample_pdb,
        out_png=out_png,
        out_pse=out_pse,
        width=int(args.width),
        height=int(args.height),
        ray=not bool(args.no_ray),
    )
    summary = {
        **meta,
        "native_pdb": str(native_pdb),
        "sample_pdb": str(sample_pdb),
        "png": str(out_png),
        "pse": str(out_pse),
        "legend": {
            "native": "marine cartoon",
            "iid": "tv_orange cartoon",
            "hill_atoms": "Asp3 N / Gly7 O / Thr8 O spheres",
        },
    }
    (pymol_dir / "pymol_render_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    print(f"wrote {out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

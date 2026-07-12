#!/usr/bin/env python3
"""Render an MP4 movie of TPS+OPES terminal structures with PyMOL open source.

Exports each accepted terminal frame from ``tps_terminal_ensemble.npz`` to PDB,
renders cartoon snapshots with PyMOL, and stitches frames with ffmpeg.

Example::

    pixi run python scripts/render_chignolin_tps_movie.py \\
        --ensemble outputs/chignolin_hill_fes/explore_opesonly_60k/tps_terminal_ensemble.npz \\
        --output outputs/chignolin_hill_fes/explore_opesonly_60k/viz/tps_opes_explore.mp4
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from tps_cofolding.io.boltz_npz_export import coords_centered_for_pdb_export, load_topo
from tps_cofolding.physics.openmm.boltz_pdb import boltz_coords_to_pdb_string


def _default_topo_npz() -> Path:
    return Path("cache/boltz_prep/torchmd/boltz_prep_chignolin/processed/structures/chignolin.npz")


def export_ensemble_pdbs(
    ensemble_npz: Path,
    topo_npz: Path,
    out_dir: Path,
    *,
    max_frames: int | None = None,
    stride: int = 1,
) -> list[Path]:
    """Write one PDB per terminal structure in the ensemble NPZ."""
    structure, n_struct = load_topo(topo_npz)
    with np.load(ensemble_npz) as data:
        coords = np.asarray(data["coords"], dtype=np.float32)
    if coords.ndim != 3 or coords.shape[-1] != 3:
        raise ValueError(f"Expected coords (N, M, 3); got {coords.shape}")

    indices = list(range(0, coords.shape[0], max(1, int(stride))))
    if max_frames is not None and max_frames > 0:
        indices = indices[: int(max_frames)]

    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for out_idx, src_idx in enumerate(indices, start=1):
        fc, _com = coords_centered_for_pdb_export(coords[src_idx, :n_struct])
        pdb_body = boltz_coords_to_pdb_string(structure, n_struct, fc)
        out_pdb = out_dir / f"frame_{out_idx:04d}.pdb"
        out_pdb.write_text(pdb_body)
        written.append(out_pdb)
    return written


def render_pymol_frames(
    pdb_paths: list[Path],
    frames_dir: Path,
    *,
    width: int = 1280,
    height: int = 720,
    rotate_y_deg: float = 12.0,
    color: str = "marine",
) -> list[Path]:
    """Render PNG snapshots for each PDB using the PyMOL Python API."""
    try:
        from pymol import cmd
    except ImportError as exc:  # pragma: no cover - runtime dependency
        raise SystemExit(
            "PyMOL is required. Install with: pixi add pymol-open-source"
        ) from exc

    frames_dir.mkdir(parents=True, exist_ok=True)
    rendered: list[Path] = []
    cmd.reinitialize()
    cmd.set("ray_opaque_background", 1)
    cmd.set("antialias", 2)
    cmd.set("depth_cue", 0)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.bg_color("white")

    for idx, pdb_path in enumerate(pdb_paths, start=1):
        obj = f"frame_{idx:04d}"
        cmd.load(str(pdb_path.resolve()), obj)
        cmd.hide("everything", obj)
        cmd.show("cartoon", obj)
        cmd.color(color, obj)
        cmd.orient(obj)
        cmd.turn("y", rotate_y_deg * idx)
        out_png = frames_dir / f"frame_{idx:04d}.png"
        cmd.png(str(out_png.resolve()), width=width, height=height, ray=0)
        cmd.delete(obj)
        rendered.append(out_png)
        print(f"[PyMOL] rendered {out_png.name}", flush=True)
    return rendered


def frames_to_mp4(
    frames_dir: Path,
    out_mp4: Path,
    *,
    fps: float = 8.0,
    pattern: str = "frame_%04d.png",
) -> Path:
    """Stitch numbered PNG frames into an H.264 MP4 with ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SystemExit("ffmpeg not found on PATH (install via pixi add ffmpeg).")

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-framerate",
        str(float(fps)),
        "-i",
        str(frames_dir / pattern),
        "-vf",
        "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True)
    return out_mp4


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ensemble",
        type=Path,
        required=True,
        help="Path to tps_terminal_ensemble.npz from a TPS+OPES run",
    )
    parser.add_argument(
        "--topo-npz",
        type=Path,
        default=_default_topo_npz(),
        help="Boltz processed/structures/chignolin.npz topology",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output MP4 path",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Scratch dir for PDB/PNG intermediates (default: <output parent>/movie_work)",
    )
    parser.add_argument("--fps", type=float, default=8.0, help="Output video frame rate")
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Cap number of ensemble frames exported (after stride)",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Use every Nth accepted terminal structure",
    )
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument(
        "--rotate-y-deg",
        type=float,
        default=12.0,
        help="Camera yaw increment per frame (degrees)",
    )
    parser.add_argument(
        "--keep-intermediates",
        action="store_true",
        help="Do not delete exported PDB/PNG files after MP4 is written",
    )
    parser.add_argument(
        "--skip-render",
        action="store_true",
        help="Only export PDBs (skip PyMOL/ffmpeg; for debugging)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    ensemble_npz = args.ensemble.resolve()
    topo_npz = args.topo_npz.resolve()
    out_mp4 = args.output.resolve()

    if not ensemble_npz.is_file():
        raise SystemExit(f"Ensemble NPZ not found: {ensemble_npz}")
    if not topo_npz.is_file():
        raise SystemExit(f"Topology NPZ not found: {topo_npz}")

    work_dir = (
        args.work_dir.resolve()
        if args.work_dir is not None
        else out_mp4.parent / "movie_work"
    )
    pdb_dir = work_dir / "pdbs"
    frames_dir = work_dir / "frames"

    pdb_paths = export_ensemble_pdbs(
        ensemble_npz,
        topo_npz,
        pdb_dir,
        max_frames=args.max_frames,
        stride=args.stride,
    )
    print(f"Exported {len(pdb_paths)} PDB(s) -> {pdb_dir}", flush=True)
    if args.skip_render:
        return 0

    render_pymol_frames(
        pdb_paths,
        frames_dir,
        width=args.width,
        height=args.height,
        rotate_y_deg=args.rotate_y_deg,
    )
    frames_to_mp4(frames_dir, out_mp4, fps=args.fps)
    print(f"Wrote {out_mp4}", flush=True)

    if not args.keep_intermediates:
        shutil.rmtree(work_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

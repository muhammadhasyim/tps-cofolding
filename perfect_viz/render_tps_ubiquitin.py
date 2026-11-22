#!/usr/bin/env python3
"""Render real ubiquitin conformers for the four-step TikZ TPS schematic.

    python render_tps_ubiquitin.py

Writes ubiquitin_current.png, ubiquitin_proposal_overlay.png, ubiquitin_proposal.png and
ubiquitin_provenance.json next to this script. Requires open-source PyMOL and Pillow (PyMuPDF
is used for the crop when Pillow is missing). Uses deposited models 1 and 7 of the 1D3Z NMR
ensemble, aligned on residues 1-70, with one camera for every image. These
illustrate a proposal; they are not samples from a TPS or Boltz-2 run.
No coordinates are deformed or interpolated. The downloaded PDB is retained.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve

from pymol import cmd

import numpy as np

try:
    from PIL import Image
except ImportError:  # e.g. the conda-forge PyMOL environment without Pillow
    Image = None
    import pymupdf

OUT = Path(__file__).resolve().parent
PDB_URL = "https://files.rcsb.org/download/1D3Z.pdb"
# Match the green/gold ribbons, blue accent, and grey reference in the EF-Tu
# target figure. The colors here identify structural regions, not TPS states.
PALETTE = {
    "tps_green": "#779e7c",
    "tps_gold": "#ddb53b",
    "tps_blue": "#426595",
    "tps_ghost": "#d5dcd7",
}


def read_rgba(path: Path) -> np.ndarray:
    """RGBA uint8 array (rows, cols, 4) of a PNG, with Pillow or else PyMuPDF."""
    if Image is not None:
        return np.asarray(Image.open(path).convert("RGBA"))
    pm = pymupdf.Pixmap(str(path))
    if pm.alpha == 0:
        pm = pymupdf.Pixmap(pm, 1)
    return np.frombuffer(pm.samples, dtype=np.uint8).reshape(pm.height, pm.width, 4).copy()


def write_rgba(path: Path, a: np.ndarray) -> None:
    a = np.ascontiguousarray(a)
    if Image is not None:
        Image.fromarray(a, "RGBA").save(path)
    else:
        pymupdf.Pixmap(pymupdf.csRGB, a.shape[1], a.shape[0], a.tobytes(), 1).save(str(path))


def alpha_bbox(a: np.ndarray) -> tuple[int, int, int, int]:
    """(left, top, right, bottom) of the pixels that are not fully transparent."""
    ys, xs = np.nonzero(a[..., 3])
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def color_ribbon(obj: str) -> None:
    cmd.color("tps_green", obj)
    cmd.color("tps_gold", f"{obj} and resi 23-34")
    cmd.color("tps_blue", f"{obj} and resi 12-17")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pdb = OUT / "1D3Z.pdb"
    if not pdb.exists():
        urlretrieve(PDB_URL, pdb)
    cmd.reinitialize()
    cmd.load(str(pdb), "ensemble")
    assert cmd.count_states("ensemble") == 10
    cmd.intra_fit("ensemble and name CA and resi 1-70", state=1, quiet=1)
    cmd.create("current", "ensemble and polymer.protein and not hydro", 1, 1)
    cmd.create("proposal", "ensemble and polymer.protein and not hydro", 7, 1)
    cmd.delete("ensemble")
    cmd.hide("everything")
    cmd.dss("current or proposal")
    cmd.show("cartoon", "current or proposal")
    cmd.bg_color("white")
    for name, value in PALETTE.items():
        cmd.set_color(name, [int(value[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    settings = {
        "ray_opaque_background": 0,
        "orthoscopic": 1,
        "depth_cue": 0,
        "ray_shadows": 0,
        "antialias": 2,
        "specular": 0.12,
        "ambient": 0.55,
        "direct": 0.45,
        "ray_trace_mode": 1,
        "ray_trace_gain": 0.08,
        "cartoon_fancy_helices": 1,
        "cartoon_smooth_loops": 1,
        "cartoon_loop_radius": 0.23,
        "cartoon_oval_length": 1.1,
        "cartoon_rect_length": 1.5,
        "cartoon_discrete_colors": 1,
    }
    for name, value in settings.items():
        cmd.set(name, value)
    color_ribbon("current")
    color_ribbon("proposal")
    cmd.orient("current or proposal")
    cmd.turn("y", 180)
    cmd.turn("z", -18)
    cmd.zoom("current or proposal", buffer=1.0)
    view = cmd.get_view()
    # A common canvas and camera keep the ribbons still across the reveals.
    cmd.disable("proposal")
    cmd.png(str(OUT / "ubiquitin_current.png"), width=1100, height=950, dpi=200, ray=1)
    cmd.color("tps_ghost", "current")
    cmd.set("cartoon_transparency", 0.6, "current")
    cmd.enable("proposal")
    cmd.set_view(view)
    cmd.png(str(OUT / "ubiquitin_proposal_overlay.png"), width=1100, height=950, dpi=200, ray=1)
    cmd.disable("current")
    cmd.set_view(view)
    cmd.png(str(OUT / "ubiquitin_proposal.png"), width=1100, height=950, dpi=200, ray=1)
    # Remove unused transparent margins with one common crop, preserving the
    # same scale and registration in all three rendered views.
    paths = [OUT / name for name in (
        "ubiquitin_current.png", "ubiquitin_proposal_overlay.png", "ubiquitin_proposal.png"
    )]
    images = [read_rgba(path) for path in paths]
    boxes = [alpha_bbox(im) for im in images]
    crop = (max(0, min(b[0] for b in boxes) - 18),
            max(0, min(b[1] for b in boxes) - 18),
            min(1100, max(b[2] for b in boxes) + 18),
            min(950, max(b[3] for b in boxes) + 18))
    for path, im in zip(paths, images):
        write_rgba(path, im[crop[1]:crop[3], crop[0]:crop[2]])
    metadata = {
        "pdb_id": "1D3Z",
        "source": PDB_URL,
        "entry": "https://www.rcsb.org/structure/1D3Z",
        "pdb_sha256": hashlib.sha256(pdb.read_bytes()).hexdigest(),
        "current_model": 1,
        "proposal_model": 7,
        "alignment": "C-alpha atoms, residues 1-70, rigid fit to model 1",
        "interpretation": "Experimental NMR conformers used as schematic illustrations, not a TPS trajectory",
        "palette": PALETTE,
        "pymol_version": cmd.get_version()[0],
        "view": list(view),
        "common_crop_pixels": crop,
    }
    (OUT / "ubiquitin_provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("Rendered ubiquitin models 1 and 7 into", OUT)


if __name__ == "__main__":
    main()

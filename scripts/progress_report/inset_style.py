"""House style for structure insets in the paper, and the projection of atoms onto a rendered inset.

The look follows the soft, flat illustration style of structure panels in recent drug-discovery papers: a sage
cartoon with a thin dark outline, a pale translucent molecular surface around it, the ligand (or pocket) as a
slate-blue blob or sticks, and anything that moved in muted gold. An inset is rendered as two PyMOL layers and
composited with PIL, because PyMOL's outline mode is global: the halo layer (surface, no outline) goes under the
cartoon layer (outlined), with its alpha lowered so the cartoon shows through.

``project`` maps model-space coordinates to pixel coordinates of the rendered image (orthoscopic camera), so the
figure code can draw arrows and pointers over an inset at the atoms they refer to.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

#: Palette (hex). Sage protein, pale halo, slate ligand/pocket, gold for what changed, grey for a ghost.
SAGE = "#8dba8f"
SAGE_DARK = "#2f4734"
HALO = "#dcebd9"
HALO_INK = "#bccfb8"
SLATE = "#6276b0"
SLATE_LIGHT = "#9eabd3"
GOLD = "#d9ad4c"
GOLD_DARK = "#8a6418"
GHOST = "#c9cfca"
GHOST_INK = "#9aa39c"
#: Pocket cutaways: the walls a pale sage, the faces the clipping plane cuts a darker sage.
POCKET = "#f3f8f1"
CUT_FACE = "#b7d1b2"
#: Shaded pocket surfaces (glass / groove close-ups): a pale sage tint under soft matte light.
POCKET_TINT = "#cfe2cb"
#: Opaque flat silhouette behind a pocket ribbon (the "shadow" backdrop).
BACKDROP = "#d4e5d0"
INK = "#26332a"

FOV = 20.0  # degrees; PyMOL's default field_of_view


def rgb(hexcol: str) -> list[float]:
    return [int(hexcol[i:i + 2], 16) / 255 for i in (1, 3, 5)]


def setup(cmd) -> None:
    """Global PyMOL settings for the flat illustration look."""
    cmd.bg_color("white")
    # Flat fills: all ambient, no direct light, no specular, so a cartoon reads as an illustration, not a 3D object.
    for k, v in (("ray_opaque_background", 0), ("orthoscopic", 1), ("field_of_view", FOV), ("antialias", 2),
                 ("ray_shadows", 0), ("specular", 0.0), ("ambient", 1.0), ("direct", 0.0), ("reflect", 0.0),
                 ("light_count", 1), ("depth_cue", 0), ("ray_trace_fog", 0), ("cartoon_fancy_helices", 1),
                 ("cartoon_highlight_color", -1), ("cartoon_loop_radius", 0.28), ("cartoon_oval_length", 1.25),
                 ("cartoon_rect_length", 1.35), ("stick_radius", 0.22), ("surface_quality", 1),
                 ("ray_trace_color", "black"), ("ray_trace_gain", 0.0)):
        cmd.set(k, v)
    for name, col in (("pocket", POCKET), ("cut_face", CUT_FACE), ("sage", SAGE), ("sage_dark", SAGE_DARK), ("halo", HALO), ("slate", SLATE),
                      ("slate_light", SLATE_LIGHT), ("gold", GOLD), ("gold_dark", GOLD_DARK), ("ghost", GHOST),
                      ("outline_ink", SAGE_DARK), ("halo_ink", HALO_INK), ("ghost_ink", GHOST_INK)):
        cmd.set_color(name, rgb(col))
    cmd.set("ray_trace_color", "outline_ink")
    cmd.set("ray_trace_mode", 1)
    cmd.set("ray_interior_color", "cut_face")


def view_matrices(view) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    v = np.asarray(view, dtype=float)
    return v[0:9].reshape(3, 3), v[9:12], v[12:15]


def project(xyz: np.ndarray, view, width: int, height: int) -> np.ndarray:
    """Pixel coordinates (x right, y down) of model-space points in an orthoscopic render of ``view``."""
    m, cam, origin = view_matrices(view)
    c = (np.atleast_2d(xyz) - origin) @ m + cam
    h = 2.0 * abs(cam[2]) * np.tan(np.radians(FOV / 2.0))
    w = h * width / height
    px = (c[:, 0] / w + 0.5) * width
    py = (0.5 - c[:, 1] / h) * height
    return np.stack([px, py], axis=1)


def composite(halo_png: Path, top_png: Path, out_png: Path, halo_alpha: float = 0.8,
              under_png: Path | None = None, under_alpha: float = 0.5) -> None:
    """Halo under an optional ghost layer under the outlined top layer; transparent background."""
    stack([(halo_png, halo_alpha), (under_png, under_alpha), (top_png, 1.0)], out_png)


def stack(layers: list[tuple[Path | None, float]], out_png: Path) -> None:
    """Alpha-composite rendered layers bottom to top, each with its own opacity; transparent background."""
    from PIL import Image

    base = None
    for png, alpha in layers:
        if png is None:
            continue
        layer = Image.open(png).convert("RGBA")
        a = np.asarray(layer).astype(float)
        a[..., 3] *= alpha
        layer = Image.fromarray(a.astype(np.uint8))
        base = layer if base is None else Image.alpha_composite(base, layer)
    base.save(out_png)


def crop_box(png: Path, pad: int = 12) -> tuple[int, int, int, int]:
    """Bounding box (left, top, right, bottom) of the non-transparent pixels, padded."""
    from PIL import Image

    a = np.asarray(Image.open(png).convert("RGBA"))[..., 3]
    ys, xs = np.nonzero(a > 8)
    h, w = a.shape
    return max(0, xs.min() - pad), max(0, ys.min() - pad), min(w, xs.max() + pad + 1), min(h, ys.max() + pad + 1)

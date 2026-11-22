#!/usr/bin/env python
"""The perfect_viz look on the structure panels of Figures 4 to 7 (chignolin, Src, MAP2K1, p38alpha), 22 Nov 2026.

The user, after Figure 14 was redrawn with the look of ``perfect_viz`` (``scripts/paper/perfect_look.py``): "Yes, roll
it out". This wrapper re-renders the panels of the four case figures with that look and rebuilds the figures, without
editing a shared module and without writing into the folders the other figures and sessions read:

* every render and figure goes under ``outputs/analysis/perfect_look_20261122/cases/``: ``insets_flat`` is an untouched
  copy of ``outputs/analysis/paper_insets`` (the baseline), ``insets`` a second copy that receives the new renders, and
  ``insets_flatcheck`` a re-render in the paper's own look, which tells a change of the renderer from a change of look;
* the renderers are called through their functions with ``render_paper_insets.OUT`` / ``.TMP`` pointed at one of those
  folders (``render_path_insets.render_target`` and ``render_crystal``, ``p38_two_site_render.main``); the index files
  that ``render_anchored_insets`` writes into ``landscape_states`` are not written;
* the builders run with ``case_figure_draw.INS`` and ``cell_figures.OUT_DIR`` pointed there
  (``cell_figures.fig_case_body`` with the dragged-energy panel, ``p38_two_site_figure.main``), then ``truetype_fonts.fix``.

A panel that is cropped to what it draws would change its frame with the look (thinner, smoother loops move the edge
of the ribbon by up to 64 pixels), and with it the scale of the image in the figure and the place of every arrow and
label. ``recrop`` therefore cuts each new full render with the frame of the paper's own render of that panel (found
from the pair of full and cropped images of the re-render in the paper's look, which is pixel-identical to the stored
one) and keeps the stored JSON, so sizes, anchors and arrows are those of the flat panels exactly. It reports any
drawn pixel that the frame cuts off.

The look is ``perfect_look.install`` plus one colour: the grey of the first structure is #d5dcd7 for ribbons, as in
``perfect_viz``, and #a9b3ad for sticks (ligand and side-chain references), which the pale grey loses on white; the
renderers name both "ghost", so ``render_paper_insets.show_set`` is wrapped to send grey sticks to the darker colour.

    source /scratch/mh7373/texlive/env.sh; P="nice .pixi/envs/default/bin/python -P -W ignore scripts/paper/perfect_rerender_cases.py"
    PYTHONPATH=src:. $P copy
    PYTHONPATH=src:. $P build --set flat                       # baseline, compared with the committed figures
    PYTHONPATH=src:. $P render --set flatcheck --what chignolin mek1 src ; PYTHONPATH=src:. $P render --set flatcheck --what p38
    PYTHONPATH=src:. $P render --set perfect --what chignolin mek1 src ; PYTHONPATH=src:. $P render --set perfect --what p38
    PYTHONPATH=src:. $P recrop
    PYTHONPATH=src:. $P build --set perfect
    PYTHONPATH=src:. $P compare                                # baseline against committed, perfect against baseline
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
FLAT_SRC = REPO / "outputs/analysis/paper_insets"
CASES = REPO / "outputs/analysis/perfect_look_20261122/cases"
SETS = {"flat": CASES / "insets_flat", "perfect": CASES / "insets", "flatcheck": CASES / "insets_flatcheck"}
FIG_DIR = {"flat": CASES / "figures_flat", "perfect": CASES / "figures", "flatcheck": CASES / "figures_flatcheck"}
PAPER = REPO / "third_party/boltz-tps-paper/figures"
FIGS = ("fig_cell_case_chignolin.pdf", "fig_cell_case_src.pdf", "fig_cell_case_mek1.pdf", "fig_cell_p38_two_site.pdf")
GHOST_STICK = "#a9b3ad"
#: PyMOL settings of one target on top of the look. Chignolin: ``cartoon_smooth_loops`` straightens a ten-residue
#: peptide, which has no helix or strand to anchor its trace, into a flat band: the hairpin closes up, the side chains
#: stand off the ribbon, and the turn whose inversion the figure marks cannot be seen. Its ribbon keeps the backbone's
#: own trace, as in the paper's look; the lighting, the palette and the thinner loop are those of the look.
TARGET_SETTINGS = {"chignolin": {"cartoon_smooth_loops": 0}}
_EXTRA: dict = {}
#: the renders of each figure (prefixes of their stems), for the comparison of the JSON files
STEMS = {"chignolin": ("path_chignolin_mis_",), "mek1": ("path_mek1_", "mek1_context"), "src": ("xtal_kinase_whole2", "xtal_kinase_zoom_"),
         "p38": ("p38ts_",)}


def copy() -> None:
    """Real copies of the flat renders (PNG and JSON, without the ``*_full.png`` and the layers) into the two sets."""
    files = [p for p in sorted(FLAT_SRC.iterdir()) if p.is_file() and p.suffix in (".png", ".json") and not p.name.endswith("_full.png")]
    for name in ("flat", "perfect"):
        d = SETS[name]
        d.mkdir(parents=True, exist_ok=True)
        for p in files:
            shutil.copyfile(p, d / p.name)  # follows a symlink at the source and writes a file of its own
        print(f"copied {len(files)} files to {d}")


def point_renders(which: str):
    """PyMOL's output folders for this process, and the look."""
    from scripts.progress_report import inset_style as st
    from scripts.progress_report import render_paper_insets as rpi

    out = SETS[which]
    out.mkdir(parents=True, exist_ok=True)
    rpi.OUT, rpi.TMP = out, out / "layers"
    rpi.TMP.mkdir(exist_ok=True)
    if which == "perfect":
        from scripts.paper import perfect_look

        perfect_look.install(st)
        inner = st.setup

        def setup(cmd_) -> None:
            inner(cmd_)
            cmd_.set_color("ghost_stick", st.rgb(GHOST_STICK))
            for k, v in _EXTRA.items():
                cmd_.set(k, v)

        st.setup = setup
        show0 = rpi.show_set

        def show_set(items) -> None:
            show0([(s, r, "ghost_stick" if (r == "sticks" and c == "ghost") else c) for s, r, c in items])

        rpi.show_set = show_set
    return rpi


def render(which: str, what: list[str]) -> None:
    rpi = point_renders(which)
    if "p38" in what:  # its own launch of PyMOL: a process of its own
        assert what == ["p38"], "render p38 in a call of its own"
        from scripts.paper import p38_two_site_render

        p38_two_site_render.main()
        return
    import pymol
    from pymol import cmd

    from scripts.paper import render_path_insets as R

    pymol.finish_launching(["pymol", "-qc"])
    rpi.cmd = cmd
    assert R.rpi is rpi
    index = {}
    if "chignolin" in what:  # as ``render_anchored_insets`` sets it up
        R.CFG["chignolin_mis"] = dict(R.CFG["chignolin"])
        R.XTAL["chignolin_mis"] = R.XTAL["chignolin"]
        _EXTRA.update(TARGET_SETTINGS["chignolin"] if which == "perfect" else {})
        index["chignolin_mis"] = R.render_target("chignolin_mis")
        _EXTRA.clear()
    if "mek1" in what:
        index["mek1"] = R.render_target("mek1")
    if "src" in what:  # the whole kinase over the crystals with its two framed close-ups
        z = R.CRYSTAL_ZOOM["kinase"]
        index["kinase_crystals"] = R.render_crystal("kinase", stem=z["whole"], view="whole", zooms=z["zooms"])
    (CASES / f"render_index_{which}_{'_'.join(what)}.json").write_text(json.dumps(index, indent=1, default=str))


def recrop() -> None:
    """The new full renders cut with the frames of the flat panels; the flat JSON files kept."""
    from PIL import Image

    def bbox(a):
        ys, xs = np.nonzero(a[..., 3] > 0)
        return int(xs.min()), int(ys.min())

    report = {}
    pre = tuple(q for v in STEMS.values() for q in v)
    for full in sorted(SETS["flatcheck"].glob("*_full.png")):
        stem = full.name[:-len("_full.png")]
        if not stem.startswith(pre):
            continue
        F = np.asarray(Image.open(full).convert("RGBA"))
        Cc = np.asarray(Image.open(SETS["flatcheck"] / f"{stem}.png").convert("RGBA"))
        flat = np.asarray(Image.open(SETS["flat"] / f"{stem}.png").convert("RGBA"))
        assert Cc.shape == flat.shape and np.array_equal(Cc, flat), f"{stem}: the re-render in the paper's look differs from the stored panel"
        (fx, fy), (cx, cy) = bbox(F), bbox(Cc)
        l, t_ = fx - cx, fy - cy
        h, w = Cc.shape[:2]
        assert l >= 0 and t_ >= 0 and np.array_equal(F[t_:t_ + h, l:l + w], Cc), f"{stem}: frame of the flat panel not found"
        P = np.asarray(Image.open(SETS["perfect"] / f"{stem}_full.png").convert("RGBA"))
        assert P.shape == F.shape, (stem, P.shape, F.shape)
        outside = P[..., 3] > 8
        outside[t_:t_ + h, l:l + w] = False
        Image.fromarray(np.ascontiguousarray(P[t_:t_ + h, l:l + w]), "RGBA").save(SETS["perfect"] / f"{stem}.png")
        shutil.copyfile(SETS["flat"] / f"{stem}.json", SETS["perfect"] / f"{stem}.json")
        report[stem] = {"frame_l_t_w_h": [l, t_, w, h], "drawn_pixels_cut_off": int(outside.sum())}
        print(f"  {stem:34s} frame {l},{t_} {w}x{h}; drawn pixels outside the frame: {int(outside.sum())}")
    (CASES / "recrop.json").write_text(json.dumps(report, indent=1))


def build(which: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from scripts.paper import case_figure_draw as C
    from scripts.paper import cell_figures as CF

    out = FIG_DIR[which]
    out.mkdir(parents=True, exist_ok=True)
    C.INS = SETS[which]
    CF.OUT_DIR = out
    C.DRAG_PANEL = True
    if which != "flat":
        # ``draw_strip`` cuts every image to what it draws, so thinner ribbons would change the scale and the height of a
        # row of structures: the cut of each panel is that of the flat panel (which holds all the new look draws: checked
        # for the chignolin and MAP2K1 rows, where the new content ends inside the flat box on every side)
        cut = C._content_box

        def content_box(stem: str, pad: int = 14):
            ins, C.INS = C.INS, SETS["flat"]
            try:
                return cut(stem, pad)
            finally:
                C.INS = ins

        C._content_box = content_box
    print("wrote", CF.fig_case_body(None), flush=True)
    from scripts.paper import p38_two_site_figure

    argv, sys.argv = sys.argv, [sys.argv[0]]
    try:
        p38_two_site_figure.main()
    finally:
        sys.argv = argv
    sys.path.insert(0, str(REPO / "scripts/paper/prx_figures/evals"))
    import truetype_fonts

    for name in FIGS:
        print(name, "fonts converted:", truetype_fonts.fix(str(out / name)), flush=True)


def _pix(path: Path, dpi: int = 150):
    import pymupdf

    pg = pymupdf.open(path)[0]
    pm = pg.get_pixmap(dpi=dpi, alpha=False)
    return np.frombuffer(pm.samples, np.uint8).reshape(pm.height, pm.width, pm.n)[..., :3].astype(int), pg


def diff(a: Path, b: Path, tag: str, tol: int = 24) -> dict:
    """Page sizes, the differing pixels at 150 dpi (their share and their boxes on a coarse grid), the words and the
    vector paths of the two pages."""
    import pymupdf
    from scipy import ndimage

    A, pa = _pix(a)
    B, pb = _pix(b)
    rec = {"a": str(a), "b": str(b), "size_a_pt": [round(pa.rect.width, 2), round(pa.rect.height, 2)],
           "size_b_pt": [round(pb.rect.width, 2), round(pb.rect.height, 2)]}
    if A.shape != B.shape:
        rec["same_size"] = False
        return rec
    D = np.abs(A - B).max(-1) > tol
    rec.update(same_size=True, differing_pixels=int(D.sum()), share=float(D.mean()))
    lab, n = ndimage.label(ndimage.binary_dilation(D, iterations=12))
    boxes = []
    for sl in ndimage.find_objects(lab):
        y, x = sl
        boxes.append([round(x.start / D.shape[1], 3), round(y.start / D.shape[0], 3), round(x.stop / D.shape[1], 3), round(y.stop / D.shape[0], 3),
                      int(D[sl].sum())])
    rec["boxes_x0_y0_x1_y1_pixels"] = sorted(boxes, key=lambda q: -q[4])[:14]
    wa, wb = [(w[4], round(w[0], 1), round(w[1], 1)) for w in pa.get_text("words")], [(w[4], round(w[0], 1), round(w[1], 1)) for w in pb.get_text("words")]
    rec["words_identical"] = wa == wb
    rec["n_words"] = [len(wa), len(wb)]
    da, db = pa.get_drawings(), pb.get_drawings()
    ra = [tuple(round(v, 1) for v in d["rect"]) for d in da]
    rb = [tuple(round(v, 1) for v in d["rect"]) for d in db]
    rec["n_paths"] = [len(da), len(db)]
    rec["paths_identical"] = ra == rb
    if D.any():  # the page of b with the differing pixels in red, for a look
        img = B.copy().astype(np.uint8)
        img[D] = [220, 30, 30]
        pm = pymupdf.Pixmap(pymupdf.csRGB, img.shape[1], img.shape[0], np.ascontiguousarray(img).tobytes(), 0)
        (CASES / "diffs").mkdir(exist_ok=True)
        pm.save(str(CASES / "diffs" / f"{tag}.png"))
    return rec


def compare() -> None:
    out = {}
    for name in FIGS:
        base, new = FIG_DIR["flat"] / name, FIG_DIR["perfect"] / name
        out[name] = {}
        if base.exists():
            out[name]["baseline_vs_committed"] = diff(PAPER / name, base, f"{Path(name).stem}_baseline_vs_committed")
        if base.exists() and new.exists():
            out[name]["perfect_vs_baseline"] = diff(base, new, f"{Path(name).stem}_perfect_vs_baseline")
        chk = FIG_DIR["flatcheck"] / name
        if base.exists() and chk.exists():
            out[name]["flatcheck_vs_baseline"] = diff(base, chk, f"{Path(name).stem}_flatcheck_vs_baseline")
        for k, r in out[name].items():
            print(f"{name} {k}: sizes {r['size_a_pt']} / {r['size_b_pt']}, differing pixels {r.get('differing_pixels')} "
                  f"({100 * r.get('share', 0):.3f}%), words identical {r.get('words_identical')}, paths identical {r.get('paths_identical')} "
                  f"{r.get('n_paths')}")
            for bx in r.get("boxes_x0_y0_x1_y1_pixels", [])[:8]:
                print("      box", bx)
    (CASES / "compare.json").write_text(json.dumps(out, indent=1))


def check_json(a: str, b: str) -> None:
    """Sizes, scales, anchors and arrows of the re-rendered panels in set ``b`` against set ``a``."""
    worst = {}
    for fig, prefixes in STEMS.items():
        for p in sorted(SETS[a].glob("*.json")):
            if not p.stem.startswith(prefixes) or not (SETS[b] / p.name).exists():
                continue
            da, db = json.loads(p.read_text()), json.loads((SETS[b] / p.name).read_text())
            if "size" not in da:
                continue
            dev = [abs(x - y) for x, y in zip(da["size"], db["size"])]
            dev.append(abs(da["px_per_A"] - db["px_per_A"]))
            for k, v in da["anchors"].items():
                if k in db["anchors"]:
                    dev += [abs(x - y) for x, y in zip(v, db["anchors"][k])]
                else:
                    dev.append(1e9)
            if len(da["arrows"]) != len(db["arrows"]) or len(da.get("arcs", [])) != len(db.get("arcs", [])) or len(da.get("lines", [])) != len(db.get("lines", [])):
                dev.append(1e9)
            else:
                for x, y in zip(da["arrows"], db["arrows"]):
                    dev += [abs(u - v) for u, v in zip(x["from"] + x["to"], y["from"] + y["to"])]
            worst[p.stem] = round(float(max(dev)), 3)
            print(f"  {fig:9s} {p.stem:34s} largest deviation {worst[p.stem]} px (size {db['size']}, {len(db['arrows'])} arrows, {len(db['anchors'])} anchors)")
    print("largest deviation over all panels:", max(worst.values()) if worst else None, "px")
    (CASES / f"check_json_{a}_{b}.json").write_text(json.dumps(worst, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("copy")
    r = sub.add_parser("render")
    r.add_argument("--set", choices=("perfect", "flatcheck"), required=True)
    r.add_argument("--what", nargs="+", choices=("chignolin", "mek1", "src", "p38"), required=True)
    b = sub.add_parser("build")
    b.add_argument("--set", choices=tuple(SETS), required=True)
    sub.add_parser("compare")
    sub.add_parser("recrop")
    c = sub.add_parser("check-json")
    c.add_argument("a")
    c.add_argument("b")
    a = ap.parse_args()
    if a.cmd == "copy":
        copy()
    elif a.cmd == "render":
        render(a.set, a.what)
    elif a.cmd == "build":
        build(a.set)
    elif a.cmd == "compare":
        compare()
    elif a.cmd == "recrop":
        recrop()
    else:
        check_json(a.a, a.b)


if __name__ == "__main__":
    main()

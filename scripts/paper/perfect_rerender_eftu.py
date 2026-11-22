#!/usr/bin/env python
"""The perfect_viz look on the structure panels of the EF-Tu figures (Figures 8 to 13), 22 Nov 2026.

The user, after Figure 14 was redrawn with the look of ``perfect_viz`` (``scripts/paper/perfect_look.py``): "Yes, roll
it out". This wrapper does for the six EF-Tu figures what ``perfect_rerender_cases.py`` does for Figures 4 to 7: it
re-renders their panels with that look and rebuilds the figures, without editing a shared module or a builder and
without writing into the folders that the other figures and sessions read.

Everything goes under ``outputs/analysis/perfect_look_20261122/eftu/``:

* ``shadow``: a stand-in for the analysis tree ``outputs/analysis/eftu_expanded_20261101``. Its top-level files are
  real copies (renderers rewrite the ``*_insets.json`` indices there), its ``structures_temp`` is a real empty folder,
  the other subfolders are symlinks (read-only inputs), and ``insets`` is a symlink to one of the three sets below,
  switched by every command (so run one command at a time);
* ``insets_flat`` (an untouched copy of the tree's renders: the baseline), ``insets`` (the copy that receives the new
  renders) and ``insets_flatcheck`` (a re-render in the paper's own look, which tells a change of a renderer from a
  change of look, and which gives each panel's frame in its full render);
* ``apo_flat``, ``apo``, ``apo_flatcheck``: the same three for ``outputs/analysis/paper_insets``, from which the
  nucleotide-free figure reads the landscape target ``cryptic``;
* ``figures_flat``, ``figures``, ``figures_flatcheck``: the built figures.

The modules are pointed at the shadow through their own variables (``eftu_biochemical_figure.DEFAULT_EXPANDED_DIR``,
``eftu_cycle_panel.EXPANDED`` / ``OUT``, ``render_paper_insets.OUT`` / ``TMP`` / ``STRUCT``, ``case_figure_draw.INS``),
and every file a builder opens under a render folder is logged (``reads_<set>_<figure>.json``), so the list of panels
that a figure draws is measured, not assumed.

As in ``perfect_rerender_cases.py``, a new full render is cut with the frame of the paper's own panel and the stored
JSON is kept, so sizes, anchors and arrows are those of the flat panels exactly; the grey of the first structure is
#d5dcd7 for ribbons and #a9b3ad for sticks.

The builders also measure what a panel draws (``case_figure_draw._content_box`` for the rows of structures, the common
crop of the aurodox path-1 grid, the free space a label is placed in), so thinner ribbons would move rows and labels
by a few points. A figure of the new look is therefore built from the flat panels, exactly as the baseline, and only
the pixels shown are exchanged: ``pyplot.imread`` remembers which flat file an array came from and ``Axes.imshow``
shows the new render of that file in its place (same shape, checked). Page size, words and vector paths are then the
baseline's by construction.

    source /scratch/mh7373/texlive/env.sh; P="nice .pixi/envs/default/bin/python -P -W ignore scripts/paper/perfect_rerender_eftu.py"
    PYTHONPATH=src:. $P prepare
    PYTHONPATH=src:. $P build --set flat                 # baseline, compared with the committed figures
    PYTHONPATH=src:. $P render --set flatcheck ; PYTHONPATH=src:. $P render --set perfect   # about 5 min each
    PYTHONPATH=src:. $P recrop                           # asserts nothing; prints panels that differ or lose pixels
    PYTHONPATH=src:. $P build --set perfect [--fig gdp]  # the builder's own environment variables pass through
    PYTHONPATH=src:. $P compare

Two sets can be rendered at the same time with a second stand-in: ``cp -a shadow shadow2`` once, then
``EFTU_SHADOW=shadow2`` on one of the two ``render`` commands. On 22 Nov 2026 every panel of the six figures re-rendered
in the paper's own look was pixel-identical to the stored one (49 panels; the state-1 close-up of the GppNHp panel
after ``DROP_TOP``), no new render lost a drawn pixel to its frame, and every rebuilt figure had the page size, words
and vector paths of its baseline, which itself matched the committed figure pixel for pixel.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
REAL = REPO / "outputs/analysis/eftu_expanded_20261101"
FLAT_SRC = REPO / "outputs/analysis/paper_insets"
EFTU = REPO / "outputs/analysis/perfect_look_20261122/eftu"
#: EFTU_SHADOW names a second stand-in (a copy of ``shadow`` made with ``cp -a``), so that two sets can be rendered at
#: the same time: each stand-in has its own ``insets`` link
SHADOW = EFTU / os.environ.get("EFTU_SHADOW", "shadow")
SETS = {"flat": EFTU / "insets_flat", "perfect": EFTU / "insets", "flatcheck": EFTU / "insets_flatcheck"}
APO = {"flat": EFTU / "apo_flat", "perfect": EFTU / "apo", "flatcheck": EFTU / "apo_flatcheck"}
FIG_DIR = {"flat": EFTU / "figures_flat", "perfect": EFTU / "figures", "flatcheck": EFTU / "figures_flatcheck"}
PAPER = REPO / "third_party/boltz-tps-paper/figures"
FIGS = {"cycle": "fig_cell_eftu_cycle.pdf", "apo": "fig_cell_eftu_apo.pdf", "gtp": "fig_cell_eftu_gtp_branch.pdf",
        "gdp": "fig_cell_eftu_gdp_branch.pdf", "aurodox": "fig_cell_eftu_aurodox.pdf", "branches": "fig_cell_eftu_aurodox_branches.pdf"}
GHOST_STICK = "#a9b3ad"
SKIP_DIRS = ("insets", "structures_temp")  # never linked; backups are left out as well
PY = [sys.executable, "-P", "-W", "ignore", str(Path(__file__).resolve())]


# ------------------------------------------------------------------------------------------------ the shadow tree
def prepare() -> None:
    SHADOW.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(REAL.iterdir()):
        dst = SHADOW / p.name
        if p.is_dir():
            if p.name in SKIP_DIRS or "backup" in p.name:
                continue
            if not dst.exists():
                dst.symlink_to(p, target_is_directory=True)
        elif p.is_file():
            if dst.is_symlink():
                dst.unlink()
            shutil.copyfile(p, dst)
            n += 1
    (SHADOW / "structures_temp").mkdir(exist_ok=True)
    print(f"shadow: {n} top-level files copied, subfolders linked: {sorted(q.name for q in SHADOW.iterdir() if q.is_symlink())}")
    files = [p for p in sorted((REAL / "insets").iterdir()) if p.is_file() and p.suffix in (".png", ".json")]
    for d in SETS.values():
        d.mkdir(parents=True, exist_ok=True)
        for p in files:
            shutil.copyfile(p, d / p.name)
        print(f"copied {len(files)} renders to {d}")
    files = [p for p in sorted(FLAT_SRC.iterdir()) if p.is_file() and p.suffix in (".png", ".json") and not p.name.endswith("_full.png")]
    for d in APO.values():
        d.mkdir(parents=True, exist_ok=True)
        for p in files:
            shutil.copyfile(p, d / p.name)
        print(f"copied {len(files)} landscape renders to {d}")


def point(which: str) -> None:
    """The shadow's ``insets`` is the set ``which``, and the modules look at the shadow."""
    link = SHADOW / "insets"
    if link.is_symlink() or link.exists():
        assert link.is_symlink(), f"{link} must be a symlink"
        link.unlink()
    link.symlink_to(SETS[which], target_is_directory=True)
    from scripts.paper import eftu_biochemical_figure as B
    from scripts.paper import eftu_cycle_panel as P

    B.DEFAULT_EXPANDED_DIR = SHADOW
    P.EXPANDED = SHADOW
    P.OUT = SHADOW / "insets"


def log_reads(tag: str):
    """Every file opened under a render folder from now on, written to ``reads_<tag>.json`` by the returned function."""
    seen: dict[str, int] = {}
    roots = [str(SHADOW / "insets"), *(str(d) for d in SETS.values()), *(str(d) for d in APO.values()), str(REAL / "insets"), str(FLAT_SRC)]

    def hook(event, args):
        if event == "open" and args and isinstance(args[0], (str, os.PathLike)):
            s = os.fspath(args[0])
            if any(s.startswith(r) for r in roots):
                seen[s] = seen.get(s, 0) + 1

    sys.addaudithook(hook)

    def flush() -> dict:
        (EFTU / f"reads_{tag}.json").write_text(json.dumps(sorted(seen), indent=1))
        real = [s for s in seen if s.startswith(str(REAL / "insets")) or s.startswith(str(FLAT_SRC))]
        if real:
            print(f"WARNING: {len(real)} reads from the real render folders, e.g. {real[:3]}", flush=True)
        return seen

    return flush


# ------------------------------------------------------------------------------------------------ the renders
#: the renderers of each figure's panels, in the order their chains need (a close-up reads the camera of its whole view
#: from that view's JSON); each step runs in a process of its own, since most launch PyMOL themselves
RENDER_STEPS = {
    "cycle": [("cycle",)],
    "apo": [("cryptic",)],
    "gdp": [("gdpins", "whole", "site")],
    "gtp": [("gdpins", "gnp-whole", "gnp-site"), ("branch", "ternary")],
    "branches": [("plane", "aurodox-antibiotic"), ("branch", "aurodox")],
    "aurodox": [("hinge",)],
}
#: PyMOL settings on top of the look, per step (none needed so far)
STEP_SETTINGS: dict = {}
#: Items left out of one panel's top layer (the start of their selection text), so that the panel is the stored one.
#: The stored close-ups of the GppNHp panel date from 21 Nov 09:50, before ``eftu_gdp_insets.render_zooms`` drew the
#: grey switch of the first structure into every frame: in the stored state-1 frame the switch is slate, whereas the
#: present code lays its own grey copy over it. (The stored JSON of these frames, with one straight arrow each, is
#: kept as it is for the same reason.)
DROP_TOP = {"path_gnp-switch_S1": "ref and "}


def look(which: str, extra: dict | None = None):
    """The look of the set for this process: nothing for the paper's own, ``perfect_look`` and the darker grey of
    reference sticks for the new one (as ``perfect_rerender_cases.point_renders``)."""
    from scripts.progress_report import inset_style as st
    from scripts.progress_report import render_paper_insets as rpi

    if which != "perfect":
        return rpi
    from scripts.paper import perfect_look

    perfect_look.install(st)
    inner = st.setup

    def setup(cmd_) -> None:
        inner(cmd_)
        cmd_.set_color("ghost_stick", st.rgb(GHOST_STICK))
        for k, v in (extra or {}).items():
            cmd_.set(k, v)

    st.setup = setup
    show0 = rpi.show_set

    def show_set(items) -> None:
        show0([(s, r, "ghost_stick" if (r == "sticks" and c == "ghost") else c) for s, r, c in items])

    rpi.show_set = show_set
    return rpi


def stored_panels(rpi) -> None:
    """``render_paper_insets.render`` without the items of ``DROP_TOP``."""
    render0 = rpi.render

    def render(stem, view, size, **kw):
        if stem in DROP_TOP and "top" in kw:
            kw["top"] = [it for it in kw["top"] if not it[0].startswith(DROP_TOP[stem])]
        return render0(stem, view, size, **kw)

    rpi.render = render


def render_one(which: str, step: list[str]) -> None:
    kind, *args = step
    point(which)
    rpi = look(which, STEP_SETTINGS.get(kind))
    stored_panels(rpi)
    if kind == "cycle":
        from scripts.paper import eftu_cycle_panel as P

        P.render()
    elif kind == "cryptic":  # a landscape target: the real ``landscape_states`` is read, the renders go to the copy
        import pymol
        from pymol import cmd

        from scripts.paper import render_path_insets as R

        pymol.finish_launching(["pymol", "-qc"])
        rpi.cmd = cmd
        rpi.OUT, rpi.TMP = APO[which], APO[which] / "layers"
        rpi.TMP.mkdir(exist_ok=True)
        assert R.rpi is rpi
        print("cryptic", [r["key"] for r in R.render_target("cryptic")], flush=True)
    elif kind == "gdpins":
        from scripts.paper import eftu_gdp_insets as GI

        argv, sys.argv = sys.argv, [sys.argv[0], *args]
        try:
            GI.main()
        finally:
            sys.argv = argv
    elif kind == "branch":
        from scripts.paper import eftu_branch_insets as BI

        (BI.render_ternary if args[0] == "ternary" else BI.render_aurodox)()
    elif kind == "plane":
        from scripts.paper import render_anchored_insets as A

        argv, sys.argv = sys.argv, [sys.argv[0], "--eftu", *args]
        try:
            A.main()
        finally:
            sys.argv = argv
    elif kind == "hinge":
        from scripts.paper import eftu_aurodox_hinge_insets as H

        H.render()
    else:
        raise SystemExit(f"unknown step {step}")


def render(which: str, what: list[str]) -> None:
    for fig in what:
        for step in RENDER_STEPS[fig]:
            log = EFTU / f"render_{which}_{fig}_{'_'.join(step)}.log"
            with log.open("w") as fh:
                r = subprocess.run([*PY, "render-one", "--set", which, "--step", *step], stdout=fh, stderr=subprocess.STDOUT)
            print(f"render {which} {fig} {' '.join(step)}: exit {r.returncode} ({log.name})", flush=True)


def stems_read(fig: str) -> list[str]:
    """The stems of the PNG files that the baseline build of a figure opened."""
    reads = json.loads((EFTU / f"reads_flat_{fig}.json").read_text())
    return sorted({Path(s).name[:-4] for s in reads if s.endswith(".png")})


def recrop(figs: list[str]) -> None:
    """The new full renders cut with the frames of the flat panels; the flat JSON files kept (and ``cycle.json``)."""
    from PIL import Image

    def bbox(a):
        ys, xs = np.nonzero(a[..., 3] > 0)
        return int(xs.min()), int(ys.min())

    report = json.loads((EFTU / "recrop.json").read_text()) if (EFTU / "recrop.json").exists() else {}
    for fig in figs:
        dirs = APO if fig == "apo" else SETS
        for stem in stems_read(fig):
            flat = np.asarray(Image.open(dirs["flat"] / f"{stem}.png").convert("RGBA"))
            Cc = np.asarray(Image.open(dirs["flatcheck"] / f"{stem}.png").convert("RGBA"))
            same = Cc.shape == flat.shape and np.array_equal(Cc, flat)
            rec = {"figure": fig, "flatcheck_identical": bool(same)}
            if not same:
                n = int((np.abs(Cc.astype(int) - flat.astype(int)).max(-1) > 8).sum()) if Cc.shape == flat.shape else -1
                rec["flatcheck_differing_pixels"] = n
                print(f"  {stem:38s} the re-render in the paper's look differs from the stored panel ({Cc.shape} vs {flat.shape}, {n} pixels)")
                report[stem] = rec
                continue
            F = np.asarray(Image.open(dirs["flatcheck"] / f"{stem}_full.png").convert("RGBA"))
            (fx, fy), (cx, cy) = bbox(F), bbox(Cc)
            l, t_ = fx - cx, fy - cy
            h, w = Cc.shape[:2]
            if not (l >= 0 and t_ >= 0 and F[t_:t_ + h, l:l + w].shape == Cc.shape and np.array_equal(F[t_:t_ + h, l:l + w], Cc)):
                print(f"  {stem:38s} frame of the flat panel not found in its full render")
                report[stem] = {**rec, "frame_found": False}
                continue
            P = np.asarray(Image.open(dirs["perfect"] / f"{stem}_full.png").convert("RGBA"))
            assert P.shape == F.shape, (stem, P.shape, F.shape)
            outside = P[..., 3] > 8
            outside[t_:t_ + h, l:l + w] = False
            Image.fromarray(np.ascontiguousarray(P[t_:t_ + h, l:l + w]), "RGBA").save(dirs["perfect"] / f"{stem}.png")
            if (dirs["flat"] / f"{stem}.json").exists():
                shutil.copyfile(dirs["flat"] / f"{stem}.json", dirs["perfect"] / f"{stem}.json")
            report[stem] = {**rec, "frame_found": True, "frame_l_t_w_h": [l, t_, w, h], "drawn_pixels_cut_off": int(outside.sum())}
            print(f"  {stem:38s} frame {l},{t_} {w}x{h}; drawn pixels outside the frame: {int(outside.sum())}")
        if fig == "cycle":
            shutil.copyfile(SETS["flat"] / "cycle.json", SETS["perfect"] / "cycle.json")
    (EFTU / "recrop.json").write_text(json.dumps(report, indent=1))


# ------------------------------------------------------------------------------------------------ the figures
def show_set_pixels(which: str) -> dict:
    """From now on an image read from a flat panel is shown as the panel of the set ``which`` (see the module text).
    Returns the counts of panels read and exchanged."""
    import matplotlib.pyplot as plt
    from matplotlib.axes import Axes

    pairs = [(SETS["flat"].resolve(), SETS[which]), (APO["flat"].resolve(), APO[which])]
    seen: dict[int, tuple] = {}
    count = {"read": 0, "shown_new": 0, "missing": []}
    imread0, imshow0 = plt.imread, Axes.imshow

    def imread(fname, *a, **k):
        arr = imread0(fname, *a, **k)
        p = Path(os.fspath(fname)).resolve()
        for flat, new in pairs:
            if p.parent == flat:
                count["read"] += 1
                if (new / p.name).exists():
                    seen[id(arr)] = (arr, new / p.name)  # the array is kept, so its id is not reused
                else:
                    count["missing"].append(p.name)
        return arr

    def imshow(self, X, *a, **k):
        ent = seen.get(id(X))
        if ent is None and getattr(X, "base", None) is not None and id(X.base) in seen:  # a cut of a panel
            base, path = seen[id(X.base)]
            off = X.__array_interface__["data"][0] - base.__array_interface__["data"][0]
            r, c = off // base.strides[0], (off % base.strides[0]) // base.strides[1]
            new = imread0(path)
            assert new.shape == base.shape, (path, new.shape, base.shape)
            count["shown_new"] += 1
            return imshow0(self, new[r:r + X.shape[0], c:c + X.shape[1]], *a, **k)
        if ent is not None and ent[0] is X:
            new = imread0(ent[1])
            assert new.shape == X.shape, (ent[1], new.shape, X.shape)
            count["shown_new"] += 1
            X = new
        return imshow0(self, X, *a, **k)

    plt.imread = imread
    Axes.imshow = imshow
    return count


def build_one(which: str, fig: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    point("flat")  # every set is laid out from the flat panels; a new set differs in the pixels shown
    flush = log_reads(f"{which}_{fig}")
    out = FIG_DIR[which]
    out.mkdir(parents=True, exist_ok=True)
    from scripts.paper import case_figure_draw as C

    count = show_set_pixels(which) if which != "flat" else None

    if fig == "cycle":
        from scripts.paper.body_figures import eftu_cycle

        print("wrote", eftu_cycle.build(out, png=False), flush=True)
    elif fig in ("apo", "gdp"):
        from scripts.paper.body_figures import eftu_apo_gdp as M

        if fig == "apo":
            C.INS = APO["flat"]
        print("wrote", M.FIGURES[fig](out), flush=True)
    else:
        from scripts.paper.body_figures import eftu_gtp_aurodox as G

        argv, sys.argv = sys.argv, [sys.argv[0], "--out", str(out), "--only", fig]
        try:
            G.main()
        finally:
            sys.argv = argv
    flush()
    if count is not None:
        print(f"panels: {count['read']} flat images read, {count['shown_new']} shown from the set '{which}', "
              f"without a counterpart: {sorted(set(count['missing']))}", flush=True)


def build(which: str, figs: list[str]) -> None:
    for fig in figs:  # one process each, as the builders themselves run
        r = subprocess.run([*PY, "build-one", "--set", which, "--fig", fig])
        print(f"build {which} {fig}: exit {r.returncode}", flush=True)


# ------------------------------------------------------------------------------------------------ comparisons
def compare(figs: list[str]) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import perfect_rerender_cases as PC

    PC.CASES = EFTU  # its ``diff`` writes the marked pages under ``<CASES>/diffs``
    out = {}
    for fig in figs:
        name = FIGS[fig]
        base, new, chk = FIG_DIR["flat"] / name, FIG_DIR["perfect"] / name, FIG_DIR["flatcheck"] / name
        out[name] = {}
        if base.exists():
            out[name]["baseline_vs_committed"] = PC.diff(PAPER / name, base, f"{Path(name).stem}_baseline_vs_committed")
        if base.exists() and new.exists():
            out[name]["perfect_vs_baseline"] = PC.diff(base, new, f"{Path(name).stem}_perfect_vs_baseline")
        if base.exists() and chk.exists():
            out[name]["flatcheck_vs_baseline"] = PC.diff(base, chk, f"{Path(name).stem}_flatcheck_vs_baseline")
        for k, r in out[name].items():
            print(f"{name} {k}: sizes {r['size_a_pt']} / {r['size_b_pt']}, differing pixels {r.get('differing_pixels')} "
                  f"({100 * r.get('share', 0):.3f}%), words identical {r.get('words_identical')}, paths identical {r.get('paths_identical')} "
                  f"{r.get('n_paths')}")
            for bx in r.get("boxes_x0_y0_x1_y1_pixels", [])[:8]:
                print("      box", bx)
    old = json.loads((EFTU / "compare.json").read_text()) if (EFTU / "compare.json").exists() else {}
    (EFTU / "compare.json").write_text(json.dumps({**old, **out}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    b = sub.add_parser("build")
    b.add_argument("--set", choices=tuple(SETS), required=True)
    b.add_argument("--fig", nargs="+", choices=tuple(FIGS), default=list(FIGS))
    b1 = sub.add_parser("build-one")
    b1.add_argument("--set", choices=tuple(SETS), required=True)
    b1.add_argument("--fig", choices=tuple(FIGS), required=True)
    c = sub.add_parser("compare")
    c.add_argument("--fig", nargs="+", choices=tuple(FIGS), default=list(FIGS))
    r = sub.add_parser("render")
    r.add_argument("--set", choices=("perfect", "flatcheck"), required=True)
    r.add_argument("--what", nargs="+", choices=tuple(FIGS), default=list(FIGS))
    r1 = sub.add_parser("render-one")
    r1.add_argument("--set", choices=("perfect", "flatcheck"), required=True)
    r1.add_argument("--step", nargs="+", required=True)
    rc = sub.add_parser("recrop")
    rc.add_argument("--fig", nargs="+", choices=tuple(FIGS), default=list(FIGS))
    a = ap.parse_args()
    if a.cmd == "prepare":
        prepare()
    elif a.cmd == "build":
        build(a.set, a.fig)
    elif a.cmd == "build-one":
        build_one(a.set, a.fig)
    elif a.cmd == "compare":
        compare(a.fig)
    elif a.cmd == "render":
        render(a.set, a.what)
    elif a.cmd == "render-one":
        render_one(a.set, a.step)
    elif a.cmd == "recrop":
        recrop(a.fig)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Figure 1's structure images in the perfect_viz look (22 Nov 2026, the user: "Update Figure 1 panels as well for
their structure visualizations!").

Panel A (the shooting move) is drawn by ``fig1_renders.py`` from ``shoot_full.npz`` and ``eftu_compact.cif``, both in
the cold archive; they are restored into ``outputs/analysis/perfect_look_20261122/fig1/restore`` (never into the
real tree) and the renderer is pointed at private folders. It is run twice, in the paper's flat look (to confirm that it
reproduces the stored images and to take their frames) and in the perfect_viz look; ``recrop`` cuts each new full
render with the frame of its flat counterpart, so every image keeps its size.

    PYTHONPATH=src:. python -P scripts/paper/perfect_rerender_fig1.py prepare
    PYTHONPATH=src:. python -P scripts/paper/perfect_rerender_fig1.py render --set flat
    PYTHONPATH=src:. python -P scripts/paper/perfect_rerender_fig1.py render --set perfect
    PYTHONPATH=src:. python -P scripts/paper/perfect_rerender_fig1.py recrop
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
WORK = REPO / "outputs/analysis/perfect_look_20261122/fig1"
REAL_DATA = REPO / "outputs/analysis/fig1_realdata/data"
REAL_STRUCT = REPO / "outputs/analysis/paper_insets/structures"
REAL_RENDERS = REPO / "outputs/analysis/fig1_realdata/renders"


def prepare() -> None:
    for real, restored, dest in ((REAL_DATA, WORK / "restore/data", WORK / "data"),
                                 (REAL_STRUCT, WORK / "restore/structures", WORK / "structures")):
        dest.mkdir(parents=True, exist_ok=True)
        for f in sorted(real.iterdir()):
            if f.is_file() and not f.name.endswith(".hf-archive.json") and not (dest / f.name).exists():
                (dest / f.name).symlink_to(f)  # read-only inputs
        for f in sorted(restored.iterdir()):
            if not (dest / f.name).exists():
                shutil.copy2(f, dest / f.name)
        print(dest, len(list(dest.iterdir())), "files")


def render(which: str) -> None:
    import sys

    sys.path.insert(0, str(REPO))
    from scripts.paper import fig1_renders as FR

    FR.DATA, FR.STRUCT, FR.OUT = WORK / "data", WORK / "structures", WORK / f"renders_{which}"
    if which == "perfect":
        from scripts.paper import perfect_look

        perfect_look.install(FR.st)
    FR.main()


def recrop() -> None:
    from PIL import Image

    from scripts.progress_report import inset_style as st

    flat, new = WORK / "renders_flat", WORK / "renders_perfect"
    report = {}
    for f in sorted(flat.glob("*.png")):
        a = np.asarray(Image.open(f).convert("RGBA"))
        ref = REAL_RENDERS / f.name
        same = ref.exists() and np.asarray(Image.open(ref).convert("RGBA")).shape == a.shape and \
            int((np.abs(np.asarray(Image.open(ref).convert("RGBA")).astype(int) - a.astype(int)).max(-1) > 8).sum()) == 0
        box = st.crop_box(flat / "layers" / f"{f.stem}_full.png", pad=6)
        Image.open(new / "layers" / f"{f.stem}_full.png").crop(box).save(new / f.name)
        report[f.name] = {"flat_reproduces_stored": bool(same), "size": list(a.shape[:2][::-1])}
        print(f"{f.name}: flat render {'reproduces' if same else 'DIFFERS FROM'} the stored image; size {a.shape[1]}x{a.shape[0]}")
    shutil.copy2(flat / "renders.json", new / "renders.json")
    (WORK / "recrop.json").write_text(json.dumps(report, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("prepare", "render", "recrop"))
    ap.add_argument("--set", choices=("flat", "perfect"), default="flat")
    a = ap.parse_args()
    {"prepare": prepare, "render": lambda: render(a.set), "recrop": recrop}[a.step]()


if __name__ == "__main__":
    main()

"""Combine the drags of one system and energy function: profile out and back, reliability numbers.

    python -m tps_cofolding_paper.adiabatic_mapping.report chignolin amber [--tag T]

Reads ``<output>/<system>/<backend><tag>/rep*.npz`` and writes ``summary.json`` there
(:func:`tps_cofolding.adiabatic_mapping.report.summarize`).
"""
from __future__ import annotations

import argparse
import json

from tps_cofolding.adiabatic_mapping import report as R
from tps_cofolding_paper.adiabatic_mapping import systems
from tps_cofolding_paper.settings import PaperPaths


def summary(system: str, backend: str, paths: PaperPaths, tag: str = "") -> dict:
    S = systems.build(system, paths)
    folder = paths.output_dir / system / (backend + tag)
    d = R.load_drags(folder, S.atoms)
    meta = json.load((folder / "meta.json").open()) if (folder / "meta.json").is_file() else {}
    stride = int(meta.get("stride", 1))
    marks = {k: min(int(round(i / stride)), len(d["path"]) - 1) for k, i in S.marks.items()}
    return R.summarize(d, marks)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("system")
    ap.add_argument("backend")
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)
    paths = PaperPaths.from_env()
    res = summary(a.system, a.backend, paths, a.tag)
    (paths.output_dir / a.system / (a.backend + a.tag) / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("energy_") and not k.startswith("rmsd_")}, indent=1))


if __name__ == "__main__":
    main()

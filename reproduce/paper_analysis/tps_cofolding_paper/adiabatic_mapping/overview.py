"""All dragged systems side by side: the energy a system pays along each model string, with the model's landscape.

    python -m tps_cofolding_paper.adiabatic_mapping.overview [system ...]

Reads the refined drags of every system and energy function that has finished and writes ``<output>/overview.json``
and ``overview.md`` (a table). Systems without a finished drag are listed as missing.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from tps_cofolding.adiabatic_mapping import report as R
from tps_cofolding_paper.adiabatic_mapping import systems
from tps_cofolding_paper.settings import PaperPaths

NAME = {"amber": "ff14SB/GAFF, implicit solvent", "amaro": "AMARO (protein only)"}
TITLE = {
    "chignolin": "Chignolin", "mek1": "MAP2K1–FZC", "p38_apo": "p38α, ligand-free (Tyr35 gate)",
    "eftu_apo": "EF-Tu, nucleotide-free", "eftu_gnp_switch": "EF-Tu·GppNHp, switch I",
    "eftu_gdp_couple": "EF-Tu·GDP, domain I and switch I", "eftu_ternary": "EF-Tu ternary complex",
    "eftu_aurodox": "EF-Tu·GDP·aurodox, main path", "eftu_aurodox_b2": "EF-Tu·GDP·aurodox, branch 2",
    "eftu_aurodox_b3": "EF-Tu·GDP·aurodox, branch 3", "eftu_aurodox_b4": "EF-Tu·GDP·aurodox, branch 4",
    "eftu_aurodox_b5": "EF-Tu·GDP·aurodox, branch 5",
    "rnp_8a3a_kyr": "8A3A–KYR", "rnp_8c3u_t9c": "8C3U–T9C", "rnp_8cjg_uv3": "8CJG–UV3",
}


def collect(names: list[str], paths: PaperPaths) -> dict:
    out = {}
    for name in names:
        try:
            S = systems.build(name, paths)
        except Exception as exc:  # noqa: BLE001 - a system whose inputs are not on disk
            out[name] = {"error": f"{type(exc).__name__}: {exc}"}
            continue
        entry = {"marks": {k: int(v) for k, v in S.marks.items()}, "cv_names": S.cv_names, "n_points": int(len(S.path)),
                 "path": np.asarray(S.path, dtype=float).round(6).tolist(),
                 "model_F": [float(v) for v in S.model_landscape] if S.model_landscape is not None else None, "backends": {}}
        for be in S.backends:
            folder = paths.output_dir / name / be
            if not list(folder.glob("rep*.npz")):
                entry["backends"][be] = {"status": "not run"}
                continue
            try:
                d = R.load_drags(folder, S.atoms)
            except R.NoUsableDrag as exc:
                entry["backends"][be] = {"status": f"no usable drag: {exc}"}
                continue
            if "ref_u" not in d:
                entry["backends"][be] = {"status": "not refined"}
                continue
            entry["backends"][be] = {"status": "done", **R.refined_profiles(d, S.marks, len(S.path))}
        out[name] = entry
    return out


def table(data: dict) -> str:
    rows = ["| system | force field | usable starts | energy at the marked states, each start from its own first point: median (min to max), kcal/mol "
            "| highest point of the median | largest step of any start | spread of the starts at the first point | RMSD to model structures (Å, min/median/max) |",
            "|---|---|---|---|---|---|---|---|"]
    for name, e in data.items():
        if "error" in e:
            rows.append(f"| {TITLE.get(name, name)} | | | not prepared: {e['error']} | | | | |")
            continue
        for be, b in e["backends"].items():
            if b.get("status") != "done":
                rows.append(f"| {TITLE.get(name, name)} | {NAME[be]} | | {b['status']} | | | | |")
                continue
            marks = ", ".join(f"{k}: {v[0]} ({v[1]} to {v[2]})" for k, v in b["at_marks"].items())
            rows.append(f"| {TITLE.get(name, name)} | {NAME[be]} | {b['n_usable']} (dropped {len(b['dropped'])}) | {marks} | "
                        f"{b['highest']['kcal']} at point {b['highest']['index']} | {b['largest_step']} | "
                        f"{b['spread_of_starts_at_first_point']} | {' / '.join(str(v) for v in b['rmsd_to_model'])} |")
    return "\n".join(rows) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("systems", nargs="*", default=list(systems.SYSTEMS))
    a = ap.parse_args(argv)
    paths = PaperPaths.from_env()
    data = collect(a.systems, paths)
    (paths.output_dir / "overview.json").write_text(json.dumps(data, indent=1))
    (paths.output_dir / "overview.md").write_text(table(data))
    print(table(data))


if __name__ == "__main__":
    main()

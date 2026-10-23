"""Raw heavy-atom distances of named atom pairs over the scored structures of a cell (amber_ff env: reads the template with OpenMM).

    python -m scripts.progress_report.energetics_pair_distances

Writes ``<energetics dir>/mek1/iid/pair_distances.npz``: the MAP2K1 side-chain pairs behind the clashes (Arg225-Arg270 and
Asp247-Lys289), one distance per scored structure, the structure's weight and its row index.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / "outputs/analysis/energetics_freeze_20261020"
PAIRS = {
    "ARG225 NH2 - ARG270 NH2": (("ARG", "225", "NH2"), ("ARG", "270", "NH2")),
    "ARG225 CZ - ARG270 CZ": (("ARG", "225", "CZ"), ("ARG", "270", "CZ")),
    "ASP247 OD2 - LYS289 NZ": (("ASP", "247", "OD2"), ("LYS", "289", "NZ")),
    "ASP247 OD1 - LYS289 NZ": (("ASP", "247", "OD1"), ("LYS", "289", "NZ")),
}


def main(target: str = "mek1", method: str = "iid") -> None:
    from openmm import app

    o = OUT / target / method
    meta = json.loads((o / "selection.json").read_text())
    sel = np.load(o / "selection.npz")
    amber = np.load(o / "amber.npz", allow_pickle=True)
    done = np.flatnonzero(np.isfinite(amber["bond"]))
    top = app.PDBxFile(meta["template"]).topology
    idx = {(a.residue.name, a.residue.id, a.name): a.index for a in top.atoms()}
    xyz = np.load(Path(meta["cell"]) / "tps_terminal_ensemble.npz", mmap_mode="r")["coords"]
    out = {"row": done, "w": sel["w_est"][done]}
    for name, (p, q) in PAIRS.items():
        out[name] = np.array([np.linalg.norm(np.asarray(xyz[sel["term_row"][i]], float)[idx[p]]
                                             - np.asarray(xyz[sel["term_row"][i]], float)[idx[q]]) for i in done])
    np.savez(o / "pair_distances.npz", **out)
    print("wrote", o / "pair_distances.npz", len(done), "structures")


if __name__ == "__main__":
    main()

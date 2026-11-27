"""Command line of the comparison of the model with experiment and with its training set.

    python -m tps_cofolding_paper.experiment moments --target src [--method iid]
    python -m tps_cofolding_paper.experiment flexibility [--targets src eftu_cryptic ...]
    python -m tps_cofolding_paper.experiment basin-table [--targets eftu_cryptic src p38a_4fpp]
    python -m tps_cofolding_paper.experiment profiles
    python -m tps_cofolding_paper.experiment src-clamp
    python -m tps_cofolding_paper.experiment src-direction
    python -m tps_cofolding_paper.experiment eftu-gdp
    python -m tps_cofolding_paper.experiment equilibria
    python -m tps_cofolding_paper.experiment fetch-chains --target eftu_cryptic      (network)
    python -m tps_cofolding_paper.experiment deposited --target eftu_cryptic [--chains-only]
    python -m tps_cofolding_paper.experiment p38-precedents
    python -m tps_cofolding_paper.experiment tyr35-census
    python -m tps_cofolding_paper.experiment p38-poses
    python -m tps_cofolding_paper.experiment rotamers [--name Trp197]
    python -m tps_cofolding_paper.experiment mek1-scan [--entries 7XLP 7XNC ...]     (network unless cached)
    python -m tps_cofolding_paper.experiment mek1-score
    python -m tps_cofolding_paper.experiment mek1-report

Every command takes the roots of :func:`tps_cofolding_paper.settings.add_root_options`. Products go below the
``analysis`` root: the moments under ``experiment_ensembles``, everything else under ``experiment``,
``mek1_precedents`` and ``p38_pockets`` (:class:`~tps_cofolding_paper.settings.PaperPaths`). Order: ``moments``
of a target before its ``flexibility``, ``basin-table``, ``profiles``, ``src-direction`` and ``deposited``;
``src-clamp`` and ``eftu-gdp`` before ``equilibria``; ``mek1-scan`` before ``mek1-score`` before ``mek1-report``.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from tps_cofolding_paper.experiment import ensembles, equilibria, pockets, training
from tps_cofolding_paper.experiment.tables import DEPOSITED, ENSEMBLES, ROTAMERS
from tps_cofolding_paper.settings import PaperPaths, add_root_options

__all__ = ["PROFILES", "main"]

#: The per-residue panels of the paper: target, the target whose RMSF is drawn, the labels whose mean structures
#: are compared (``None``: none).
PROFILES = {
    "eftu_cryptic": (None, ("region_compact", "region_open")),
    "src": (None, None),
    "p38a_4fpp": (None, None),
    "p38a_sb203580_4fpp": (None, None),
}


def log(msg: str) -> None:
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def write_json(path: Path, document: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=1, default=float) + "\n")
    log(f"wrote {path}")
    return path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m tps_cofolding_paper.experiment", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)

    def command(name: str, help: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help)
        add_root_options(p)
        return p

    p = command("moments", "per-residue moments of one cell against its crystal references")
    p.add_argument("--target", required=True, choices=sorted(ENSEMBLES))
    p.add_argument("--method", default="iid")
    for name, text in (("flexibility", "RMSF against crystal displacement, every stored method"),
                       ("basin-table", "chance and RMSD quantiles of every label against the crystals"),
                       ("profiles", "the curves of the per-residue panels")):
        p = command(name, text)
        p.add_argument("--targets", nargs="+", default=None)
    command("src-clamp", "chance that Src releases its SH3-SH2 clamp")
    command("src-direction", "share of the fluctuations of Src along the change between its crystals")
    command("eftu-gdp", "closed switch, hairpin states and open form of EF-Tu with GDP")
    command("equilibria", "the table of measured equilibria against the model")
    p = command("fetch-chains", "search the PDB for related chains and fetch their C-alpha atoms")
    p.add_argument("--target", required=True, choices=sorted(DEPOSITED))
    p = command("deposited", "the states of a target against chains deposited before the cutoff")
    p.add_argument("--target", required=True, choices=sorted(DEPOSITED))
    p.add_argument("--chains-only", action="store_true", help="leave out the comparison with single structures")
    command("p38-precedents", "deposited p38alpha entries that hold the ligand arrangements of the model")
    command("tyr35-census", "how often the Tyr35 gate is closed in deposited p38alpha chains")
    command("p38-poses", "ligand poses of p38alpha against the crystal poses")
    p = command("rotamers", "a side-chain rotamer over the dumped structures")
    p.add_argument("--name", default="Trp197", choices=sorted(k for k, v in ROTAMERS.items() if "flipped_above" in v))
    p = command("mek1-scan", "carry the training ligands similar to 7XLP into the pocket of the model")
    p.add_argument("--entries", nargs="+", default=None, help="only these PDB entries")
    command("mek1-score", "SuCOS of both poses against every scanned ligand")
    command("mek1-report", "what the scan says about the second pose of FZC")
    a = ap.parse_args(argv)
    paths = PaperPaths.from_options(a)
    out = lambda: paths.experiment_dir  # noqa: E731 - resolved only by the commands that write there
    c = a.command
    if c == "moments":
        log(f"wrote {ensembles.moments(a.target, a.method, paths, log=log)}")
    elif c == "flexibility":
        for t in a.targets or sorted(ENSEMBLES):
            write_json(out() / "flexibility" / f"{t}.json", ensembles.flexibility_of(t, paths))
    elif c == "basin-table":
        write_json(out() / "basin_table.json", ensembles.basin_table(a.targets or ["eftu_cryptic", "src", "p38a_4fpp"], paths))
    elif c == "profiles":
        for t in a.targets or sorted(PROFILES):
            rmsf_target, pair = PROFILES.get(t, (None, None))
            curves = ensembles.profile(t, paths, rmsf_target=rmsf_target, pair=pair)
            f = out() / "profiles" / f"{t}.npz"
            f.parent.mkdir(parents=True, exist_ok=True)
            np.savez(f, **{k: np.asarray(v) for k, v in curves.items()})
            log(f"wrote {f}")
    elif c == "src-clamp":
        write_json(out() / "src_clamp.json", ensembles.src_clamp(paths, log=log))
    elif c == "src-direction":
        write_json(out() / "src_direction" / "src_direction.json", ensembles.src_direction(paths))
    elif c == "eftu-gdp":
        write_json(out() / "eftu_gdp_states.json", equilibria.eftu_gdp_states(paths))
    elif c == "equilibria":
        write_json(out() / "equilibria.json", equilibria.equilibria(paths))
    elif c == "fetch-chains":
        training.fetch_chains(a.target, paths, log=log)
    elif c == "deposited":
        write_json(out() / "training" / f"{a.target}.json", training.deposited_states(a.target, paths, not a.chains_only, log=log))
    elif c == "p38-precedents":
        write_json(out() / "training" / "p38.json", training.p38_precedents())
    elif c == "tyr35-census":
        write_json(out() / "training" / "p38_tyr35.json", training.tyr35_census())
    elif c == "p38-poses":
        write_json(paths.p38_pocket_dir / "report.json", pockets.p38_poses(paths))
    elif c == "rotamers":
        write_json(paths.p38_pocket_dir / f"rotamer_{a.name}.json", pockets.rotamers(paths, a.name))
    elif c == "mek1-scan":
        log(f"wrote {training.mek1_scan(paths, a.entries, log=log)}")
    elif c == "mek1-score":
        log(f"wrote {training.mek1_score(paths, log=log)}")
    elif c == "mek1-report":
        write_json(paths.mek1_precedent_dir / "report.json", training.mek1_report(paths))


if __name__ == "__main__":
    main()

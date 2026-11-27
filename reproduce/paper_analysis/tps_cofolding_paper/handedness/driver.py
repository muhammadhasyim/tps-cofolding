"""Handedness of the generated ligands against their crystal copies.

Boltz-2 writes no bond orders, so the handedness of a generated ligand is read from its coordinates
(:mod:`tps_cofolding.analysis.handedness`).

``aurodox``  the antibiotic of the EF-Tu complex against the ligand of 1HA3: for every stereocentre the sign of
             its signed volume, for every double bond outside a ring the side of its substituents, over evenly
             spaced independent draws and over the representative structure of every state and saddle of the
             aurodox pose plane. Writes ``aurodox.json``: per centre the chance of a mirrored copy, how many
             draws carry each number of mirrored centres, their median.
``census``   one stereocentre of the Runs N' Poses ligands UV3 and T9C in every sample of the reweighted
             ensemble: the chance of each configuration in every state, as a sum of the weights of the cell.
             Writes ``census.json``.

    python -m tps_cofolding_paper.handedness aurodox census --runs RUNS --analysis ANALYSIS

Everything is written below ``<analysis>/handedness``. ``aurodox`` needs RDKit and the ligand-template folder of
Boltz (``TPS_PAPER_BOLTZ_MOLS``); the templates are pickled molecules, so name only a folder you trust.
"""
from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from tps_cofolding.analysis import (
    HandednessSettings,
    TerminalEnsemble,
    audit_draws,
    bonded_neighbours,
    npz_member,
    reference_handedness,
    sign_census,
    signed_volumes,
    stereo_geometry,
)
from tps_cofolding.analysis.handedness import audit
from tps_cofolding.forcefields.structure import read_heavy_atoms
from tps_cofolding_paper.handedness.tables import AURODOX, CENSUS
from tps_cofolding_paper.landscapes import REGIONS, paper_targets
from tps_cofolding_paper.settings import MissingPaperData, PaperPaths, add_root_options

__all__ = ["aurodox", "census", "ligand_of", "main"]


def _log(msg: str) -> None:
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def ligand_of(path: str | Path, code: str) -> tuple[list[int], list[str], np.ndarray]:
    """The atoms of the residue ``code`` in a structure file: their positions among all atoms of the file, their
    names and their coordinates."""
    import gemmi

    st = gemmi.read_structure(str(path))
    rows = [(i, a.name, [a.pos.x, a.pos.y, a.pos.z])
            for i, (r, a) in enumerate((r, a) for ch in st[0] for r in ch for a in r) if r.name == code]
    return [r[0] for r in rows], [r[1] for r in rows], np.array([r[2] for r in rows])


def template_molecule(paths: PaperPaths, code: str) -> Any:
    """The chemical component ``code`` from the ligand-template folder of Boltz, without hydrogens."""
    import pickle

    from rdkit import Chem

    if paths.boltz_mols is None:
        raise MissingPaperData("PaperPaths.boltz_mols is not set; set TPS_PAPER_BOLTZ_MOLS to the ligand-template folder of Boltz")
    with (Path(paths.boltz_mols) / f"{code}.pkl").open("rb") as fh:
        return Chem.RemoveHs(pickle.load(fh))  # noqa: S301 - the folder is the user's own installation of the model


def aurodox(paths: PaperPaths, settings: HandednessSettings = HandednessSettings(), *, stride: int | None = None,
            write: bool = True, log: Callable[[str], None] = _log) -> dict[str, Any]:
    """The audit of the generated aurodox (see the module docstring)."""
    A = AURODOX
    stride = A["stride"] if stride is None else stride
    mol = template_molecule(paths, A["ligand"])
    names = [at.GetProp("name") for at in mol.GetAtoms()]
    centres, bonds = stereo_geometry(mol)

    ensemble = TerminalEnsemble(paths.tree_run("eftu_cells", A["target"], A["method"]))
    at, dumped_names, _x = ligand_of(ensemble.template, A["ligand"])
    lo, hi = at[0], at[-1] + 1
    if hi - lo != len(names):
        raise ValueError(f"{hi - lo} ligand atoms in the dumped structure against {len(names)} in the chemical component")
    order = [dumped_names.index(n) for n in names]

    with np.load(paths.xtal_ref(*A["reference"]), allow_pickle=False) as z:
        crystal = z[A["reference_array"]].astype(float)[order]
    reference = reference_handedness(crystal, centres, bonds, settings)
    template = reference_handedness(mol.GetConformer().GetPositions(), centres, bonds, settings)
    agree = sum(np.sign(reference[0][c.index]) == np.sign(template[0][c.index]) for c in centres)

    states = {}
    folders = [paths.eftu_plane_dir / "structures", paths.eftu_structure_dir] if paths.analysis is not None else []
    for folder in folders:
        for p in sorted(folder.glob(f"{A['plane']}_*.cif")):
            key = p.stem.split("_", 1)[1]
            if key in states:
                continue
            _at, names_p, x = ligand_of(p, A["ligand"])
            mirrored, flipped = audit(x[[names_p.index(n) for n in names]], centres, bonds, reference, settings)
            states[key] = {"centres": mirrored, "bonds": flipped}

    coords = ensemble.all_coords()
    rows = np.arange(0, coords.shape[0], stride)
    draws = audit_draws((np.asarray(coords[k, lo:hi], dtype=float)[order] for k in rows), centres, bonds, reference, settings)
    res = {
        "reference": f"the ligand of the crystal copy ({'/'.join(A['reference'])})",
        "crystal_matches_ccd_centres": f"{agree}/{len(centres)}",
        "centres": [c.name for c in centres],
        "bonds": [b.name for b in bonds],
        "draws": {"frames": draws.pop("frames"), "stored": int(coords.shape[0]), "step": stride},
        **draws,
        "states": states,
    }
    log(f"{res['draws']['frames']} of {coords.shape[0]} draws; a median of {res['median_centres']:.0f} of {len(centres)} "
        f"centres mirrored; a mirrored centre or flipped bond in {100 * res['any_mirrored']:.1f}%")
    if write:
        paths.handedness_dir.mkdir(parents=True, exist_ok=True)
        (paths.handedness_dir / "aurodox.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def census_of(
    x1: np.ndarray,
    atoms: Sequence[tuple[int, str, str, str]],
    centre_name: str,
    coords: np.ndarray,
    weights: np.ndarray,
    value: np.ndarray,
    bands: Sequence[tuple[str, float, float]],
    rows: dict[str, int],
    labels: tuple[str, str],
    settings: HandednessSettings = HandednessSettings(),
) -> dict[str, Any]:
    """The census of one ligand.

    ``atoms`` and ``x1`` are the heavy atoms of the representative of state 1 (its ligand atoms are named
    ``"LIG"``), ``coords`` the coordinates of every sample in the same atom order, ``rows`` the row of the
    representative of each state, and ``labels`` the configuration of the state-1 representative and the other.
    """
    lig = [i for i, a in enumerate(atoms) if a[1] == "LIG"]
    c = next(i for i in lig if atoms[i][2] == centre_name)
    nb = bonded_neighbours(x1, c, lig, [a[2] for a in atoms], settings)
    off = np.abs(np.asarray(coords[rows["S1"]], dtype=float)[[c, *nb]] - x1[[c, *nb]]).max()
    if not off < 2e-2:
        raise ValueError(f"the atoms of the ensemble are not in the order of the state-1 representative ({off:.2e} angstrom)")
    sign = np.sign(signed_volumes(coords, c, nb))
    ref = {k: float(sign[r]) for k, r in rows.items()}
    out = sign_census(sign, weights, value, bands, ref["S1"])
    a, b = labels
    states = {name: {"chance_of_state": s["chance_of_state"], "n": s["n"], "ess": s["ess"], f"chance_{a}": s["chance_as_reference"],
                     f"chance_{b}": s["chance_other"], f"unweighted_{a}": s["unweighted_as_reference"]}
              for name, s in out["states"].items()}
    return {"centre": centre_name, "neighbours": [atoms[i][2] for i in nb], "sign_of_representative": ref,
            "samples": out["samples"], "states": states,
            f"chance_{a}": float(sum(s["chance_of_state"] * s[f"chance_{a}"] for s in states.values()))}


def census(paths: PaperPaths, settings: HandednessSettings = HandednessSettings(), *, targets: Sequence[str] | None = None,
           write: bool = True, log: Callable[[str], None] = _log) -> dict[str, Any]:
    """The census of the Runs N' Poses ligands (see the module docstring), by the name their products carry.

    Needs the representative structures of the complexes (:mod:`tps_cofolding_paper.structures`).
    """
    all_targets = paper_targets(paths.reproduce)
    out = {}
    for t in targets or list(CENSUS):
        case, target = CENSUS[t], all_targets[t]
        name, cell = target.stored_name, target.cells[0]
        atoms, x1 = read_heavy_atoms(paths.structure(name, "S1"))
        marks = {m["key"]: m for m in json.loads(paths.structures_document(name).read_text(encoding="utf-8"))["marks"]}
        ensemble = TerminalEnsemble(paths.run_dir(cell.archived_run))
        bands = [(r.name.split()[-1], r.low, r.high) for r in REGIONS if r.target == t and r.name.startswith("state ")]
        rows = {k: int(marks[k]["ident"]["row"]) for k in ("S1", "S2", "S3") if k in marks and "ident" in marks[k]}
        other = next(x for x in "RS" if x != case["state_1"])
        out[name] = census_of(x1, atoms, case["centre"], ensemble.all_coords(),
                              np.asarray(npz_member(ensemble.path, "weights.npy"), dtype=float),
                              ensemble.column(bands_cv(t)), bands, rows, (case["state_1"], other), settings)
        for state, s in out[name]["states"].items():
            log(f"{name} state {state}: chance of state {100 * s['chance_of_state']:.1f}%, n {s['n']}, "
                f"{case['state_1']} {100 * s['chance_' + case['state_1']]:.1f}%")
    if write:
        paths.handedness_dir.mkdir(parents=True, exist_ok=True)
        (paths.handedness_dir / "census.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def bands_cv(target: str) -> str:
    """The stored collective variable that tells the states of a complex apart."""
    return next(r.cv for r in REGIONS if r.target == target and r.name.startswith("state "))


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stages", nargs="+", choices=["aurodox", "census"])
    add_root_options(ap)
    ap.add_argument("--stride", type=int, help=f"aurodox: every n-th stored draw (default {AURODOX['stride']})")
    a = ap.parse_args(argv)
    paths = PaperPaths.from_options(a)
    for stage in a.stages:
        if stage == "aurodox":
            aurodox(paths, stride=a.stride)
        else:
            census(paths)


if __name__ == "__main__":
    main()

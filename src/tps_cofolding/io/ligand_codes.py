"""Ligand SMILES and CCD codes of a Boltz structure, for building its molecules."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any


logger = logging.getLogger(__name__)


def _normalized_molecule_search_dirs(
    mol_dirs: Path | str | Sequence[Path | str] | None,
) -> tuple[Path, ...]:
    """Deduplicated search order for `{CCD}.pkl` lookups (Boltz mols directories)."""
    if mol_dirs is None:
        return ()
    if isinstance(mol_dirs, (str, Path)):
        p = Path(mol_dirs).expanduser()
        return (p,)
    ordered: list[Path] = []
    seen: set[str] = set()
    for item in mol_dirs:
        p = Path(item).expanduser()
        try:
            key = str(p.resolve(strict=False))
        except OSError:
            key = str(p)
        if key not in seen:
            seen.add(key)
            ordered.append(p)
    return tuple(ordered)


def ligand_smiles_dict_for_boltz_structure(
    structure: Any,
    mol_dirs: Path | str | Sequence[Path | str] | None,
) -> dict[str, str]:
    """Return PDB chain ID → SMILES for each NONPOLYMER chain (Boltz CCD pickles).

    For each CCD code, looks for ``<CCD>.pkl`` (RDKit mol) under ``mol_dirs``
    **in order** and uses the first match.  Pass a single ``Path``, a sequence of
    paths (typically ``processed/mols`` then the Boltz cache ``mols/`` folder),
    or ``None`` for protein-only scoring.
    """
    dirs_to_try = _normalized_molecule_search_dirs(mol_dirs)
    if not dirs_to_try:
        return {}

    import pickle  # noqa: PLC0415

    from boltz.data import const  # noqa: PLC0415
    from rdkit.Chem import MolToSmiles  # noqa: PLC0415

    nonpolymer_id = const.chain_type_ids["NONPOLYMER"]
    result: dict[str, str] = {}
    for chain in structure.chains:
        if int(chain["mol_type"]) != nonpolymer_id:
            continue
        chain_name = str(chain["name"]).strip()
        res_idx = int(chain["res_idx"])
        ccd_code = str(structure.residues[res_idx]["name"]).strip()
        pkl_path: Path | None = None
        for mdir in dirs_to_try:
            candidate = mdir / f"{ccd_code}.pkl"
            if candidate.is_file():
                pkl_path = candidate
                break
        if pkl_path is None:
            dirs_str = ", ".join(str(d) for d in dirs_to_try)
            raise FileNotFoundError(
                f"CCD '{ccd_code}' molecule pickle not found in any mol_dirs "
                f"({dirs_str}). "
                "Populate the Boltz mols cache (e.g. run Boltz preprocessing) or "
                "point mol_dirs at ``<cache>/mols`` (e.g. ``~/.boltz/mols``)."
            )
        with pkl_path.open("rb") as fh:
            mol = pickle.load(fh)  # noqa: S301 — trusted local Boltz cache file
        smiles = MolToSmiles(mol)
        result[chain_name] = smiles
        logger.info(
            "ligand_smiles_dict: chain '%s' CCD='%s' SMILES='%.40s' (from %s)",
            chain_name,
            ccd_code,
            smiles,
            pkl_path,
        )
    return result


def ligand_ccd_dict_for_boltz_structure(
    structure: Any,
    mol_dirs: Path | str | Sequence[Path | str] | None = None,
) -> dict[str, str]:
    """Return PDB chain ID → CCD code for each NONPOLYMER chain."""
    from boltz.data import const  # noqa: PLC0415

    nonpolymer_id = const.chain_type_ids["NONPOLYMER"]
    result: dict[str, str] = {}
    for chain in structure.chains:
        if int(chain["mol_type"]) != nonpolymer_id:
            continue
        chain_name = str(chain["name"]).strip()
        res_idx = int(chain["res_idx"])
        ccd_code = str(structure.residues[res_idx]["name"]).strip().upper()
        result[chain_name] = ccd_code
    return result



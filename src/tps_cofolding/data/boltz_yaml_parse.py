"""Parse Boltz YAML inputs into protein sequence + optional ligands."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

__all__ = [
    "BoltzLigand",
    "BoltzYamlContent",
    "parse_boltz_yaml",
    "protein_sequence_from_boltz_yaml",
]


@dataclass(frozen=True)
class BoltzLigand:
    """One ligand entry from a Boltz YAML."""

    chain_id: str
    ccd: str | None = None
    smiles: str | None = None


@dataclass(frozen=True)
class BoltzYamlContent:
    """Parsed Boltz YAML content used by OF3p / Protenix exporters."""

    sequence: str
    protein_chain_id: str
    ligands: tuple[BoltzLigand, ...]
    msa: str | None = None


def parse_boltz_yaml(path: Path | str) -> BoltzYamlContent:
    """Load a Boltz YAML and extract protein sequence + ligands."""
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"expected mapping in {path}")
    sequence: str | None = None
    protein_chain_id = "A"
    msa: str | None = None
    ligands: list[BoltzLigand] = []
    for entry in data.get("sequences") or []:
        if not isinstance(entry, dict):
            continue
        if "protein" in entry:
            prot = entry["protein"] or {}
            sequence = str(prot["sequence"])
            cid = prot.get("id", "A")
            protein_chain_id = str(cid[0] if isinstance(cid, list) else cid)
            msa_raw = prot.get("msa")
            msa = str(msa_raw) if msa_raw else None
        elif "ligand" in entry:
            lig = entry["ligand"] or {}
            cid = lig.get("id", "B")
            chain_id = str(cid[0] if isinstance(cid, list) else cid)
            ccd = lig.get("ccd")
            smiles = lig.get("smiles")
            ligands.append(
                BoltzLigand(
                    chain_id=chain_id,
                    ccd=str(ccd) if ccd else None,
                    smiles=str(smiles) if smiles else None,
                )
            )
    if not sequence:
        raise ValueError(f"no protein sequence in {path}")
    return BoltzYamlContent(
        sequence=sequence,
        protein_chain_id=protein_chain_id,
        ligands=tuple(ligands),
        msa=msa,
    )


def protein_sequence_from_boltz_yaml(path: Path | str) -> str:
    """Convenience wrapper returning only the protein sequence."""
    return parse_boltz_yaml(path).sequence


def ligand_as_dict(lig: BoltzLigand) -> dict[str, Any]:
    """Serialize a ligand for ligand-map style dicts."""
    out: dict[str, Any] = {}
    if lig.ccd:
        out["ccd"] = lig.ccd
    if lig.smiles:
        out["smiles"] = lig.smiles
    return out

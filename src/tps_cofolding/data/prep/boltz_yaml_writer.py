"""Shared Boltz-2 prediction YAML writer."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

EntityType = Literal["protein", "dna", "rna", "ligand"]


@dataclass
class BoltzChainSpec:
    """One chain/entity in a Boltz predict YAML."""

    entity_type: EntityType
    chain_id: str
    sequence: str = ""
    ccd: str = ""
    smiles: str = ""
    msa: str = "empty"


@dataclass
class BoltzYamlSpec:
    """Full Boltz predict input."""

    pdb_id: str = ""
    comment: str = ""
    chains: list[BoltzChainSpec] = field(default_factory=list)


_CHAIN_IDS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def write_boltz_yaml(spec: BoltzYamlSpec, out_path: Path) -> Path:
    """Write a Boltz-2 prediction YAML and return *out_path*."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(format_boltz_yaml(spec), encoding="utf-8")
    return out_path


def format_boltz_yaml(spec: BoltzYamlSpec) -> str:
    """Render a Boltz-2 prediction YAML string from *spec*."""
    lines: list[str] = []
    if spec.comment:
        lines.append(f"# {spec.comment}")
    elif spec.pdb_id:
        lines.append(f"# Boltz-2 prediction input: PDB {spec.pdb_id.upper()}")
    lines.extend(["version: 1", "sequences:"])

    for chain in spec.chains:
        if chain.entity_type == "protein":
            if not chain.sequence:
                continue
            lines.extend(
                [
                    "  - protein:",
                    f"      id: {chain.chain_id}",
                    f"      sequence: {chain.sequence}",
                    f"      msa: {chain.msa}",
                ]
            )
        elif chain.entity_type == "dna":
            if not chain.sequence:
                continue
            lines.extend(
                [
                    "  - dna:",
                    f"      id: {chain.chain_id}",
                    f"      sequence: {chain.sequence}",
                ]
            )
        elif chain.entity_type == "rna":
            if not chain.sequence:
                continue
            lines.extend(
                [
                    "  - rna:",
                    f"      id: {chain.chain_id}",
                    f"      sequence: {chain.sequence}",
                ]
            )
        elif chain.entity_type == "ligand":
            if chain.ccd:
                lines.extend(
                    [
                        "  - ligand:",
                        f"      id: {chain.chain_id}",
                        f"      ccd: {chain.ccd}",
                    ]
                )
            elif chain.smiles:
                lines.extend(
                    [
                        "  - ligand:",
                        f"      id: {chain.chain_id}",
                        f"      smiles: {chain.smiles}",
                    ]
                )

    return "\n".join(lines) + "\n"


def next_chain_ids(n: int, *, start: int = 0) -> list[str]:
    """Return *n* chain IDs cycling through A-Z."""
    return [_CHAIN_IDS[(start + i) % len(_CHAIN_IDS)] for i in range(n)]


__all__ = ["BoltzChainSpec", "BoltzYamlSpec", "format_boltz_yaml", "next_chain_ids", "write_boltz_yaml"]

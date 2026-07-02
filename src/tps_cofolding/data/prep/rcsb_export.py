"""RCSB REST helpers for Boltz YAML export."""

from __future__ import annotations

import json
import logging
from typing import Any

from tps_cofolding.data.prep.boltz_yaml_writer import BoltzChainSpec, BoltzYamlSpec, next_chain_ids
from tps_cofolding.data.prep.prep_common import (
    EXCLUDE_CCD,
    RCSB_FASTA_URL,
    RCSB_NONPOLY_URL,
    fetch_url,
    parse_fasta,
)

logger = logging.getLogger(__name__)


def _iter_nonpolymer_entries(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [entry for entry in payload if isinstance(entry, dict)]
    if isinstance(payload, dict):
        for key in ("data", "nonpolymer_entities", "entities"):
            value = payload.get(key)
            if isinstance(value, list):
                return [entry for entry in value if isinstance(entry, dict)]
    return []


def fetch_nonpolymer_ccds(pdb_id: str) -> list[str]:
    """Return ligand CCD codes for nonpolymer entities, excluding crystallographic ions/water."""
    url = RCSB_NONPOLY_URL.format(pdb_id=pdb_id.strip().upper())
    text = fetch_url(url)
    if not text:
        return []
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        logger.debug("Nonpolymer JSON decode failed for %s", pdb_id)
        return []

    ccds: list[str] = []
    for entry in _iter_nonpolymer_entries(payload):
        chem = entry.get("rcsb_nonpolymer_entity_container_identifiers", {})
        ccd = chem.get("comp_id") or entry.get("chem_comp", {}).get("id")
        if not ccd:
            continue
        code = str(ccd).upper()
        if code not in EXCLUDE_CCD:
            ccds.append(code)
    return sorted(set(ccds))


def build_boltz_yaml_spec_from_rcsb(pdb_id: str) -> BoltzYamlSpec | None:
    """Build a Boltz YAML spec from RCSB FASTA sequences and nonpolymer CCDs."""
    pdb_id_norm = pdb_id.strip().upper()
    fasta = fetch_url(RCSB_FASTA_URL.format(pdb_id=pdb_id_norm))
    if not fasta:
        logger.warning("No FASTA available for %s", pdb_id_norm)
        return None

    chains: list[BoltzChainSpec] = []
    for rec in parse_fasta(fasta):
        sequence = rec["sequence"]
        if not sequence:
            continue
        chain_id = next_chain_ids(1, start=len(chains))[0]
        entity_type = rec["entity_type"]
        if entity_type == "protein":
            chains.append(
                BoltzChainSpec(entity_type="protein", chain_id=chain_id, sequence=sequence)
            )
        elif entity_type == "dna":
            chains.append(BoltzChainSpec(entity_type="dna", chain_id=chain_id, sequence=sequence))
        elif entity_type == "rna":
            chains.append(BoltzChainSpec(entity_type="rna", chain_id=chain_id, sequence=sequence))

    for ccd in fetch_nonpolymer_ccds(pdb_id_norm):
        chain_id = next_chain_ids(1, start=len(chains))[0]
        chains.append(BoltzChainSpec(entity_type="ligand", chain_id=chain_id, ccd=ccd))

    if not chains:
        return None
    return BoltzYamlSpec(pdb_id=pdb_id_norm, chains=chains)


__all__ = ["build_boltz_yaml_spec_from_rcsb", "fetch_nonpolymer_ccds"]

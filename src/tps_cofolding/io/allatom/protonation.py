"""Deterministic protonation-state selection for CCD-template all-atom builds.

Selects which CCD component code to use per residue (e.g. HIE vs HID for histidine)
once at inventory build time.  Coordinates are placed separately via template
superposition in :mod:`placement`.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Literal

PROTONATION_POLICY_ID = "amber_std_ph7_v2"

# CCD components may list hydrogens that AMBER cap templates omit.  These slots
# are excluded from the Boltz all-atom inventory so OpenMM bake and holo mapping
# stay aligned (e.g. ACE carbonyl C–H is in CCD but not in ff96 ACE).
_AMBER_EXCLUDED_CCD_H_SLOTS: dict[str, dict[str, frozenset[str]]] = {
    "ACE": {"H": frozenset({"C"})},
}


def is_amber_excluded_ccd_h_slot(
    res_name: str,
    atom_name: str,
    parent_atom_name: str,
) -> bool:
    """Return True when a CCD H slot has no AMBER/OpenMM counterpart."""
    rn = str(res_name).strip().upper()
    an = str(atom_name).strip().upper()
    pn = str(parent_atom_name).strip().upper()
    rules = _AMBER_EXCLUDED_CCD_H_SLOTS.get(rn, {})
    allowed_parents = rules.get(an)
    if allowed_parents is None:
        return False
    return pn in allowed_parents

_STANDARD_PROTEIN_RESIDUES = frozenset({
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
})

# Amber/OpenMM-compatible protonation variants already in CCD.
_PROTONATION_VARIANTS: dict[str, str] = {
    "HID": "HID",
    "HIE": "HIE",
    "HIP": "HIP",
    "HIS": "HIE",
    "CYX": "CYX",
    "CYS": "CYS",
    "ASH": "ASH",
    "ASP": "ASP",
    "GLH": "GLH",
    "GLU": "GLU",
    "LYN": "LYN",
    "LYS": "LYS",
}

# pH 7.0 standard Amber titration: deprotonated ASP/GLU, protonated LYS/ARG,
# neutral CYS, His epsilon-protonated (HIE) as deterministic default.
_PH7_RESIDUE_TO_CCD: dict[str, str] = {
    "ALA": "ALA",
    "ARG": "ARG",
    "ASN": "ASN",
    "ASP": "ASP",
    "CYS": "CYS",
    "GLN": "GLN",
    "GLU": "GLU",
    "GLY": "GLY",
    "HIS": "HIE",
    "ILE": "ILE",
    "LEU": "LEU",
    "LYS": "LYS",
    "MET": "MET",
    "PHE": "PHE",
    "PRO": "PRO",
    "SER": "SER",
    "THR": "THR",
    "TRP": "TRP",
    "TYR": "TYR",
    "VAL": "VAL",
}


@dataclass(frozen=True)
class ProtonationContext:
    """Per-residue context for protonation-state resolution."""

    res_name: str
    chain_id: str
    resseq: int
    is_n_terminal: bool = False
    is_c_terminal: bool = False
    is_disulfide_cys: bool = False
    his_tautomer: Literal["HIE", "HID", "HIP"] | None = None
    pH: float = 7.0


def resolve_protein_ccd_code(ctx: ProtonationContext) -> str:
    """Return the CCD component code for one protein residue.

    Parameters
    ----------
    ctx:
        Residue identity and environment (termini, disulfide, optional His rule).

    Returns
    -------
    str
        CCD code (e.g. ``ALA``, ``HIE``, ``CYX``).
    """
    name = str(ctx.res_name).strip().upper()
    if name in _PROTONATION_VARIANTS:
        return _PROTONATION_VARIANTS[name]

    if name not in _STANDARD_PROTEIN_RESIDUES:
        return name

    if name == "CYS" and ctx.is_disulfide_cys:
        return "CYX"
    if name == "HIS":
        if ctx.his_tautomer is not None:
            return ctx.his_tautomer
        return _PH7_RESIDUE_TO_CCD["HIS"]

    if abs(ctx.pH - 7.0) < 0.25:
        return _PH7_RESIDUE_TO_CCD.get(name, name)

    # Generic pH rule: same as pH 7 defaults unless explicit variant requested.
    return _PH7_RESIDUE_TO_CCD.get(name, name)


def resolve_ligand_ccd_code(res_name: str) -> str:
    """Return CCD code for a ligand residue name (passthrough upper-case)."""
    return str(res_name).strip().upper()


def protonation_policy_fingerprint(*, pH: float = 7.0) -> str:
    """Short hash of the active protonation policy for cache stamps."""
    payload = (
        f"{PROTONATION_POLICY_ID}|pH={pH:.2f}|{_PH7_RESIDUE_TO_CCD}|"
        f"{_AMBER_EXCLUDED_CCD_H_SLOTS}"
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


__all__ = [
    "PROTONATION_POLICY_ID",
    "ProtonationContext",
    "is_amber_excluded_ccd_h_slot",
    "protonation_policy_fingerprint",
    "resolve_ligand_ccd_code",
    "resolve_protein_ccd_code",
]

"""Hydrogen placement provenance strings for native X_1* caches."""

from __future__ import annotations

from dataclasses import dataclass

# Documented per-pool H placement backends (see docs/all_atom_audit.md).
STRUCTURE_BACKEND_H_PLACEMENT: dict[str, str] = {
    "rcsb_pdb": "openmm_addHydrogens+ccd_gap+optional_lbfgs",
    "local_pdb": "openmm_addHydrogens+ccd_gap+optional_lbfgs",
    "plinder_cif": "ccd_kabsch_only",
    "protenix_bioassembly": "deposited_h_or_ccd_gap",
    "mdd_holo": "holo_pdb_deposited+ccd_gap",
    "boltz_predict": "predict_heavy+openmm_h+ccd_gap",
}


@dataclass(frozen=True)
class HPlacementProvenance:
    """Record how protein/ligand H coordinates were assigned in a native cache."""

    protein_h: str
    ligand_h: str
    polish: str = "none"
    geometric_repair: bool = False
    openmm_success: bool = False

    def as_string(self) -> str:
        parts = [
            f"protein={self.protein_h}",
            f"ligand={self.ligand_h}",
            f"polish={self.polish}",
        ]
        if self.geometric_repair:
            parts.append("geometric_repair=1")
        if self.openmm_success:
            parts.append("openmm_ok=1")
        return ";".join(parts)


def provenance_for_structure_backend(backend: str) -> str:
    """Return the canonical H placement policy label for a pool structure backend."""
    key = str(backend or "").strip().lower()
    return STRUCTURE_BACKEND_H_PLACEMENT.get(key, f"unknown_backend:{key}")


__all__ = [
    "HPlacementProvenance",
    "STRUCTURE_BACKEND_H_PLACEMENT",
    "provenance_for_structure_backend",
]

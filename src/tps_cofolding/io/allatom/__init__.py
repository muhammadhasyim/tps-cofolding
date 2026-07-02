"""CCD-template-driven all-atom (heavy + H) preprocessing for bridge matching."""

from tps_cofolding.io.allatom.builder import build_all_atom_topology_ccd
from tps_cofolding.io.allatom.ccd_templates import (
    CCDTemplate,
    CCDTemplateCache,
    build_template_cache,
    default_ccd_cif_path,
    load_template_cache,
    parse_component_template,
)
from tps_cofolding.io.allatom.placement import (
    PlacementError,
    place_hydrogens_kabsch,
    place_residue_hydrogens,
)
from tps_cofolding.io.allatom.protonation import (
    PROTONATION_POLICY_ID,
    resolve_protein_ccd_code,
)
from tps_cofolding.io.allatom.holo_coords import fill_hydrogen_coords_from_templates
from tps_cofolding.io.allatom.validate import (
    AllAtomValidationError,
    ValidationDiagnostics,
    validate_all_atom_build,
)

__all__ = [
    "AllAtomValidationError",
    "CCDTemplate",
    "CCDTemplateCache",
    "PROTONATION_POLICY_ID",
    "PlacementError",
    "ValidationDiagnostics",
    "build_all_atom_topology_ccd",
    "build_template_cache",
    "default_ccd_cif_path",
    "fill_hydrogen_coords_from_templates",
    "load_template_cache",
    "parse_component_template",
    "place_hydrogens_kabsch",
    "place_residue_hydrogens",
    "resolve_protein_ccd_code",
    "validate_all_atom_build",
]

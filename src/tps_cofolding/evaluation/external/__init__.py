"""Adapters that map external sampler outputs into suite-scorable ensembles."""

from tps_cofolding.evaluation.external.ensemble_adapter import (
    ComputeCost,
    StructureRecord,
    cif_dir_to_terminal_ensemble,
    map_structure_coords_to_boltz_layout,
    write_external_terminal_ensemble,
)

__all__ = [
    "ComputeCost",
    "StructureRecord",
    "cif_dir_to_terminal_ensemble",
    "map_structure_coords_to_boltz_layout",
    "write_external_terminal_ensemble",
]

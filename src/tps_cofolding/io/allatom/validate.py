"""Strict validation gates for CCD-template all-atom preprocessing.

Fails loudly with structured per-residue diagnostics instead of silent fallbacks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from tps_cofolding.io.all_atom_topology import AllAtomTopology
from tps_cofolding.io.allatom.ccd_templates import CCDTemplate, CCDTemplateCache
from tps_cofolding.io.allatom.placement import validate_bond_lengths


class AllAtomValidationError(RuntimeError):
    """Raised when all-atom preprocessing fails validation gates."""


@dataclass
class ValidationDiagnostics:
    """Structured diagnostics from an all-atom build validation pass."""

    target_name: str = ""
    missing_templates: list[str] = field(default_factory=list)
    low_coverage_residues: list[str] = field(default_factory=list)
    h_count_mismatches: list[str] = field(default_factory=list)
    clash_pairs: list[str] = field(default_factory=list)
    bond_warnings: list[str] = field(default_factory=list)
    orphan_hydrogens: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not any(
            [
                self.missing_templates,
                self.low_coverage_residues,
                self.h_count_mismatches,
                self.clash_pairs,
                self.orphan_hydrogens,
            ]
        )

    def summary(self) -> str:
        parts: list[str] = []
        if self.target_name:
            parts.append(f"target={self.target_name}")
        if self.missing_templates:
            parts.append(f"missing_templates={self.missing_templates[:5]}")
        if self.low_coverage_residues:
            parts.append(f"low_coverage={self.low_coverage_residues[:5]}")
        if self.h_count_mismatches:
            parts.append(f"h_mismatch={self.h_count_mismatches[:5]}")
        if self.clash_pairs:
            parts.append(f"clashes={len(self.clash_pairs)}")
        if self.orphan_hydrogens:
            parts.append(f"orphan_h={self.orphan_hydrogens[:5]}")
        return "; ".join(parts) or "ok"


def _is_hydrogen_z(z: int) -> bool:
    return z <= 1


def count_clashes(
    coords: np.ndarray,
    atomic_numbers: np.ndarray,
    *,
    heavy_h_cutoff: float = 1.6,
    h_h_cutoff: float = 1.2,
) -> list[str]:
    """Detect steric clashes between placed hydrogens and other atoms."""
    n = coords.shape[0]
    clashes: list[str] = []
    for i in range(n):
        if not _is_hydrogen_z(int(atomic_numbers[i])):
            continue
        for j in range(n):
            if i == j:
                continue
            dist = float(np.linalg.norm(coords[i] - coords[j]))
            jj_heavy = not _is_hydrogen_z(int(atomic_numbers[j]))
            cutoff = heavy_h_cutoff if jj_heavy else h_h_cutoff
            if dist < cutoff:
                clashes.append(f"H[{i}]-{'heavy' if jj_heavy else 'H'}[{j}]={dist:.2f}A")
    return clashes


def validate_topology_h_slots(
    topo: AllAtomTopology,
    *,
    residue_templates: dict[tuple[str, int], CCDTemplate],
    strict_h_count: bool = True,
) -> ValidationDiagnostics:
    """Validate H slot counts against CCD templates per residue."""
    diag = ValidationDiagnostics()
    res_to_h_count: dict[tuple[str, int], int] = {}
    res_to_expected: dict[tuple[str, int], int] = {}

    for i, key in enumerate(topo.atom_keys):
        res_key = (key[0], key[1])
        if not bool(topo.heavy_atom_mask[i]):
            res_to_h_count[res_key] = res_to_h_count.get(res_key, 0) + 1
            parent = int(topo.parent_heavy_index[i])
            if parent < 0:
                diag.orphan_hydrogens.append(f"{key[0]}:{key[1]}:{key[2]}")

    for res_key, tmpl in residue_templates.items():
        expected = tmpl.n_hydrogens
        res_to_expected[res_key] = expected
        actual = res_to_h_count.get(res_key, 0)
        if strict_h_count and actual != expected:
            diag.h_count_mismatches.append(
                f"{res_key[0]}:{res_key[1]}:{tmpl.ccd_code} "
                f"expected_h={expected} actual_h={actual}"
            )

    return diag


def validate_all_atom_build(
    topo: AllAtomTopology,
    coords: np.ndarray | None,
    *,
    cache: CCDTemplateCache | None = None,
    residue_templates: dict[tuple[str, int], CCDTemplate] | None = None,
    target_name: str = "",
    strict: bool = True,
    check_clashes: bool = True,
) -> ValidationDiagnostics:
    """Run all validation gates; raise :class:`AllAtomValidationError` when ``strict``."""
    diag = ValidationDiagnostics(target_name=target_name)
    residue_templates = residue_templates or {}

    if coords is not None:
        coords_arr = np.asarray(coords, dtype=np.float64)
        if check_clashes and coords_arr.ndim == 2:
            diag.clash_pairs = count_clashes(coords_arr, topo.atomic_numbers)

    slot_diag = validate_topology_h_slots(topo, residue_templates=residue_templates)
    diag.missing_templates.extend(slot_diag.missing_templates)
    diag.low_coverage_residues.extend(slot_diag.low_coverage_residues)
    diag.h_count_mismatches.extend(slot_diag.h_count_mismatches)
    diag.orphan_hydrogens.extend(slot_diag.orphan_hydrogens)

    if cache is not None:
        for res_key, res_name in topo.residue_names.items():
            if res_name in {"HOH", "WAT", "DOD"}:
                continue
            if res_key not in residue_templates:
                tmpl = cache.get(res_name)
                if tmpl is None:
                    diag.missing_templates.append(
                        f"{res_key[0]}:{res_key[1]}:{res_name}"
                    )

    if coords is not None and residue_templates:
        coords_by_res: dict[tuple[str, int], dict[str, np.ndarray]] = {}
        for i, key in enumerate(topo.atom_keys):
            res_key = (key[0], key[1])
            coords_by_res.setdefault(res_key, {})[key[2]] = np.asarray(
                coords[i], dtype=np.float64
            )
        for res_key, tmpl in residue_templates.items():
            diag.bond_warnings.extend(
                validate_bond_lengths(tmpl, coords_by_res.get(res_key, {}))
            )

    if strict and not diag.ok:
        raise AllAtomValidationError(
            f"All-atom validation failed: {diag.summary()}"
        )
    return diag


__all__ = [
    "AllAtomValidationError",
    "ValidationDiagnostics",
    "count_clashes",
    "validate_all_atom_build",
    "validate_topology_h_slots",
]

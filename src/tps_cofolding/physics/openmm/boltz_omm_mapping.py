"""Validation helpers for Boltz all-atom slot → OpenMM index maps."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Boltz slots with no diffused counterpart (OpenMM-only); excluded from coverage floor.
_KNOWN_OMM_ONLY_ATOM_NAMES = frozenset({"OXT"})


def validate_boltz_to_omm_mapping(
    *,
    teacher_label: str,
    atom_keys: tuple[tuple[str, int, str], ...] | list[tuple[str, int, str]],
    boltz_to_omm: np.ndarray,
    min_coverage: float = 0.98,
    max_unmapped_listed: int = 10,
) -> None:
    """Warn or raise when too many Boltz slots lack an OpenMM counterpart.

    Parameters
    ----------
    teacher_label
        Logger prefix (e.g. ``AmberGBCudaTeacher``).
    atom_keys
        Boltz all-atom inventory keys aligned with ``boltz_to_omm``.
    boltz_to_omm
        Per-Boltz-slot OpenMM index (-1 = unmapped).
    min_coverage
        Fraction of mappable heavy+protein-H slots that must map (default 0.98).
    max_unmapped_listed
        How many unmapped keys to print in warnings/errors.
    """
    n = min(len(atom_keys), int(boltz_to_omm.shape[0]))
    if n == 0:
        return

    mappable = 0
    mapped = 0
    unmapped_keys: list[tuple[str, int, str]] = []

    for i in range(n):
        key = atom_keys[i]
        omm_i = int(boltz_to_omm[i])
        atom_name = key[2].strip().upper()
        if atom_name in _KNOWN_OMM_ONLY_ATOM_NAMES:
            continue
        mappable += 1
        if omm_i >= 0:
            mapped += 1
        else:
            unmapped_keys.append(key)

    if mappable == 0:
        return

    coverage = mapped / mappable
    if coverage >= min_coverage:
        if unmapped_keys:
            logger.debug(
                "%s Boltz→OMM map: %d/%d mappable slots mapped (%.1f%%); "
                "%d unmapped (within tolerance).",
                teacher_label,
                mapped,
                mappable,
                100.0 * coverage,
                len(unmapped_keys),
            )
        return

    preview = "; ".join(
        f"chain={k[0]} res={k[1]} atom={k[2]}" for k in unmapped_keys[:max_unmapped_listed]
    )
    msg = (
        f"{teacher_label} Boltz→OMM map coverage {mapped}/{mappable} "
        f"({100.0 * coverage:.1f}%) below minimum {100.0 * min_coverage:.1f}%. "
        f"Unmapped examples: {preview}"
    )
    logger.warning(msg)
    raise ValueError(msg)


def log_all_atom_topology_counts(
    *,
    target_label: str,
    aa_topo: Any,
) -> None:
    """Log fixed all-atom inventory sizes after a target swap or teacher setup."""
    logger.info(
        "All-atom inventory [%s]: n_heavy=%d n_h=%d n_all=%d",
        target_label,
        int(aa_topo.n_heavy),
        int(aa_topo.n_h),
        int(aa_topo.n_all),
    )


__all__ = [
    "log_all_atom_topology_counts",
    "validate_boltz_to_omm_mapping",
]

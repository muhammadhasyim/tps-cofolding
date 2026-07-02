"""Configuration helpers for Boltz all-atom (joint H + heavy) mode."""

from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)


def boltz_all_atom_enabled(cfg: dict[str, Any] | None = None) -> bool:
    """Joint all-atom (H + heavy) diffusion is always enabled."""
    if cfg is not None:
        explicit = cfg.get("boltz_all_atom")
        if explicit is None:
            system = cfg.get("system")
            if isinstance(system, dict):
                explicit = system.get("boltz_all_atom")
        if explicit is not None and not bool(explicit):
            logger.warning(
                "boltz_all_atom: false is ignored; all-atom mode is always enabled."
            )
    return True


def configure_boltz_all_atom_env(cfg: dict[str, Any] | None = None) -> bool:
    """Set ``BOLTZ_ALL_ATOM=1`` for Boltz preprocessing (always all-atom)."""
    _ = cfg
    os.environ["BOLTZ_ALL_ATOM"] = "1"
    return True


def configure_amoeba_yaml_for_all_atom(
    amoeba_yaml: dict[str, Any],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Configure AMOEBA teacher for all-atom (joint H+heavy) diffusion mode.

    When BOLTZ_ALL_ATOM is enabled the diffusion model operates on all-atom
    coordinates indexed by ``AllAtomTopology.atom_keys``.  The default CCD
    builder uses a **block layout**: all heavy atoms first, then hydrogens
    grouped by residue (not parent-interleaved).  Use ``parent_heavy_index``
    for parent lookups — do not assume ``parent_index + 1`` is an H child.

    The AMOEBA teacher is set to ``all_atom_mode=True`` so it accepts those
    coordinates directly, maps them to OpenMM atom ordering via the pre-injected
    ``AllAtomTopology``, evaluates the AMOEBA force field on all atoms
    (including H), and returns per-atom forces in Boltz all-atom ordering.

    The ``MlipTeacherPool`` must call ``teacher.set_all_atom_topology(bundle.all_atom_topology)``
    before the first scoring call to provide the Boltz→OpenMM atom map (built
    during bundle expansion) so that ``_ensure_all_atom_boltz_mapping`` does not
    attempt to rebuild it without reference coordinates.
    """
    out = dict(amoeba_yaml)
    out["all_atom_mode"] = True
    out.pop("h_placement_device", None)
    return out


def configure_mace_yaml_for_all_atom(
    mace_yaml: dict[str, Any],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Configure MACE-POLAR teacher kwargs for all-atom (joint H+heavy) diffusion mode.

    When ``boltz_all_atom`` is enabled the diffusion model supplies interleaved
    all-atom coordinates.  Runtime OpenMM H placement is disabled on the teacher;
    ``MACEPolarAllAtomTeacher.set_all_atom_topology`` provides the Boltz→OpenMM map.
    """
    _ = cfg
    out = dict(mace_yaml)
    out.setdefault("require_charges", True)
    return out


def configure_amber_yaml_for_all_atom(
    amber_yaml: dict[str, Any],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Configure AMBER+GB teacher for all-atom (joint H+heavy) diffusion mode.

    When ``boltz_all_atom`` is enabled the diffusion model operates on interleaved
    all-atom coordinates (heavy atoms followed by their H children).  The AMBER
    teacher is set to ``all_atom_mode=True`` so it accepts those coordinates
    directly, maps them to OpenMM atom ordering via the pre-injected
    ``AllAtomTopology``, evaluates the AMBER+GB force field on all atoms
    (including H), and returns per-atom forces in Boltz all-atom ordering.

    The CUDA bridge fast path is now supported in all-atom mode via the shared
    :class:`~tps_cofolding.physics.openmm.all_atom_bridge_remap.AllAtomBridgeRemap`
    module.  The teacher will use the GPU-resident remap when
    ``use_cuda_bridge=True`` (the default for ``amber_gb_cuda`` + ``platform=CUDA``).

    The runner must call ``teacher.set_all_atom_topology(bundle.all_atom_topology)``
    before the first scoring call to provide the Boltz→OpenMM atom map.
    """
    _ = cfg
    out = dict(amber_yaml)
    out["all_atom_mode"] = True
    return out


def validate_mace_polar_requires_all_atom(cfg: dict[str, Any]) -> None:
    """No-op: all-atom diffusion is always enabled."""
    _ = cfg


__all__ = [
    "boltz_all_atom_enabled",
    "configure_amber_yaml_for_all_atom",
    "configure_amoeba_yaml_for_all_atom",
    "configure_boltz_all_atom_env",
    "configure_mace_yaml_for_all_atom",
    "validate_mace_polar_requires_all_atom",
]

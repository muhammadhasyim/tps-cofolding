"""Configuration helpers for Boltz all-atom (joint H + heavy) mode.

Heavy-atom-only Boltz-2 is the default in this repo. Set ``boltz_all_atom: true``
in campaign YAML when joint H+heavy diffusion and OpenMM hydrogen inventory are
needed (deferred feature).
"""

from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)


def _explicit_boltz_all_atom(cfg: dict[str, Any] | None) -> bool | None:
    if cfg is None:
        return None
    explicit = cfg.get("boltz_all_atom")
    if explicit is None:
        system = cfg.get("system")
        if isinstance(system, dict):
            explicit = system.get("boltz_all_atom")
    if explicit is None:
        return None
    return bool(explicit)


def boltz_all_atom_enabled(cfg: dict[str, Any] | None = None) -> bool:
    """Return whether joint all-atom (H + heavy) Boltz-2 mode is enabled."""
    explicit = _explicit_boltz_all_atom(cfg)
    if explicit is not None:
        return explicit
    return False


def amber_all_atom_mode_enabled(cfg: dict[str, Any] | None = None) -> bool:
    """Return whether AMBER/GB runs with explicit hydrogens (``amber.all_atom_mode``)."""
    if cfg is None:
        return False
    amber = cfg.get("amber")
    if isinstance(amber, dict):
        return bool(amber.get("all_atom_mode", False))
    return False


def boltz_inference_needs_all_atom_extension(cfg: dict[str, Any] | None = None) -> bool:
    """True when Boltz inference must expand heavy-atom prep to explicit-H coordinates."""
    return boltz_all_atom_enabled(cfg) or amber_all_atom_mode_enabled(cfg)


def configure_boltz_all_atom_env(cfg: dict[str, Any] | None = None) -> bool:
    """Set or clear ``BOLTZ_ALL_ATOM`` for Boltz preprocessing."""
    enabled = boltz_all_atom_enabled(cfg)
    if enabled:
        os.environ["BOLTZ_ALL_ATOM"] = "1"
    else:
        os.environ.pop("BOLTZ_ALL_ATOM", None)
    return enabled


def configure_amoeba_yaml_for_all_atom(
    amoeba_yaml: dict[str, Any],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Configure AMOEBA teacher for all-atom mode when ``boltz_all_atom`` is enabled."""
    out = dict(amoeba_yaml)
    if boltz_all_atom_enabled(cfg):
        out["all_atom_mode"] = True
        out.pop("h_placement_device", None)
    return out


def configure_mace_yaml_for_all_atom(
    mace_yaml: dict[str, Any],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Configure MACE-POLAR teacher kwargs when ``boltz_all_atom`` is enabled."""
    out = dict(mace_yaml)
    if boltz_all_atom_enabled(cfg):
        out.setdefault("require_charges", True)
    return out


def configure_amber_yaml_for_all_atom(
    amber_yaml: dict[str, Any],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Configure AMBER+GB teacher for all-atom mode when ``boltz_all_atom`` is enabled."""
    out = dict(amber_yaml)
    if boltz_all_atom_enabled(cfg):
        out["all_atom_mode"] = True
    return out


def validate_mace_polar_requires_all_atom(cfg: dict[str, Any]) -> None:
    """Warn when MACE-POLAR is requested without all-atom Boltz mode."""
    if not boltz_all_atom_enabled(cfg):
        logger.debug(
            "MACE-POLAR typically requires boltz_all_atom: true; running heavy-atom-only."
        )


__all__ = [
    "amber_all_atom_mode_enabled",
    "boltz_all_atom_enabled",
    "boltz_inference_needs_all_atom_extension",
    "configure_amber_yaml_for_all_atom",
    "configure_amoeba_yaml_for_all_atom",
    "configure_boltz_all_atom_env",
    "configure_mace_yaml_for_all_atom",
    "validate_mace_polar_requires_all_atom",
]

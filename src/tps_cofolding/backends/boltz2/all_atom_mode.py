"""Whether a campaign runs Boltz-2 with hydrogens (all-atom mode), and its settings.

Heavy-atom-only Boltz-2 is the default in this repo. Set ``boltz_all_atom: true``
in campaign YAML when joint H+heavy diffusion and OpenMM hydrogen inventory are
needed (deferred feature).
"""

from __future__ import annotations

import logging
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


__all__ = [
    "amber_all_atom_mode_enabled",
    "boltz_all_atom_enabled",
    "boltz_inference_needs_all_atom_extension",
]

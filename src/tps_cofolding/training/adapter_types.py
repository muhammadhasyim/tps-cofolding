"""Canonical control-adapter type strings and deprecated YAML aliases."""

from __future__ import annotations

import logging
import warnings

from tps_cofolding.config.yaml_config import parse_yaml_bool

logger = logging.getLogger(__name__)

# Former physics types — hard-removed; kept only for error messages.
_REMOVED_PHYSICS_ADAPTER_TYPES = frozenset(
    {"physics", "physics_ctrl", "physics_moe", "physics_moe_v2"},
)
# Former control adapters — hard-removed; kept only for error messages.
_DEPRECATED_ADAPTER_TYPES = frozenset(
    {
        "latent",
        "latent_ctrl",
        "plain",
        "scalar",
        "physics_fusion",
    },
)

UNIFIED_TRUNK_DUAL_ADAPTER_TYPES = frozenset(
    {"base_trunk_dual", "shared_trunk_dual", "dual_head"},
)
PHYS_TRUNK_DUAL_ADAPTER_TYPES = frozenset(
    {"phys_trunk_dual", "physics_repr_dual"},
)

# Backward-compatible aliases for imports.
BASE_TRUNK_DUAL_ADAPTER_TYPES = UNIFIED_TRUNK_DUAL_ADAPTER_TYPES
SHARED_TRUNK_DUAL_ADAPTER_TYPES = UNIFIED_TRUNK_DUAL_ADAPTER_TYPES
PHYSICS_REPR_DUAL_ADAPTER_TYPES = PHYS_TRUNK_DUAL_ADAPTER_TYPES


def normalize_control_adapter_type(
    raw: str | None,
    *,
    default: str = "base_trunk_dual",
) -> str:
    """Return canonical adapter type (always ``base_trunk_dual``)."""
    if raw is None or str(raw).strip() == "":
        return default
    key = str(raw).strip().lower()
    if key in _REMOVED_PHYSICS_ADAPTER_TYPES:
        raise ValueError(
            f"control_adapter.type {raw!r} is removed; use 'base_trunk_dual'."
        )
    if key in _DEPRECATED_ADAPTER_TYPES:
        raise ValueError(
            f"control_adapter.type {raw!r} is removed; use 'base_trunk_dual'."
        )
    if key in UNIFIED_TRUNK_DUAL_ADAPTER_TYPES:
        if key != "base_trunk_dual":
            warnings.warn(
                f"control_adapter.type={raw!r} is deprecated; use 'base_trunk_dual'.",
                DeprecationWarning,
                stacklevel=2,
            )
        return "base_trunk_dual"
    if key in PHYS_TRUNK_DUAL_ADAPTER_TYPES:
        warnings.warn(
            f"control_adapter.type={raw!r} is deprecated; use "
            "base_trunk_dual with trunk_amber_mode: per_term.",
            DeprecationWarning,
            stacklevel=2,
        )
        return "base_trunk_dual"
    raise ValueError(
        f"control_adapter.type must be one of "
        f"{sorted(UNIFIED_TRUNK_DUAL_ADAPTER_TYPES | PHYS_TRUNK_DUAL_ADAPTER_TYPES)}, "
        f"got {raw!r}"
    )


def resolve_trunk_amber_mode(
    adapter_cfg: dict[str, object],
    *,
    raw_type: str | None = None,
) -> str:
    """Map YAML ``trunk_amber_mode`` / legacy type / ``trunk_use_amber``."""
    if "trunk_amber_mode" in adapter_cfg:
        mode = str(adapter_cfg["trunk_amber_mode"]).lower()
        if mode not in ("none", "total", "per_term"):
            raise ValueError(
                "trunk_amber_mode must be 'none', 'total', or 'per_term', "
                f"got {adapter_cfg['trunk_amber_mode']!r}",
            )
        return mode
    key = str(raw_type or adapter_cfg.get("type", "")).strip().lower()
    if key in PHYS_TRUNK_DUAL_ADAPTER_TYPES:
        return "per_term"
    if not parse_yaml_bool(adapter_cfg.get("trunk_use_amber"), default=True):
        return "none"
    return "total"


def is_base_trunk_dual_adapter_type(raw: str | None) -> bool:
    """True when *raw* resolves to the unified dual-head adapter."""
    if raw is None:
        return False
    key = str(raw).strip().lower()
    return key in UNIFIED_TRUNK_DUAL_ADAPTER_TYPES | PHYS_TRUNK_DUAL_ADAPTER_TYPES


def is_phys_trunk_dual_adapter_type(raw: str | None) -> bool:
    """True when legacy YAML used the phys-repr adapter type."""
    if raw is None:
        return False
    key = str(raw).strip().lower()
    return key in PHYS_TRUNK_DUAL_ADAPTER_TYPES


# Backward-compatible aliases.
is_shared_trunk_dual_adapter_type = is_base_trunk_dual_adapter_type
is_physics_repr_dual_adapter_type = is_phys_trunk_dual_adapter_type


__all__ = [
    "BASE_TRUNK_DUAL_ADAPTER_TYPES",
    "PHYSICS_REPR_DUAL_ADAPTER_TYPES",
    "PHYS_TRUNK_DUAL_ADAPTER_TYPES",
    "SHARED_TRUNK_DUAL_ADAPTER_TYPES",
    "UNIFIED_TRUNK_DUAL_ADAPTER_TYPES",
    "is_base_trunk_dual_adapter_type",
    "is_phys_trunk_dual_adapter_type",
    "is_physics_repr_dual_adapter_type",
    "is_shared_trunk_dual_adapter_type",
    "normalize_control_adapter_type",
    "resolve_trunk_amber_mode",
]

"""Boltz-2 EDM sigma bound helpers for rollout ladders."""

from __future__ import annotations

from typing import Any


def boltz_edm_sigma_limits(sigma_data: float) -> tuple[float, float]:
    """Canonical EDM σ range for Boltz structure models."""
    sd = float(sigma_data)
    if sd <= 0:
        raise ValueError(f"sigma_data must be positive, got {sigma_data}")
    return sd * 0.002, sd * 160.0


def uses_boltz_default_sigma_max(source_cfg: Any) -> bool:
    """True when the source config requests Boltz canonical σ_max capping."""
    if source_cfg is None:
        return False
    if isinstance(source_cfg, dict):
        policy = str(source_cfg.get("sigma_max_policy", "")).strip().lower()
        return policy in {"boltz_default", "default", "boltz"}
    return False


def resolve_edm_sigma_bounds(
    *,
    sigma_data: float,
    curriculum_lo: float,
    curriculum_hi: float,
    edm_sigma_min: float | None = None,
    edm_sigma_max: float | None = None,
    source_cfg: Any = None,
    apply_source_max_cap: bool = True,
) -> tuple[float, float]:
    """Merge curriculum and explicit EDM bounds into a final (σ_min, σ_max) pair."""
    lo = float(edm_sigma_min if edm_sigma_min is not None else curriculum_lo)
    hi = float(edm_sigma_max if edm_sigma_max is not None else curriculum_hi)
    if apply_source_max_cap and uses_boltz_default_sigma_max(source_cfg):
        _, canon_hi = boltz_edm_sigma_limits(float(sigma_data))
        hi = min(hi, canon_hi)
    if hi < lo:
        lo, hi = hi, lo
    return lo, hi

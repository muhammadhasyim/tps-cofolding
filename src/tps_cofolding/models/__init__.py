"""Swappable Boltz-2 denoiser architectures and registry."""

from __future__ import annotations

from tps_cofolding.models.boltz_extensions import (
    FaMethod,
    FrameAveragedScoreModel,
    apply_boltz_equivariant_patches,
)
from tps_cofolding.models.registry import (
    DenoiserVariantConfig,
    DenoiserVariantName,
    DiffDockDenoiserConfig,
    EquiformerDenoiserConfig,
    EquivariantBoltzPatches,
    IPADenoiserConfig,
    apply_score_model_variant,
    build_score_model,
    parse_denoiser_variant_config,
    resolve_denoiser_variant,
)

__all__ = [
    "DenoiserVariantConfig",
    "DenoiserVariantName",
    "DiffDockDenoiserConfig",
    "EquiformerDenoiserConfig",
    "EquivariantBoltzPatches",
    "FaMethod",
    "FrameAveragedScoreModel",
    "IPADenoiserConfig",
    "apply_boltz_equivariant_patches",
    "apply_score_model_variant",
    "build_score_model",
    "parse_denoiser_variant_config",
    "resolve_denoiser_variant",
]

"""Snapshot vanilla Boltz score models before optional Equiformer replacement."""

from __future__ import annotations

from typing import Any

from torch import nn


def snapshot_vanilla_score_model(boltz_model: Any) -> nn.Module | None:
    """Deep-copy vanilla ``score_model`` before replacing with FA/Equiformer."""
    import copy

    structure = getattr(boltz_model, "structure_module", None)
    if structure is None:
        return None
    inner = structure.score_model
    if hasattr(inner, "inner"):
        return None
    from tps_cofolding.models.equiformer_denoiser import EquiformerDenoiser

    if isinstance(inner, EquiformerDenoiser):
        return None
    return copy.deepcopy(inner)

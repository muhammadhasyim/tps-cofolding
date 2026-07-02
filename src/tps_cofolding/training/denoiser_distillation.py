"""Optional distillation loss when training an Equiformer denoiser against vanilla Boltz."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn


def maybe_distill_equiformer_loss(
    boltz_model: Any,
    *,
    r_noisy: Tensor,
    times: Tensor,
    network_kwargs: dict[str, Any],
    multiplicity: int = 1,
    weight: float = 0.0,
    teacher_score_model: nn.Module | None = None,
) -> Tensor | None:
    """Return weighted distillation MSE if ``weight > 0`` and student is Equiformer."""
    if weight <= 0.0:
        return None
    structure = getattr(boltz_model, "structure_module", None)
    if structure is None:
        return None
    student = structure.score_model
    from tps_cofolding.models.equiformer_denoiser import EquiformerDenoiser

    if not isinstance(student, EquiformerDenoiser):
        return None
    teacher = teacher_score_model
    if teacher is None:
        return None
    from tps_cofolding.models.equiformer_denoiser import distill_step_loss

    loss = distill_step_loss(
        student,
        teacher,
        r_noisy=r_noisy,
        times=times,
        s_inputs=network_kwargs["s_inputs"],
        s_trunk=network_kwargs["s_trunk"],
        feats=network_kwargs["feats"],
        diffusion_conditioning=network_kwargs["diffusion_conditioning"],
        multiplicity=multiplicity,
    )
    return weight * loss


def snapshot_vanilla_score_model(boltz_model: Any) -> nn.Module | None:
    """Deep-copy vanilla ``score_model`` before replacing with FA/Equiformer (for distillation)."""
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

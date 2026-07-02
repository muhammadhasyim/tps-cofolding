"""Optional Boltz-2 score-model extensions (frame averaging, equivariant patches).

Full FA implementations live in sibling denoiser modules; this module exposes
shared types and patch hooks used by :mod:`tps_cofolding.models.registry`.
"""

from __future__ import annotations

from typing import Any, Literal

import torch.nn as nn

FaMethod = Literal["se3-weighted", "se3-weighted-all", "wf"]


class FrameAveragedScoreModel(nn.Module):
    """Placeholder type for legacy FA score wrappers (variant removed from registry)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__()
        raise RuntimeError(
            "FrameAveragedScoreModel is not available in this repo slice; "
            "use denoiser variant 'vanilla', 'equiformer', 'ipa', or 'diffdock'."
        )


def apply_boltz_equivariant_patches(
    boltz_model: Any,
    *,
    r_to_q: bool = False,
    ref_pos_invariant: bool = False,
    ref_pos_invariant_residual: bool = False,
) -> None:
    """Apply optional equivariant encoder patches when the backing modules exist."""
    del boltz_model, r_to_q, ref_pos_invariant, ref_pos_invariant_residual

"""Checkpoint utilities for expanding heavy-atom Boltz-2 weights to all-atom mode."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch

logger = logging.getLogger(__name__)


def expand_boltz_state_dict_for_all_atom(
    state_dict: dict[str, torch.Tensor],
    *,
    strict: bool = False,
) -> dict[str, torch.Tensor]:
    """Return *state_dict* unchanged — Boltz-2 diffusion is atom-padded, not fixed-N.

    All-atom mode adds atom **slots** via ``atom_pad_mask`` / expanded ``s_atom`` at
    runtime; no static weight tensors need reshaping.  This helper exists as the
    documented handoff point if future Boltz versions introduce atom-count-specific
    parameters.
    """
    if strict:
        logger.debug(
            "expand_boltz_state_dict_for_all_atom: strict=True (no-op for Boltz-2 padding)."
        )
    return dict(state_dict)


def load_boltz2_all_atom_checkpoint(
    checkpoint: str | Path,
    device: str | torch.device,
    *,
    strict: bool = True,
) -> Any:
    """Load Boltz-2 checkpoint for all-atom fine-tuning (same weights as heavy-only)."""
    from tps_cofolding.backends.boltz.utils import load_boltz2_module

    model = load_boltz2_module(checkpoint, device)
    logger.info(
        "Loaded Boltz-2 checkpoint for all-atom mode from %s (atom slots expanded at runtime).",
        checkpoint,
    )
    return model


__all__ = [
    "expand_boltz_state_dict_for_all_atom",
    "load_boltz2_all_atom_checkpoint",
]

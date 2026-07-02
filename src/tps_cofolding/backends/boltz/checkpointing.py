"""Boltz activation-checkpoint helpers for chain-rule training paths."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

import torch.utils.checkpoint as checkpoint_mod


@contextlib.contextmanager
def non_reentrant_activation_checkpoint() -> Iterator[None]:
    """Force ``use_reentrant=False`` on ``torch.utils.checkpoint.checkpoint``.

    Boltz-2 enables activation checkpointing with PyTorch's legacy reentrant
    default. That mode is incompatible with ``torch.autograd.grad(..., inputs=...)``,
    which the time-dependent potential control law uses for
    ``grad_{X_t} U_theta(x_theta, t)`` when ``x_theta`` depends on the denoiser.
    """
    original = checkpoint_mod.checkpoint

    def _checkpoint_with_non_reentrant_default(
        *args: Any,
        use_reentrant: bool | None = None,
        **kwargs: Any,
    ) -> Any:
        if use_reentrant is None:
            use_reentrant = False
        return original(*args, use_reentrant=use_reentrant, **kwargs)

    checkpoint_mod.checkpoint = _checkpoint_with_non_reentrant_default
    try:
        yield
    finally:
        checkpoint_mod.checkpoint = original


__all__ = ["non_reentrant_activation_checkpoint"]

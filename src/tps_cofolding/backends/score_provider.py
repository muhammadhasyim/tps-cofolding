"""Backend-agnostic score / denoiser protocol for score-tempering PT."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import torch

__all__ = ["DenoiserScoreProvider", "score_from_denoiser"]


@runtime_checkable
class DenoiserScoreProvider(Protocol):
    """Minimal contract for reverse-SDE score tempering.

    Any backend that can evaluate a denoiser at ``(x, sigma)`` can participate
    in score-tempering parallel tempering, without depending on Boltz internals.
    """

    def call_denoiser(self, x: torch.Tensor, sigma: float) -> torch.Tensor:
        """Return denoised coordinates with the same shape as ``x``."""
        ...


def score_from_denoiser(
    provider: DenoiserScoreProvider,
    x: torch.Tensor,
    sigma: float,
) -> torch.Tensor:
    """VE score ``(D(x,σ) - x) / σ²`` from a denoiser call."""
    denoised = provider.call_denoiser(x, float(sigma))
    sig_sq = max(float(sigma) ** 2, 1e-12)
    return (denoised - x) / sig_sq


class CallableDenoiserProvider:
    """Wrap a bare ``(x, sigma) -> denoised`` callable as a score provider."""

    def __init__(self, fn: Any) -> None:
        self._fn = fn

    def call_denoiser(self, x: torch.Tensor, sigma: float) -> torch.Tensor:
        return self._fn(x, float(sigma))

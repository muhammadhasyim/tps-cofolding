"""Bias wrapper that acts on one slice of a multi-CV tensor (OneOPES MultiCV aux)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from tps_cofolding.physics.bias import CVValue, EnhancedSamplingBias

__all__ = ["SliceCVBias"]


def _slice_cv(cv: CVValue, index: int) -> CVValue:
    if isinstance(cv, torch.Tensor):
        flat = cv.reshape(-1)
        if flat.numel() == 1:
            return flat.reshape(())
        return flat[int(index)].reshape(())
    if isinstance(cv, (list, tuple)):
        return float(cv[int(index)])
    return cv


@dataclass
class SliceCVBias:
    """Apply ``inner`` bias to ``cv[index]`` from a stacked CV vector."""

    inner: EnhancedSamplingBias
    cv_index: int

    def evaluate(self, cv: CVValue) -> float:
        if hasattr(self.inner, "evaluate"):
            return float(self.inner.evaluate(_slice_cv(cv, self.cv_index)))  # type: ignore[attr-defined]
        raise TypeError(f"inner bias {type(self.inner)!r} has no evaluate()")

    def compute_acceptance_factor(
        self,
        cv_old: CVValue,
        cv_new: CVValue,
    ) -> torch.Tensor:
        return self.inner.compute_acceptance_factor(
            _slice_cv(cv_old, self.cv_index),
            _slice_cv(cv_new, self.cv_index),
        )

    def update(self, cv_committed: CVValue, mc_step: int) -> None:
        self.inner.update(_slice_cv(cv_committed, self.cv_index), mc_step)

    @property
    def n_kernels(self) -> int:
        return int(getattr(self.inner, "n_kernels", 0))

    @property
    def kbt(self) -> float:
        return float(getattr(self.inner, "kbt", 1.0))

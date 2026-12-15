"""The interface a bias must satisfy; a bias acting on one column of a multi-CV vector."""

from __future__ import annotations

from typing import Protocol, Union, runtime_checkable

import torch
from dataclasses import dataclass

# CV value type for GPU-native bias: 1-D or N-D tensor.
CVValue = Union[float, torch.Tensor]


@runtime_checkable
class EnhancedSamplingBias(Protocol):
    """Protocol for enhanced sampling bias objects used in the TPS loop."""

    def compute_acceptance_factor(self, cv_old: CVValue, cv_new: CVValue) -> torch.Tensor:
        ...

    def update(self, cv_committed: CVValue, mc_step: int) -> None:
        """Advance the bias by one kMC/proposal-move tick.

        Called on *every* proposal move (accepted or rejected) with the
        chain's committed CV -- the new state if accepted, else the held old
        state, so that the bias's step/PACE counter tracks proposal-move
        (kMC) time rather than accepted-move count.
        """
        ...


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

    def update_batch(
        self,
        cv_batch: torch.Tensor,
        mc_step: int,
        *,
        walker_ids: list[int] | None = None,
    ) -> None:
        sliced = cv_batch[:, int(self.cv_index) : int(self.cv_index) + 1]
        ub = getattr(self.inner, "update_batch", None)
        if callable(ub):
            if walker_ids is not None:
                ub(sliced, mc_step, walker_ids=walker_ids)
            else:
                ub(sliced, mc_step)
            return
        for row in range(int(sliced.shape[0])):
            self.inner.update(sliced[row].reshape(()), mc_step)

    @property
    def n_kernels(self) -> int:
        return int(getattr(self.inner, "n_kernels", 0))

    @property
    def kbt(self) -> float:
        return float(getattr(self.inner, "kbt", 1.0))

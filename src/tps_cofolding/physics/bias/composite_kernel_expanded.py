"""OneOPES composite: shared CV kernel bank + score-PT OPES-Expanded."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch

from tps_cofolding.physics.bias import CVValue, EnhancedSamplingBias
from tps_cofolding.physics.bias.opes_expanded_score_pt import TorchOPESExpandedScorePT
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.tilt import PathStatSums

__all__ = ["CompositeKernelExpandedScorePT"]


def _leading_cv(cv: CVValue, ndim: int) -> CVValue:
    if isinstance(cv, torch.Tensor):
        flat = cv.reshape(-1)
        if flat.numel() < ndim:
            raise ValueError(f"CV tensor has {flat.numel()} values, need {ndim}")
        return flat[:ndim]
    if isinstance(cv, (list, tuple)):
        return cv[:ndim]
    if ndim != 1:
        raise ValueError(f"scalar CV cannot satisfy ndim={ndim}")
    return cv


@dataclass
class CompositeKernelExpandedScorePT(EnhancedSamplingBias):
    """Sum of a shared CV-kernel OPES bias and score-PT OPES-Expanded.

    Metropolis acceptance uses the product of the kernel and expanded factors.
    Deposits advance both halves on every committed observation.
    """

    kernel: TorchOPESBias
    expanded: TorchOPESExpandedScorePT
    cv_names: tuple[str, ...]

    @property
    def kbt(self) -> float:
        return float(self.kernel.kbt)

    @property
    def main_ndim(self) -> int:
        return int(self.kernel.ndim)

    def compute_acceptance_factor(
        self,
        cv_old: CVValue,
        cv_new: CVValue,
        *,
        sums_old: PathStatSums,
        sums_new: PathStatSums,
        **kwargs: Any,
    ) -> torch.Tensor:
        del kwargs
        cv_old_k = _leading_cv(cv_old, self.main_ndim)
        cv_new_k = _leading_cv(cv_new, self.main_ndim)
        f_k = self.kernel.compute_acceptance_factor(cv_old_k, cv_new_k)
        f_e = self.expanded.compute_acceptance_factor_from_path_sums(sums_old, sums_new)
        return f_k * f_e

    def compute_acceptance_factor_from_path_sums_batch(
        self,
        cv_old_batch: torch.Tensor,
        cv_new_batch: torch.Tensor,
        sums_old_batch: Sequence[PathStatSums],
        sums_new_batch: Sequence[PathStatSums],
    ) -> torch.Tensor:
        ndim = self.main_ndim
        cv_old_k = cv_old_batch[..., :ndim]
        cv_new_k = cv_new_batch[..., :ndim]
        f_k = self.kernel.compute_acceptance_factor_batch(cv_old_k, cv_new_k)
        f_e = self.expanded.compute_acceptance_factor_from_path_sums_batch(
            sums_old_batch,
            sums_new_batch,
        )
        return f_k * f_e

    def evaluate(self, cv: CVValue, *, sums: PathStatSums | None = None) -> float:
        cv_k = _leading_cv(cv, self.main_ndim)
        total = float(self.kernel.evaluate(cv_k).item())
        if sums is not None:
            total += float(self.expanded.evaluate_from_sums(sums))
        return total

    def evaluate_batch(self, cv: torch.Tensor) -> torch.Tensor:
        return self.kernel.evaluate_batch(cv[..., : self.main_ndim])

    def update(
        self,
        cv_committed: CVValue,
        mc_step: int,
        *,
        sums_committed: PathStatSums,
        **kwargs: Any,
    ) -> None:
        cv_k = _leading_cv(cv_committed, self.main_ndim)
        accepted = {
            key: value
            for key, value in kwargs.items()
            if key in ("height_scale",)
        }
        self.kernel.update(cv_k, mc_step, **accepted)
        self.expanded.update_from_path_sums(sums_committed, mc_step)

    def update_batch(
        self,
        cv_committed: torch.Tensor,
        mc_step: int,
        *,
        sums_batch: Sequence[PathStatSums],
        height_scales: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> None:
        del kwargs
        batch_kwargs: dict[str, Any] = {}
        if height_scales is not None:
            batch_kwargs["height_scales"] = height_scales
        cv_k = cv_committed[..., : self.main_ndim]
        self.kernel.update_batch(cv_k, mc_step, **batch_kwargs)
        self.expanded.update_batch_from_path_sums(sums_batch, mc_step)

    def state_dict(self) -> dict[str, Any]:
        return {
            "cv_names": list(self.cv_names),
            "kernel": self.kernel.state_dict(),
            "expanded": self.expanded.state_dict(),
        }

    @classmethod
    def from_state_dict(
        cls,
        state: dict[str, Any],
        *,
        cv_names: tuple[str, ...] | None = None,
        device: str = "cpu",
    ) -> CompositeKernelExpandedScorePT:
        names = tuple(cv_names or state.get("cv_names") or ())
        kernel = TorchOPESBias.from_state_dict(state["kernel"], device=device)
        expanded = TorchOPESExpandedScorePT.from_state_dict(
            state["expanded"],
            device=device,
        )
        return cls(kernel=kernel, expanded=expanded, cv_names=names)

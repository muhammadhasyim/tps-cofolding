"""Boltz-2 native EDM Heun kernel for architecture-agnostic TPS."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

import torch

from tps_cofolding.backends.base import path_from_segment as path_from_boltz_segment
from tps_cofolding.evaluation.tps.kernel import TPSPath

if TYPE_CHECKING:
    from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore

__all__ = ["BoltzHeunKernel", "path_from_boltz_segment"]


class BoltzHeunKernel:
    """TPS forward kernel wrapping Boltz-2's Karras-style Heun EDM sampler."""

    def __init__(
        self,
        core: BoltzSamplerCore,
        *,
        n_steps: int | None = None,
    ) -> None:
        self._core = core
        self._n_steps_override = n_steps

    @property
    def core(self) -> BoltzSamplerCore:
        return self._core

    @property
    def device(self) -> torch.device:
        return self._core.diffusion.device

    @property
    def n_steps(self) -> int:
        if self._n_steps_override is not None:
            return int(self._n_steps_override)
        if self._core._schedule is None:
            self._core.build_schedule()
        return int(self._core.num_sampling_steps)

    def generate_path(
        self,
        *,
        batch_size: int = 1,
        score_scale: float = 1.0,
        noise_scale: float = 1.0,
    ) -> TPSPath:
        """Full Boltz-2 denoising path from the Gaussian prior."""
        if batch_size != self._core.multiplicity:
            raise ValueError(
                f"batch_size={batch_size} != BoltzSamplerCore.multiplicity="
                f"{self._core.multiplicity}; rebuild core with matching multiplicity"
            )
        if self._core._schedule is None:
            self._core.build_schedule(self.n_steps if self._n_steps_override else None)
        init = self._core.sample_initial_noise()
        del score_scale
        return self.generate_suffix(init, start_step=0, noise_scale=float(noise_scale))

    def generate_suffix(
        self,
        x_k: torch.Tensor,
        start_step: int,
        *,
        batch_size: int | None = None,
        noise_scale: float = 1.0,
        score_scale: float = 1.0,
    ) -> TPSPath:
        """Forward-integrate from ``start_step`` with fresh stochastic draws."""
        del batch_size, score_scale
        if self._core._schedule is None:
            self._core.build_schedule(self.n_steps if self._n_steps_override else None)
        L = self.n_steps
        if start_step < 0 or start_step > L:
            raise ValueError(f"start_step={start_step} out of range [0, {L}]")
        traj_frames, eps_list, r_list, t_list, meta_list = self._core.generate_segment(
            x_k,
            start_step,
            L,
            noise_scale=float(noise_scale),
        )
        return path_from_boltz_segment(
            traj_frames,
            meta_list,
            self._core._schedule,
            start_step,
            eps_list=eps_list,
            rot_list=r_list,
            trans_list=t_list,
        )

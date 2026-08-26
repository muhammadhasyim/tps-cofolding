"""Boltz-2 native EDM Heun kernel for architecture-agnostic TPS."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from tps_cofolding.backends.base import path_from_segment as path_from_boltz_segment
from tps_cofolding.backends.boltz.stochastic_heun import STOCHASTIC_HEUN_SOLVERS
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
        schedule_power: float = 2.0,
    ) -> None:
        self._core = core
        self._n_steps_override = n_steps
        self._schedule_power = float(schedule_power)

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
        score_scale: float | torch.Tensor = 1.0,
        noise_scale: float | torch.Tensor = 1.0,
        guide_fn=None,
    ) -> TPSPath:
        """Full Boltz-2 denoising path from the Gaussian prior."""
        if self._core._schedule is None:
            self._core.build_schedule(self.n_steps if self._n_steps_override else None)
        init = self._core.sample_initial_noise(batch_size=int(batch_size))
        return self.generate_suffix(
            init,
            start_step=0,
            score_scale=score_scale,
            noise_scale=noise_scale,
            guide_fn=guide_fn,
        )

    def score_tempering_log_weight(self, path: TPSPath, score_scale: float) -> float:
        return path.score_tempering_log_weight(score_scale)

    def generate_suffix(
        self,
        x_k: torch.Tensor,
        start_step: int,
        *,
        batch_size: int | None = None,
        noise_scale: float | torch.Tensor = 1.0,
        score_scale: float | torch.Tensor = 1.0,
        guide_fn=None,
        step_eps_override: Sequence[torch.Tensor] | None = None,
    ) -> TPSPath:
        """Forward-integrate from ``start_step`` with fresh or replayed noise."""
        del batch_size
        if self._core._schedule is None:
            self._core.build_schedule(self.n_steps if self._n_steps_override else None)
        L = self.n_steps
        if start_step < 0 or start_step > L:
            raise ValueError(f"start_step={start_step} out of range [0, {L}]")
        seg_kwargs: dict = {
            "noise_scale": noise_scale,
            "score_scale": score_scale,
            "schedule_power": self._schedule_power,
        }
        if guide_fn is not None:
            seg_kwargs["guide_fn"] = guide_fn
        if step_eps_override is not None:
            seg_kwargs["eps_overrides"] = list(step_eps_override)
        traj_frames, eps_list, r_list, t_list, meta_list = self._core.generate_segment(
            x_k,
            start_step,
            L,
            **seg_kwargs,
        )
        solver = getattr(self._core, "sampling_solver", None)
        aug_identity = solver in STOCHASTIC_HEUN_SOLVERS
        return path_from_boltz_segment(
            traj_frames,
            meta_list,
            self._core._schedule,
            start_step,
            eps_list=eps_list if eps_list else None,
            rot_list=r_list if r_list else None,
            trans_list=t_list if t_list else None,
            aug_identity=aug_identity,
        )

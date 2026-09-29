"""Boltz-2 reverse-SDE Euler kernel for score-tempering TPS."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from tps_cofolding._deprecation import warn_deprecated
from tps_cofolding.backends.boltz.reverse_sde_sampler import (
    BoltzReverseSDECore,
    sigmas_from_meta,
)
from tps_cofolding.evaluation.tps.kernel import TPSPath, stack_step_stat

if TYPE_CHECKING:
    from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore

warn_deprecated(
    "tps_cofolding.evaluation.tps.boltz_reverse_sde_kernel",
    replacement="tps_cofolding.evaluation.tps.boltz_heun_kernel.BoltzHeunKernel",
)

__all__ = ["BoltzReverseSDEKernel"]


class BoltzReverseSDEKernel:
    """TPS forward kernel: VE reverse-SDE Euler with rescorable (L_k, Q_k) stats."""

    def __init__(
        self,
        core: BoltzSamplerCore,
        *,
        n_steps: int | None = None,
        schedule_power: float = 2.0,
        sigma_min_stop: float | None = None,
        sigma_tempering_max: float | None = None,
        sigma_tempering_min: float | None = None,
    ) -> None:
        self._sde = BoltzReverseSDECore(
            core,
            n_steps=n_steps,
            schedule_power=schedule_power,
            sigma_min_stop=sigma_min_stop,
            sigma_tempering_max=sigma_tempering_max,
            sigma_tempering_min=sigma_tempering_min,
        )

    @property
    def core(self) -> BoltzSamplerCore:
        return self._sde._core

    @property
    def device(self) -> torch.device:
        return self._sde.device

    @property
    def n_steps(self) -> int:
        return self._sde.n_steps

    @property
    def initial_sigma(self) -> float:
        """Prior width of ``x_0`` from the reverse-SDE sigma ladder."""
        return float(self._sde.effective_sigmas[0])

    def _path_from_segment(
        self,
        traj_frames: list[torch.Tensor],
        meta_list: list[dict],
        start_step: int,
        linear_list: list[torch.Tensor],
        quadratic_list: list[torch.Tensor],
        eps_quadratic_list: list[torch.Tensor],
        noise_dof_list: list[torch.Tensor],
    ) -> TPSPath:
        trajectory = torch.stack(traj_frames, dim=0)
        eff = self._sde.effective_sigmas
        initial_sigma = eff[start_step] if start_step < len(eff) else eff[-1]
        sigmas = sigmas_from_meta(
            initial_sigma,
            meta_list,
            device=trajectory.device,
        )
        step_score_linear = None
        step_score_quadratic = None
        step_eps_quadratic = None
        step_noise_dof = None
        if linear_list:
            step_score_linear = stack_step_stat(linear_list, trajectory)
            step_score_quadratic = stack_step_stat(quadratic_list, trajectory)
            step_eps_quadratic = stack_step_stat(eps_quadratic_list, trajectory)
            step_noise_dof = stack_step_stat(noise_dof_list, trajectory)
        return TPSPath(
            trajectory=trajectory,
            sigmas=sigmas,
            step_score_linear=step_score_linear,
            step_score_quadratic=step_score_quadratic,
            step_eps_quadratic=step_eps_quadratic,
            step_noise_dof=step_noise_dof,
        )

    def generate_path(
        self,
        *,
        batch_size: int = 1,
        score_scale: float = 1.0,
        noise_scale: float = 1.0,
    ) -> TPSPath:
        del noise_scale
        if batch_size != self._sde._core.multiplicity:
            raise ValueError(
                f"batch_size={batch_size} != multiplicity={self._sde._core.multiplicity}",
            )
        init = self._sde.sample_initial_noise()
        return self.generate_suffix(init, start_step=0, score_scale=float(score_scale))

    def generate_suffix(
        self,
        x_k: torch.Tensor,
        start_step: int,
        *,
        batch_size: int | None = None,
        noise_scale: float = 1.0,
        score_scale: float = 1.0,
    ) -> TPSPath:
        del batch_size, noise_scale
        L = self.n_steps
        if start_step < 0 or start_step > L:
            raise ValueError(f"start_step={start_step} out of range [0, {L}]")
        traj, meta, linear, quadratic, eps_quadratic, noise_dof = (
            self._sde.generate_segment(
                x_k,
                start_step,
                L,
                score_scale=float(score_scale),
            )
        )
        return self._path_from_segment(
            traj,
            meta,
            start_step,
            linear,
            quadratic,
            eps_quadratic,
            noise_dof,
        )

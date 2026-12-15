"""The forward kernel shared by both models: Algorithm 18 over any core that can denoise.

The Boltz-2 core satisfies :class:`AF3Core`; this kernel is what makes "the
same sampler" literal: one segment loop, one step, one set of recorded
statistics, for every backend that does.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from tps_cofolding.diffusion.segment import PackedRaggedOverrides, af3_prefix_velocity, af3_segment, af3_segment_ragged
from tps_cofolding.backends.base import path_from_segment
from tps_cofolding.tps.path import TPSPath

__all__ = ["AF3Kernel", "AugOverride"]

AugOverride = Sequence[
    tuple[torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    | None
]


class AF3Kernel:
    """Forward kernel: Algorithm 18 paths with stored noise and augmentation."""

    def __init__(self, core: Any, *, n_steps: int | None = None, schedule_power: float = 0.0) -> None:
        self._core = core
        self._n_steps_override = n_steps
        # Gate ramp exponent; 0 is the Algorithm 18 default (its tail is the floor).
        self._schedule_power = float(schedule_power)

    @property
    def core(self) -> Any:
        return self._core

    @property
    def device(self) -> torch.device:
        return self._core.device

    def _ensure_schedule(self) -> None:
        schedule = getattr(self._core, "_schedule", None)
        if schedule is None:
            self._core.build_schedule(self._n_steps_override)
            return
        if self._n_steps_override is not None and len(self._core.schedule) != int(self._n_steps_override):
            self._core.build_schedule(int(self._n_steps_override))

    @property
    def n_steps(self) -> int:
        if self._n_steps_override is not None:
            return int(self._n_steps_override)
        self._ensure_schedule()
        return len(self._core.schedule)

    @property
    def initial_sigma(self) -> float:
        self._ensure_schedule()
        return float(self._core.schedule[0].sigma_tm)

    def generate_path(
        self,
        *,
        batch_size: int = 1,
        score_scale: float | torch.Tensor = 1.0,
        noise_scale: float | torch.Tensor = 1.0,
        guide_fn: Any | None = None,
    ) -> TPSPath:
        if guide_fn is not None:
            raise ValueError("AF3Kernel has no guided moves")
        self._ensure_schedule()
        init = self._core.sample_initial_noise(batch_size=int(batch_size))
        return self.generate_suffix(init, start_step=0, score_scale=score_scale, noise_scale=noise_scale)

    def prefix_velocity(self, path: TPSPath, k: int) -> torch.Tensor | None:
        """Velocity of step ``k-1`` of ``path``, for a suffix that starts at ``k``."""
        self._ensure_schedule()
        return af3_prefix_velocity(self._core, path, int(k))

    def generate_suffix(
        self,
        x_k: torch.Tensor,
        start_step: int,
        *,
        batch_size: int | None = None,
        noise_scale: float | torch.Tensor = 1.0,
        score_scale: float | torch.Tensor = 1.0,
        guide_fn: Any | None = None,
        step_eps_override: Sequence[torch.Tensor] | None = None,
        step_aug_override: AugOverride | None = None,
        prefix_velocity: torch.Tensor | None = None,
    ) -> TPSPath:
        del batch_size
        if guide_fn is not None:
            raise ValueError("AF3Kernel has no guided moves")
        self._ensure_schedule()
        n = self.n_steps
        if start_step < 0 or start_step > n:
            raise ValueError(f"start_step={start_step} out of range [0, {n}]")
        traj, eps_list, r_list, t_list, meta_list = af3_segment(
            self._core,
            x_k,
            int(start_step),
            n,
            noise_scale=noise_scale,
            score_scale=score_scale,
            schedule_power=self._schedule_power,
            eps_overrides=list(step_eps_override) if step_eps_override is not None else None,
            aug_overrides=list(step_aug_override) if step_aug_override is not None else None,
            prefix_velocity=prefix_velocity,
        )
        return path_from_segment(
            traj,
            meta_list,
            self._core.schedule,
            int(start_step),
            eps_list=eps_list if eps_list else None,
            rot_list=r_list if r_list else None,
            trans_list=t_list if t_list else None,
            aug_identity=False,
        )

    def generate_suffix_ragged(
        self,
        x_starts: Sequence[torch.Tensor],
        start_steps: Sequence[int],
        *,
        noise_scale: float | torch.Tensor = 1.0,
        score_scale: float | torch.Tensor = 1.0,
        eps_overrides: Sequence[Sequence[torch.Tensor] | None] | None = None,
        aug_overrides: Sequence[AugOverride | None] | None = None,
        packed_overrides: PackedRaggedOverrides | None = None,
        prefix_velocities: Sequence[torch.Tensor | None] | None = None,
        batch_cap: int | None = None,
    ) -> list[TPSPath]:
        """Generate per-walker suffixes with independent ``start_steps[r]`` via active-walker batching."""
        self._ensure_schedule()
        return af3_segment_ragged(
            self._core,
            x_starts,
            start_steps,
            self.n_steps,
            noise_scale=noise_scale,
            score_scale=score_scale,
            schedule_power=self._schedule_power,
            eps_overrides=eps_overrides,
            aug_overrides=aug_overrides,
            packed_overrides=packed_overrides,
            prefix_velocities=prefix_velocities,
            batch_cap=batch_cap,
        )

    def score_tempering_log_weight(self, path: TPSPath, score_scale: float) -> float:
        return path.score_tempering_log_weight(score_scale)

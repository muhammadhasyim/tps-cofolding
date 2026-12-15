"""Forward kernel over the Boltz-2 core: Algorithm 18, the native Boltz-2 sampler."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import torch

from tps_cofolding.backends.base import path_from_segment as path_from_boltz_segment
from tps_cofolding.tps.path import TPSPath

if TYPE_CHECKING:
    from tps_cofolding.backends.boltz2.sampler_core import BoltzSamplerCore

__all__ = ["BoltzHeunKernel", "path_from_boltz_segment"]


def _masked(t: torch.Tensor, mask_3: torch.Tensor) -> torch.Tensor:
    return t * mask_3


class BoltzHeunKernel:
    """TPS forward kernel wrapping Boltz-2's stochastic-Heun sampler."""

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

    @property
    def initial_sigma(self) -> float:
        """Prior width of ``x_0`` from the first schedule node."""
        self._ensure_schedule()
        return float(self._core._schedule[0].sigma_tm)

    def _ensure_schedule(self) -> None:
        """Make the core's schedule agree with :attr:`n_steps`.

        Rebuilding only when the schedule is absent is not enough. The live
        builder constructs the Boltz session first, and that session already
        calls ``core.build_schedule(system.diffusion_steps)``, so by the time an
        explicit ``n_steps`` override arrives the schedule exists at the
        campaign's length. ``n_steps`` would then report the override while the
        walk indexed a longer schedule and stopped partway down it, ending the
        path at a mid-schedule sigma -- a half-denoised structure, with nothing
        in the output to show for it.

        A coarser step count must mean a coarser discretization of the whole
        sigma range, not a prefix of a finer one.
        """
        schedule = self._core._schedule
        if schedule is None:
            self._core.build_schedule(
                self.n_steps if self._n_steps_override is not None else None,
            )
            return
        if (
            self._n_steps_override is not None
            and len(schedule) != int(self._n_steps_override)
        ):
            self._core.build_schedule(int(self._n_steps_override))

    def generate_path(
        self,
        *,
        batch_size: int = 1,
        score_scale: float | torch.Tensor = 1.0,
        noise_scale: float | torch.Tensor = 1.0,
        guide_fn=None,
    ) -> TPSPath:
        """Full Boltz-2 denoising path from the Gaussian prior."""
        self._ensure_schedule()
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

    def prefix_velocity(self, path: TPSPath, k: int) -> torch.Tensor | None:
        """Velocity of step ``k-1`` for an Algorithm 18 suffix starting at ``k``."""
        from tps_cofolding.diffusion.segment import af3_prefix_velocity
        from tps_cofolding.diffusion.params import AF3_SOLVERS

        if getattr(self._core, "sampling_solver", None) not in AF3_SOLVERS:
            return None
        self._ensure_schedule()
        return af3_prefix_velocity(self._core, path, int(k))

    def generate_segment(
        self,
        atom_coords: torch.Tensor,
        start_step: int,
        end_step: int,
        *,
        noise_scale: float | torch.Tensor = 1.0,
        score_scale: float | torch.Tensor = 1.0,
        schedule_power: float | None = None,
        guide_fn: Callable[[torch.Tensor, int], torch.Tensor] | None = None,
        eps_overrides: Sequence[torch.Tensor | None] | None = None,
        aug_overrides: Sequence[
            tuple[torch.Tensor, torch.Tensor]
            | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            | None
        ] | None = None,
        prefix_velocity: torch.Tensor | None = None,
    ):
        """Segment API; a guided segment (``guide_fn``) needed the stochastic Heun integrator, which is not included."""
        self._ensure_schedule()
        if guide_fn is None:
            extra: dict[str, Any] = {}
            if aug_overrides is not None:
                extra["aug_overrides"] = aug_overrides
            if prefix_velocity is not None:
                extra["prefix_velocity"] = prefix_velocity
            return self._core.generate_segment(
                atom_coords,
                int(start_step),
                int(end_step),
                noise_scale=noise_scale,
                score_scale=score_scale,
                schedule_power=(
                    self._schedule_power if schedule_power is None else float(schedule_power)
                ),
                eps_overrides=eps_overrides,
                **extra,
            )
        raise ValueError("guide_fn is not supported: this release does not include the stochastic Heun integrator")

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
        step_aug_override: Sequence[
            tuple[torch.Tensor, torch.Tensor]
            | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            | None
        ] | None = None,
        prefix_velocity: torch.Tensor | None = None,
    ) -> TPSPath:
        """Forward-integrate from ``start_step`` with fresh or replayed noise.

        ``step_aug_override`` replays stored SE(3) augmentations and
        ``prefix_velocity`` gives the ``prefix_velocity`` tilt direction; both
        are Algorithm 18 inputs (see :meth:`prefix_velocity`).
        """
        del batch_size
        self._ensure_schedule()
        L = self.n_steps
        if start_step < 0 or start_step > L:
            raise ValueError(f"start_step={start_step} out of range [0, {L}]")
        traj_frames, eps_list, r_list, t_list, meta_list = self.generate_segment(
            x_k,
            start_step,
            L,
            noise_scale=noise_scale,
            score_scale=score_scale,
            guide_fn=guide_fn,
            eps_overrides=(list(step_eps_override) if step_eps_override is not None else None),
            aug_overrides=(list(step_aug_override) if step_aug_override is not None else None),
            prefix_velocity=prefix_velocity,
        )
        return path_from_boltz_segment(
            traj_frames,
            meta_list,
            self._core._schedule,
            start_step,
            eps_list=eps_list if eps_list else None,
            rot_list=r_list if r_list else None,
            trans_list=t_list if t_list else None,
        )

    def generate_suffix_ragged(
        self,
        x_starts: Sequence[torch.Tensor],
        start_steps: Sequence[int],
        *,
        noise_scale: float | torch.Tensor = 1.0,
        score_scale: float | torch.Tensor = 1.0,
        eps_overrides: Sequence[Sequence[torch.Tensor] | None] | None = None,
        aug_overrides: Sequence[Sequence[Any] | None] | None = None,
        packed_overrides: Any | None = None,
        prefix_velocities: Sequence[torch.Tensor | None] | None = None,
        batch_cap: int | None = None,
    ) -> list[TPSPath]:
        """Generate per-walker suffixes with independent ``start_steps[r]`` via active-walker batching."""
        from tps_cofolding.diffusion.segment import af3_segment_ragged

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

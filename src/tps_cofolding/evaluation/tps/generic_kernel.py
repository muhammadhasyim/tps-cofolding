"""Generic TPS kernel wrapping any :class:`~tps_cofolding.backends.base.SamplerCore`."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from tps_cofolding.backends.base import CofoldBackendCapability, path_from_segment
from tps_cofolding.evaluation.tps.kernel import TPSPath

if TYPE_CHECKING:
    from tps_cofolding.backends.base import SamplerCore

__all__ = ["GenericSamplerKernel", "capability_from_core", "initial_sigma_from_schedule"]


def initial_sigma_from_schedule(schedule: Any) -> float:
    """Read ``σ_0`` from a Boltz step object, ``(σ_tm, σ_t)`` pair, or scalar."""
    first = schedule[0]
    if isinstance(first, (tuple, list)):
        return float(first[0])
    sigma = getattr(first, "sigma_tm", None)
    if sigma is not None:
        return float(sigma)
    item = getattr(first, "item", None)
    if callable(item):
        return float(item())
    return float(first)


def capability_from_core(
    core: SamplerCore,
    *,
    name: str,
    has_explicit_hydrogens: bool,
) -> CofoldBackendCapability:
    """Build capability metadata from a sampler core and a single probe coord."""
    if core._schedule is None:  # type: ignore[attr-defined]
        core.build_schedule()
    probe = core.sample_initial_noise()
    n_atoms = int(probe.shape[-2])
    return CofoldBackendCapability(
        name=name,
        n_atoms=n_atoms,
        has_explicit_hydrogens=has_explicit_hydrogens,
    )


class GenericSamplerKernel:
    """TPS forward kernel over any sampler core implementing ``generate_segment``."""

    def __init__(
        self,
        core: SamplerCore,
        *,
        capability: CofoldBackendCapability,
        n_steps: int | None = None,
    ) -> None:
        self._core = core
        self.capability = capability
        self._n_steps_override = n_steps

    @property
    def core(self) -> SamplerCore:
        return self._core

    @property
    def device(self) -> torch.device:
        return self._core.device

    @property
    def n_steps(self) -> int:
        if self._n_steps_override is not None:
            return int(self._n_steps_override)
        schedule = getattr(self._core, "_schedule", None)
        if schedule is None:
            self._core.build_schedule()
        return int(self._core.num_sampling_steps)

    @property
    def initial_sigma(self) -> float:
        """Prior width of ``x_0`` from the first schedule node."""
        self._ensure_schedule()
        return initial_sigma_from_schedule(self._core._schedule)

    def _ensure_schedule(self) -> None:
        """Make the core's schedule agree with :attr:`n_steps`.

        Filling in only an absent schedule is not enough: sessions build one
        from the campaign's step count before an explicit override reaches the
        kernel, so ``n_steps`` would report the override while the walk indexed
        a schedule of a different length and stopped partway down it. A coarser
        step count has to re-discretize the whole sigma range.
        """
        schedule = getattr(self._core, "_schedule", None)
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
        score_scale: float = 1.0,
        noise_scale: float = 1.0,
    ) -> TPSPath:
        del noise_scale
        multiplicity = getattr(self._core, "multiplicity", batch_size)
        if batch_size != multiplicity:
            raise ValueError(
                f"batch_size={batch_size} != sampler multiplicity={multiplicity}"
            )
        self._ensure_schedule()
        init = self._core.sample_initial_noise()
        return self.generate_suffix(init, start_step=0, score_scale=float(score_scale))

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
    ) -> TPSPath:
        del batch_size
        self._ensure_schedule()
        L = self.n_steps
        if start_step < 0 or start_step > L:
            raise ValueError(f"start_step={start_step} out of range [0, {L}]")
        schedule_power = float(getattr(self, "_schedule_power", 2.0))
        seg_kwargs: dict[str, Any] = {}
        code = self._core.generate_segment.__code__.co_varnames
        if "score_scale" in code:
            seg_kwargs["score_scale"] = score_scale
        if "noise_scale" in code:
            seg_kwargs["noise_scale"] = noise_scale
        if "schedule_power" in code:
            seg_kwargs["schedule_power"] = schedule_power
        raw = self._core.generate_segment(x_k, start_step, L, **seg_kwargs)
        if len(raw) == 2:
            traj_frames, meta_list = raw
        elif len(raw) >= 5:
            traj_frames, meta_list = raw[0], raw[-1]
        else:
            traj_frames = raw[0]
            meta_list = raw[-1]
        schedule = getattr(self._core, "_schedule", None)
        return path_from_segment(traj_frames, meta_list, schedule, start_step)

"""OF3p sampler core: OpenFold3's denoiser behind the shared Algorithm 18 step.

Implements the :class:`~tps_cofolding.backends.base.SamplerCore` protocol and
the :class:`~tps_cofolding.backends.af3.segment.AF3Core` protocol, so
:class:`~tps_cofolding.evaluation.tps.af3_kernel.AF3Kernel` runs exactly the
step the Boltz-2 core runs, with OF3's native details (``sigma_min = 4e-4``,
no rigid alignment). The denoiser is injected as a callable so unit tests can
use a fake network without importing ``openfold3``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import torch

from tps_cofolding.backends.af3.params import AF3Params, StepSchedule, af3_schedule

__all__ = ["OF3pConditioning", "OF3pSamplerCore"]


@dataclass
class OF3pConditioning:
    """Cached trunk / diffusion-conditioning tensors for OF3p sampling."""

    # Opaque bags — concrete keys depend on the openfold3 version.
    batch: dict[str, Any]
    s_inputs: torch.Tensor
    s: torch.Tensor
    z: torch.Tensor
    # Atom count for coordinate shapes (may exceed token count when atomized).
    n_atoms: int
    gamma0: float = 0.8
    gamma_min: float = 1.0
    noise_scale_lambda: float = 1.003
    step_scale_eta: float = 1.5
    sigma_data: float = 16.0
    s_max: float = 160.0
    s_min: float = 4e-4
    rho: float = 7.0


@dataclass
class OF3pSamplerCore:
    """Resumable OF3p segment generator implementing SamplerCore."""

    denoise_net: Callable[..., torch.Tensor]
    conditioning: OF3pConditioning
    multiplicity: int = 1
    _schedule: torch.Tensor | None = None
    num_sampling_steps: int = 32
    diffusion: Any = field(default_factory=lambda: _DeviceHolder())
    # Tempering attributes read by the shared Algorithm 18 segment.
    tempering_gate: Any | None = None
    tempering_direction: str | None = None
    record_tilt_direction: bool = False
    always_direction: bool = True
    _steps: list[StepSchedule] | None = None
    _mask_cache: dict[Any, Any] = field(default_factory=dict)

    @property
    def device(self) -> torch.device:
        return self.conditioning.s_inputs.device

    @property
    def af3_params(self) -> AF3Params:
        """OpenFold3's native details of Algorithm 18: no alignment, its own sigma_min."""
        return AF3Params.from_of3p_conditioning(self.conditioning)

    @property
    def atom_mask(self) -> torch.Tensor:
        """``(1, N)`` real-atom mask from the batch, else every atom is real."""
        batch = self.conditioning.batch if isinstance(self.conditioning.batch, dict) else {}
        mask = batch.get("atom_mask")
        n = int(self.conditioning.n_atoms)
        if mask is None:
            return torch.ones(1, n)
        m = torch.as_tensor(mask).reshape(-1)[:n].to(dtype=torch.float32)
        return m.reshape(1, -1)

    def _mask_terms(self, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (device, dtype)
        cached = self._mask_cache.get(key)
        if cached is None:
            mask = self.atom_mask.to(device=device, dtype=dtype)
            mask_3 = mask.unsqueeze(-1)
            count = mask.sum(dim=1, keepdim=True).clamp(min=1.0).unsqueeze(-1)
            cached = (mask, mask_3, count)
            self._mask_cache[key] = cached
        return cached

    @property
    def schedule(self) -> list[StepSchedule]:
        if self._steps is None:
            if self._schedule is None:
                self.build_schedule()
            self._steps = af3_schedule(self.af3_params, self._schedule.tolist())
        return self._steps

    def set_sigma_ladder(self, sigmas: Sequence[float]) -> None:
        """Replace the sigma ladder (tests: run the Boltz ladder through this core)."""
        self._schedule = torch.tensor([float(s) for s in sigmas], dtype=torch.float64)
        self.num_sampling_steps = len(sigmas) - 1
        self._steps = None

    def _call_denoiser(self, x_noisy: torch.Tensor, sigma: Any, *, batch_size: int) -> torch.Tensor:
        """Denoiser at ``(x, sigma)`` with NFE accounting, ``sigma`` a float or a ``(B,)`` tensor."""
        from tps_cofolding.evaluation.nfe_accounting import increment_nfe

        increment_nfe(int(batch_size))
        if isinstance(sigma, torch.Tensor):
            t = sigma.to(device=x_noisy.device, dtype=x_noisy.dtype).reshape(-1)
            if t.numel() == 1:
                t = t.expand(int(x_noisy.shape[0]))
        else:
            t = torch.full((int(x_noisy.shape[0]),), float(sigma), device=x_noisy.device, dtype=x_noisy.dtype)
        out = self.denoise_net(x_noisy=x_noisy, t_hat_noise_level=t, conditioning=self.conditioning)
        if isinstance(out, torch.Tensor) and out.ndim == 4:
            out = out.squeeze(1)
        return out

    def build_schedule(self, num_sampling_steps: int | None = None) -> None:
        n = int(num_sampling_steps if num_sampling_steps is not None else self.num_sampling_steps)
        self.num_sampling_steps = n
        cond = self.conditioning
        step_indices = torch.arange(n + 1, dtype=torch.float64)
        step_size = 1.0 / n
        sigmas = (
            cond.sigma_data
            * (
                cond.s_max ** (1 / cond.rho)
                + step_indices
                * step_size
                * (cond.s_min ** (1 / cond.rho) - cond.s_max ** (1 / cond.rho))
            )
            ** cond.rho
        )
        sigmas[-1] = 0.0
        self._schedule = sigmas
        self._steps = None

    def sample_initial_noise(self, batch_size: int | None = None) -> torch.Tensor:
        """Gaussian noise at the schedule's first sigma, ``(batch_size, N, 3)``.

        ``batch_size`` defaults to :attr:`multiplicity` so existing callers are
        unaffected; passing it explicitly lets a TPS round open a whole walker
        batch from one core, matching
        :meth:`~tps_cofolding.backends.boltz.gpu_core.BoltzSamplerCore.sample_initial_noise`.
        """
        if self._schedule is None:
            self.build_schedule()
        assert self._schedule is not None
        sigma0 = float(self._schedule[0].item())
        n_atoms = int(self.conditioning.n_atoms)
        b = self.multiplicity if batch_size is None else int(batch_size)
        if b < 1:
            raise ValueError(f"batch_size must be >= 1; got {b}")
        return torch.randn(b, n_atoms, 3, device=self.device) * sigma0

    def generate_segment(
        self,
        atom_coords: torch.Tensor,
        start_step: int,
        end_step: int,
        *,
        noise_scale: Any = 1.0,
        score_scale: Any = 1.0,
        schedule_power: float = 0.0,
        eps_overrides: Sequence[torch.Tensor | None] | None = None,
        aug_overrides: Sequence[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
        prefix_velocity: torch.Tensor | None = None,
    ):
        """Steps ``[start_step, end_step)`` of Algorithm 18; see ``backends/af3``."""
        from tps_cofolding.backends.af3.segment import af3_segment

        if self._schedule is None:
            self.build_schedule()
        return af3_segment(
            self,
            atom_coords,
            int(start_step),
            int(end_step),
            noise_scale=noise_scale,
            score_scale=score_scale,
            schedule_power=float(schedule_power),
            eps_overrides=eps_overrides,
            aug_overrides=aug_overrides,
            prefix_velocity=prefix_velocity,
        )

    def call_denoiser(self, x_noisy: torch.Tensor, t_hat: float) -> torch.Tensor:
        """Public denoiser hook for :class:`DenoiserScoreProvider`."""
        t_hat_t = torch.tensor([t_hat], device=x_noisy.device, dtype=x_noisy.dtype)
        out = self.denoise_net(
            x_noisy=x_noisy,
            t_hat_noise_level=t_hat_t,
            conditioning=self.conditioning,
        )
        if isinstance(out, torch.Tensor) and out.ndim == 4:
            out = out.squeeze(1)
        return out


class _DeviceHolder:
    device: torch.device = torch.device("cpu")

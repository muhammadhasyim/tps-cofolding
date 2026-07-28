"""OF3p AF3-style TPS sampler core (heavy-atom-only by default).

Implements the :class:`~tps_cofolding.backends.base.SamplerCore` protocol with
an AF3-like predictor-corrector schedule matching OpenFold3 / Protenix
conventions. The denoiser is injected as a callable so unit tests can use a
fake network without importing ``openfold3``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import torch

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

    @property
    def device(self) -> torch.device:
        return self.conditioning.s_inputs.device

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

    def sample_initial_noise(self) -> torch.Tensor:
        if self._schedule is None:
            self.build_schedule()
        assert self._schedule is not None
        sigma0 = float(self._schedule[0].item())
        n_atoms = int(self.conditioning.n_atoms)
        return torch.randn(self.multiplicity, n_atoms, 3, device=self.device) * sigma0

    def generate_segment(
        self,
        atom_coords: torch.Tensor,
        start_step: int,
        end_step: int,
    ) -> tuple[list[torch.Tensor], list[dict[str, Any]]]:
        if self._schedule is None:
            self.build_schedule()
        schedule = self._schedule
        assert schedule is not None
        traj = [atom_coords.clone()]
        meta_list: list[dict[str, Any]] = []
        x = atom_coords
        pairs = list(zip(schedule[:-1].tolist(), schedule[1:].tolist()))
        for step_idx in range(start_step, end_step):
            c_last, c_tau = pairs[step_idx]
            x, meta = _of3p_single_step(x, float(c_last), float(c_tau), self)
            traj.append(x.clone())
            meta_list.append(meta)
        return traj, meta_list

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


def _of3p_single_step(
    x_l: torch.Tensor,
    c_tau_last: float,
    c_tau: float,
    core: OF3pSamplerCore,
) -> tuple[torch.Tensor, dict[str, float]]:
    """One AF3 predictor-corrector step."""
    cond = core.conditioning
    gamma = float(cond.gamma0) if c_tau > cond.gamma_min else 0.0
    t_hat = c_tau_last * (gamma + 1.0)
    delta_noise = (t_hat**2 - c_tau_last**2) ** 0.5
    x_noisy = x_l + cond.noise_scale_lambda * delta_noise * torch.randn_like(x_l)
    x_denoised = core.call_denoiser(x_noisy, t_hat)
    delta = (x_noisy - x_denoised) / max(t_hat, 1e-12)
    dt = c_tau - t_hat
    x_next = x_noisy + cond.step_scale_eta * dt * delta
    meta = {"sigma_tm": float(c_tau_last), "sigma_t": float(c_tau), "t_hat": float(t_hat)}
    return x_next, meta

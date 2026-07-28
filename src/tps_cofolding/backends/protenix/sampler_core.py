"""Protenix AF3-style TPS sampler core (heavy-atom-only)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import torch

__all__ = ["ProtenixConditioning", "ProtenixSamplerCore"]


@dataclass
class ProtenixConditioning:
    """Cached Pairformer + diffusion-conditioning tensors."""

    input_feature_dict: dict[str, Any]
    s_inputs: torch.Tensor
    s_trunk: torch.Tensor
    z_trunk: torch.Tensor
    pair_z: torch.Tensor
    p_lm: torch.Tensor
    c_l: torch.Tensor
    gamma0: float = 0.8
    gamma_min: float = 1.0
    noise_scale_lambda: float = 1.003
    step_scale_eta: float = 1.5


@dataclass
class ProtenixSamplerCore:
    """Resumable segment generator using Protenix ``DiffusionModule`` steps."""

    denoise_net: Callable[..., torch.Tensor]
    conditioning: ProtenixConditioning
    multiplicity: int = 1
    _schedule: torch.Tensor | None = None
    num_sampling_steps: int = 32
    diffusion: Any = field(default_factory=lambda: _DeviceHolder())


class _DeviceHolder:
    device: torch.device = torch.device("cpu")


def _build_schedule(self, num_sampling_steps: int | None = None) -> None:
    n = int(num_sampling_steps if num_sampling_steps is not None else self.num_sampling_steps)
    self.num_sampling_steps = n
    # Prefer schedule knobs attached from the checkpoint config; else AF3 defaults.
    cond = self.conditioning
    rho = float(getattr(cond, "schedule_rho", 7.0))
    s_max = float(getattr(cond, "schedule_s_max", 160.0))
    s_min = float(getattr(cond, "schedule_s_min", 4e-4))
    sigma_data = float(getattr(cond, "schedule_sigma_data", 16.0))
    step_indices = torch.arange(n + 1, dtype=torch.float64)
    step_size = 1.0 / n
    sigmas = (
        sigma_data
        * (s_max ** (1 / rho) + step_indices * step_size * (s_min ** (1 / rho) - s_max ** (1 / rho)))
        ** rho
    )
    sigmas[-1] = 0.0
    self._schedule = sigmas


def _n_atoms_from_conditioning(cond: ProtenixConditioning) -> int:
    """Resolve atom count from feature dict or cached encoder states.

    Live Protenix ``p_lm`` / ``c_l`` from ``prepare_cache`` are
    ``(..., N_atom, c_atom)``; unit-test stubs may use ``(..., N_atom)``.
    Using ``p_lm.shape[-1]`` alone incorrectly treats the channel width as
    ``N_atom`` (e.g. 16 vs 77) and breaks denoising.
    """
    atom_idx = cond.input_feature_dict.get("atom_to_token_idx")
    if atom_idx is not None:
        return int(atom_idx.shape[0] if atom_idx.ndim == 1 else atom_idx.shape[-1])
    p_lm = cond.p_lm
    if p_lm.ndim >= 3:
        return int(p_lm.shape[-2])
    return int(p_lm.shape[-1])


def _sample_initial_noise(self) -> torch.Tensor:
    if self._schedule is None:
        self.build_schedule()
    n_atoms = _n_atoms_from_conditioning(self.conditioning)
    sigma0 = float(self._schedule[0].item())
    return torch.randn(self.multiplicity, n_atoms, 3, device=self.device) * sigma0


@property
def _device_prop(self) -> torch.device:
    return self.conditioning.s_inputs.device


def _device(self) -> torch.device:
    return self.conditioning.s_inputs.device


def _protenix_single_step(
    x_l: torch.Tensor,
    c_tau_last: float,
    c_tau: float,
    core: ProtenixSamplerCore,
) -> tuple[torch.Tensor, dict[str, float]]:
    """One AF3 predictor-corrector step (adapted from generator.sample_diffusion)."""
    cond = core.conditioning
    gamma = float(cond.gamma0) if c_tau > cond.gamma_min else 0.0
    t_hat = c_tau_last * (gamma + 1.0)
    delta_noise = (t_hat**2 - c_tau_last**2) ** 0.5
    noise = torch.randn_like(x_l)
    x_noisy = x_l + cond.noise_scale_lambda * delta_noise * noise
    t_hat_t = torch.tensor([t_hat], device=x_l.device, dtype=x_l.dtype)
    x_denoised = core.denoise_net(
        x_noisy=x_noisy,
        t_hat_noise_level=t_hat_t,
        input_feature_dict=cond.input_feature_dict,
        s_inputs=cond.s_inputs,
        s_trunk=cond.s_trunk,
        z_trunk=cond.z_trunk,
        pair_z=cond.pair_z,
        p_lm=cond.p_lm,
        c_l=cond.c_l,
    )
    if x_denoised.ndim == 4:
        x_denoised = x_denoised.squeeze(1)
    delta = (x_noisy - x_denoised) / t_hat
    dt = c_tau - t_hat
    x_next = x_noisy + cond.step_scale_eta * dt * delta
    meta = {"sigma_tm": float(c_tau_last), "sigma_t": float(c_tau), "t_hat": float(t_hat)}
    return x_next, meta


def _generate_segment(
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
        x, meta = _protenix_single_step(x, float(c_last), float(c_tau), self)
        traj.append(x.clone())
        meta_list.append(meta)
    return traj, meta_list


def _call_denoiser(self, x: torch.Tensor, sigma: float) -> torch.Tensor:
    """DenoiserScoreProvider hook wrapping the injected ``denoise_net``."""
    cond = self.conditioning
    t_hat = torch.tensor([float(sigma)], device=x.device, dtype=x.dtype)
    out = self.denoise_net(
        x_noisy=x,
        t_hat_noise_level=t_hat,
        input_feature_dict=cond.input_feature_dict,
        s_inputs=cond.s_inputs,
        s_trunk=cond.s_trunk,
        z_trunk=cond.z_trunk,
        pair_z=cond.pair_z,
        p_lm=cond.p_lm,
        c_l=cond.c_l,
    )
    if out.ndim == 4:
        out = out.squeeze(1)
    return out


ProtenixSamplerCore.device = property(_device)  # type: ignore[method-assign]
ProtenixSamplerCore.build_schedule = _build_schedule  # type: ignore[method-assign]
ProtenixSamplerCore.sample_initial_noise = _sample_initial_noise  # type: ignore[method-assign]
ProtenixSamplerCore.generate_segment = _generate_segment  # type: ignore[method-assign]
ProtenixSamplerCore.call_denoiser = _call_denoiser  # type: ignore[method-assign]

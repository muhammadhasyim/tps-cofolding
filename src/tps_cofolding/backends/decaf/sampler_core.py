"""DeCAF-Boltz1 TPS sampler core (flow-map, heavy-atom-only)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

__all__ = ["DeCAFSamplerCore", "DeCAFConditioning"]


@dataclass
class DeCAFConditioning:
    """Trunk outputs passed to ``decaf_forward`` each step."""

    network_condition_kwargs: dict[str, Any]


@dataclass
class DeCAFSamplerCore:
    """Forward segment generator for DeCAF flow-map models."""

    decaf_module: Any
    conditioning: DeCAFConditioning
    multiplicity: int = 1
    use_sde: bool = True
    sde_gamma: float = 1.0
    _schedule: list[tuple[float, float]] | None = None
    num_sampling_steps: int = 10
    diffusion: Any = field(default_factory=lambda: _DeviceHolder())

    @property
    def device(self) -> torch.device:
        return torch.device(getattr(self.decaf_module, "device", "cpu"))


class _DeviceHolder:
    device: torch.device = torch.device("cpu")


def _build_sigma_pairs(num_steps: int, *, sigma_max: float = 80.0, sigma_min: float = 0.0) -> list[tuple[float, float]]:
    sigmas = torch.linspace(sigma_max, sigma_min, num_steps + 1).tolist()
    return [(sigmas[i], sigmas[i + 1]) for i in range(num_steps)]


def _decaf_step(
    atom_coords: torch.Tensor,
    sigma_t: float,
    sigma_r: float,
    decaf_module: Any,
    nck: dict[str, Any],
    *,
    use_sde: bool,
    sde_gamma: float,
) -> torch.Tensor:
    """Single DeCAF flow-map step (mirrors DecafSampler._step_fast SDE branch)."""
    sigma_t_vec = torch.tensor([sigma_t], device=atom_coords.device, dtype=atom_coords.dtype)
    sigma_r_vec = torch.tensor([sigma_r], device=atom_coords.device, dtype=atom_coords.dtype)
    if use_sde and sigma_r > 0:
        sigma_zero = torch.zeros_like(sigma_t_vec)
        phi = decaf_module.decaf_forward(
            atom_coords,
            sigma_t_vec,
            sigma_zero,
            training=False,
            network_condition_kwargs=nck,
        )
        x0 = atom_coords - sigma_t_vec[:, None, None] * phi
        return x0 + sigma_r_vec[:, None, None] * torch.randn_like(atom_coords)
    phi = decaf_module.decaf_forward(
        atom_coords,
        sigma_t_vec,
        sigma_r_vec,
        training=False,
        network_condition_kwargs=nck,
    )
    return atom_coords - (sigma_t_vec - sigma_r_vec)[:, None, None] * phi


# Attach methods to DeCAFSamplerCore
def _build_schedule(self, num_sampling_steps: int | None = None) -> None:
    n = int(num_sampling_steps if num_sampling_steps is not None else self.num_sampling_steps)
    self.num_sampling_steps = n
    decaf = self.decaf_module
    if hasattr(decaf, "sample_schedule"):
        sigmas = decaf.sample_schedule(num_sampling_steps=n)
        if isinstance(sigmas, torch.Tensor):
            sig_list = sigmas.detach().cpu().tolist()
            self._schedule = [(float(sig_list[i]), float(sig_list[i + 1])) for i in range(n)]
            return
    self._schedule = _build_sigma_pairs(n)


def _sample_initial_noise(self) -> torch.Tensor:
    if self._schedule is None:
        self.build_schedule()
    sigma0 = self._schedule[0][0]
    shape = (self.multiplicity, *self._infer_spatial_shape())
    return torch.randn(shape, device=self.device) * sigma0


def _infer_spatial_shape(self) -> tuple[int, int]:
    nck = self.conditioning.network_condition_kwargs
    feats = nck.get("feats")
    if feats is not None and hasattr(feats, "get"):
        mask = feats.get("atom_pad_mask")
        if mask is not None:
            n = int(mask.shape[-1])
            return n, 3
    return 128, 3


def _generate_segment(
    self,
    atom_coords: torch.Tensor,
    start_step: int,
    end_step: int,
) -> tuple[list[torch.Tensor], list[dict[str, Any]]]:
    if self._schedule is None:
        self.build_schedule()
    traj = [atom_coords.clone()]
    meta: list[dict[str, Any]] = []
    x = atom_coords
    nck = self.conditioning.network_condition_kwargs
    for step_idx in range(start_step, end_step):
        sigma_t, sigma_r = self._schedule[step_idx]
        x = _decaf_step(
            x,
            float(sigma_t),
            float(sigma_r),
            self.decaf_module,
            nck,
            use_sde=self.use_sde,
            sde_gamma=self.sde_gamma,
        )
        traj.append(x.clone())
        meta.append({"sigma_tm": float(sigma_t), "sigma_t": float(sigma_r), "t_hat": float(sigma_t)})
    return traj, meta


DeCAFSamplerCore.build_schedule = _build_schedule  # type: ignore[method-assign]
DeCAFSamplerCore.sample_initial_noise = _sample_initial_noise  # type: ignore[method-assign]
DeCAFSamplerCore.generate_segment = _generate_segment  # type: ignore[method-assign]
DeCAFSamplerCore._infer_spatial_shape = _infer_spatial_shape  # type: ignore[attr-defined]

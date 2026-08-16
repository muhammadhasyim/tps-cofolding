"""DeCAF-Boltz1 TPS sampler core (flow-map, heavy-atom-only)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from tps_cofolding.backends.boltz.reverse_sde_sampler import tempering_schedule_c

__all__ = ["DeCAFSamplerCore", "DeCAFConditioning"]


@dataclass
class DeCAFConditioning:
    """Trunk outputs passed to ``decaf_forward`` each step."""

    network_condition_kwargs: dict[str, Any]


@dataclass
class DeCAFSamplerCore:
    """Forward segment generator for DeCAF-Boltz1.

    DeCaf-Boltz1 is a flow-matching model, but for transition path sampling it is
    always run through its stochastic SDE branch (``use_sde=True``), which
    reinstates a per-step Gaussian latent so that shooting moves and score
    tempering behave as for the score-based diffusion kernels. The deterministic
    ODE rollout (``use_sde=False``) is rejected by :meth:`generate_segment`.
    """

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
    score_scale: float = 1.0,
    schedule_power: float = 2.0,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Single DeCAF flow-map step (mirrors DecafSampler._step_fast SDE branch).

    Runs under ``torch.inference_mode``: TPS/score-tempering only needs the
    forward flow-map and analytic (L_k, Q_k) stats. Without this, autograd
    graphs accumulate across SDE steps and OOM on ~300+ residue systems even
    on 140GB H200s.
    """
    sigma_t_vec = torch.tensor([sigma_t], device=atom_coords.device, dtype=atom_coords.dtype)
    sigma_r_vec = torch.tensor([sigma_r], device=atom_coords.device, dtype=atom_coords.dtype)
    meta: dict[str, Any] = {
        "sigma_tm": float(sigma_t),
        "sigma_t": float(sigma_r),
        "t_hat": float(sigma_t),
        "noise_var": float(sigma_r * sigma_r) if use_sde and sigma_r > 0 else 0.0,
    }
    if use_sde and sigma_r > 0:
        sigma_zero = torch.zeros_like(sigma_t_vec)
        with torch.inference_mode():
            phi = decaf_module.decaf_forward(
                atom_coords,
                sigma_t_vec,
                sigma_zero,
                training=False,
                network_condition_kwargs=nck,
            )
        x0 = atom_coords - sigma_t_vec[:, None, None] * phi
        gamma = float(score_scale)

        # Always emit (L_k, Q_k) so score-tempering PT can rescore γ=1 paths
        # against γ≠1 replicas (same contract as Boltz reverse-SDE).
        sig_sq = max(float(sigma_t) * float(sigma_t), 1e-12)
        score = (x0 - atom_coords) / sig_sq
        h_k = float(sigma_r) * float(sigma_r)
        schedule = getattr(decaf_module, "_decaf_schedule_sigmas", None)
        if schedule and len(schedule) >= 2:
            sigma_max = float(schedule[0])
            sigma_min = float(schedule[-1])
        else:
            sigma_max = float(sigma_t)
            sigma_min = float(sigma_r)
        c_gate = tempering_schedule_c(
            float(sigma_t),
            sigma_max=sigma_max,
            sigma_min=sigma_min,
            power=float(schedule_power),
        )
        d_k = float(c_gate) * h_k * score
        mu_base = x0
        mu_gamma = mu_base + (gamma - 1.0) * d_k
        z = torch.randn_like(atom_coords)
        x_next = mu_gamma + sigma_r_vec[:, None, None] * z
        r_k = x_next - mu_base
        h_safe = max(h_k, 1e-12)
        meta["score_linear"] = float(
            ((r_k * d_k).sum(dim=(-2, -1)) / h_safe).reshape(-1)[0].detach().cpu().item()
        )
        meta["score_quadratic"] = float(
            ((d_k * d_k).sum(dim=(-2, -1)) / h_safe).reshape(-1)[0].detach().cpu().item()
        )
        return x_next, meta
    with torch.inference_mode():
        phi = decaf_module.decaf_forward(
            atom_coords,
            sigma_t_vec,
            sigma_r_vec,
            training=False,
            network_condition_kwargs=nck,
        )
    return atom_coords - (sigma_t_vec - sigma_r_vec)[:, None, None] * phi, meta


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
    raise RuntimeError(
        "DeCAFSamplerCore cannot infer atom count: conditioning.feats "
        "lacks atom_pad_mask. Refusing the previous silent (128, 3) fallback "
        "that would corrupt TPS geometry."
    )


def _call_denoiser(self, x: torch.Tensor, sigma: float) -> torch.Tensor:
    """DenoiserScoreProvider hook: ``x_hat = x - σ · φ(x, σ, 0)``.

    Applies ``atom_pad_mask`` when present so padded slots stay zero.
    """
    nck = self.conditioning.network_condition_kwargs
    sigma_t = torch.tensor([float(sigma)], device=x.device, dtype=x.dtype)
    sigma_zero = torch.zeros_like(sigma_t)
    with torch.inference_mode():
        phi = self.decaf_module.decaf_forward(
            x,
            sigma_t,
            sigma_zero,
            training=False,
            network_condition_kwargs=nck,
        )
    denoised = x - sigma_t[:, None, None] * phi
    feats = nck.get("feats") if isinstance(nck, dict) else None
    if feats is not None and hasattr(feats, "get"):
        mask = feats.get("atom_pad_mask")
        if mask is not None:
            m = mask.to(device=denoised.device, dtype=denoised.dtype)
            while m.ndim < denoised.ndim:
                m = m.unsqueeze(-1)
            denoised = denoised * m
    return denoised


def _generate_segment(
    self,
    atom_coords: torch.Tensor,
    start_step: int,
    end_step: int,
    *,
    score_scale: float = 1.0,
    schedule_power: float = 2.0,
) -> tuple[list[torch.Tensor], list[dict[str, Any]]]:
    if not self.use_sde:
        raise ValueError(
            "DeCAFSamplerCore requires use_sde=True for transition path sampling. "
            "The deterministic flow-map (ODE) rollout has a Dirac transition "
            "kernel, so shooting moves are degenerate and no per-step latent "
            "exists to temper; DeCaf-Boltz1 is always run through its stochastic "
            "SDE branch here."
        )
    if self._schedule is None:
        self.build_schedule()
    sig_list = [float(self._schedule[0][0])] + [float(p[1]) for p in self._schedule]
    self.decaf_module._decaf_schedule_sigmas = sig_list  # type: ignore[attr-defined]
    traj = [atom_coords.clone()]
    meta: list[dict[str, Any]] = []
    x = atom_coords
    nck = self.conditioning.network_condition_kwargs
    for step_idx in range(start_step, end_step):
        sigma_t, sigma_r = self._schedule[step_idx]
        x, step_meta = _decaf_step(
            x,
            float(sigma_t),
            float(sigma_r),
            self.decaf_module,
            nck,
            use_sde=self.use_sde,
            sde_gamma=self.sde_gamma,
            score_scale=float(score_scale),
            schedule_power=float(schedule_power),
        )
        traj.append(x.clone())
        meta.append(step_meta)
    return traj, meta


DeCAFSamplerCore.build_schedule = _build_schedule  # type: ignore[method-assign]
DeCAFSamplerCore.sample_initial_noise = _sample_initial_noise  # type: ignore[method-assign]
DeCAFSamplerCore.generate_segment = _generate_segment  # type: ignore[method-assign]
DeCAFSamplerCore._infer_spatial_shape = _infer_spatial_shape  # type: ignore[attr-defined]
DeCAFSamplerCore.call_denoiser = _call_denoiser  # type: ignore[method-assign]

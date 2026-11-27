"""Sampler core of the analytic double well: what Algorithm 18 needs from a model, with no network behind it.

The shared step of ``tps_cofolding.diffusion`` asks a core for five things: the list of steps ``schedule``, the
native details ``af3_params``, the atom mask (``_mask_terms``), the denoiser (``_call_denoiser``) and the tempering
attributes that a replica ladder sets. :class:`DoubleWellCore` supplies them, with the closed-form denoiser of
:class:`~tps_cofolding.backends.toy.double_well.DoubleWell` in the place of the Boltz-2 network. Everything that
turns a denoiser into paths (the step, the segment loop, the recorded statistics, the kernel) is the code Boltz-2
runs on.

Sampler inputs
--------------
A path of ``L`` steps is a deterministic function of its sampler inputs: the Gaussian start ``x_0`` with standard
deviation ``sigma_0`` per component, and one standard Gaussian ``z_k`` per noisy step. Step ``k`` raises the noise
level from ``sigma_k`` to ``t_k = sigma_k (1 + gamma_k)`` by adding ``lambda sqrt(t_k^2 - sigma_k^2) z_k`` and then
moves to ``sigma_{k+1}`` along the denoiser, ``x_{k+1} = x_hat + eta (sigma_{k+1} - t_k) (x_hat - D(x_hat, t_k)) / t_k``.
Steps with ``sigma_{k+1} <= gamma_min`` add no noise. Transition path sampling moves in the space of these inputs.

The values of ``paper`` are those of the paper's double well, which are the Boltz-2 values (``eta = 1.5``,
``lambda = 1.003``, churn ``gamma_0 = 0.8``) on a ladder from ``sigma = 20`` to ``0.001``. With them the sampler does
not reproduce the data distribution, however many steps it takes: the steps are over-relaxed and each one undoes a
jump of the noise level by a factor 1.8, so the sampled wells are narrower (variance 0.24 against 0.5 at 200
steps) and the barrier higher (6.2 kT against 3.3 kT). The reference of a sampling test on this model is therefore
the terminal distribution of the sampler itself, which :mod:`tps_cofolding.backends.toy.reference` computes by
quadrature.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Sequence

import numpy as np
import torch

from tps_cofolding.diffusion.params import AUGMENTATION_IDENTITY, AF3Params, StepSchedule, af3_schedule
from tps_cofolding.backends.toy.double_well import DoubleWell

__all__ = ["PAPER_SAMPLER", "DoubleWellCore", "sampler_params", "sigma_ladder"]

#: Algorithm 18 as the paper runs it on the double well: sigma_data 1, sigma from 20 to 1e-3 with rho 7, churn 0.8
#: above sigma 0.1, noise scale lambda 1.003, step scale eta 1.5. No alignment, and the identity frame.
PAPER_SAMPLER = AF3Params(gamma_0=0.8, gamma_min=0.1, lambda_=1.003, eta=1.5, rho=7.0, sigma_min=1e-3,
                          sigma_max=20.0, sigma_data=1.0, align_to_denoised=False,
                          augmentation=AUGMENTATION_IDENTITY)


def sampler_params(base: str | AF3Params = "paper", **overrides: Any) -> AF3Params:
    """``paper`` or an :class:`AF3Params`, with fields overridden by keyword; always the identity frame."""
    if isinstance(base, AF3Params):
        params = base
    elif str(base).lower() == "paper":
        params = PAPER_SAMPLER
    else:
        raise ValueError(f"sampler must be 'paper' or an AF3Params; got {base!r}")
    return replace(params, **overrides, augmentation=AUGMENTATION_IDENTITY)


def sigma_ladder(params: AF3Params, n_steps: int) -> list[float]:
    """The noise levels of ``n_steps`` steps: ``n_steps`` Karras levels from ``sigma_max`` to ``sigma_min``, then 0.

    ``sigma_i = sigma_data (sigma_max^(1/rho) + i/(n-1) (sigma_min^(1/rho) - sigma_max^(1/rho)))^rho`` in double
    precision, which is the ladder of the paper's double well.
    """
    n = int(n_steps)
    if n < 2:
        raise ValueError(f"a ladder needs at least two steps; got {n}")
    levels = np.linspace(params.sigma_max ** (1 / params.rho), params.sigma_min ** (1 / params.rho), n) ** params.rho
    return [float(params.sigma_data * s) for s in levels] + [0.0]


@dataclass
class DoubleWellCore:
    """Algorithm 18 core whose denoiser is the closed form of the double well.

    ``dtype`` is the precision of the coordinates the core opens walkers with (single precision, like Boltz-2, by
    default). The core lives on the CPU.
    """

    model: DoubleWell = field(default_factory=DoubleWell)
    params: AF3Params = PAPER_SAMPLER
    num_sampling_steps: int = 200
    multiplicity: int = 1
    dtype: torch.dtype = torch.float32
    # Tempering attributes read by the shared Algorithm 18 segment; the study driver sets them for a replica ladder.
    # A score-tempered replica shifts its noise along the score carried from the previous step.
    tempering_gate: Any | None = None
    tempering_direction: str | None = "prefix_velocity"
    record_tilt_direction: bool = False
    always_direction: bool = True
    #: name of the step the core runs, for the helpers that look it up on a core
    sampling_solver: str = "af3"
    _ladder: list[float] | None = None
    _steps: list[StepSchedule] | None = None
    _mask_cache: dict[Any, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.params.augmentation != AUGMENTATION_IDENTITY:
            # The well lies along a fixed axis; a random rotation per step would average it away.
            self.params = replace(self.params, augmentation=AUGMENTATION_IDENTITY)

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    @property
    def af3_params(self) -> AF3Params:
        """Native details of Algorithm 18 for this model: no alignment, the identity frame."""
        return self.params

    @property
    def n_atoms(self) -> int:
        return int(self.model.n_atoms)

    @property
    def atom_mask(self) -> torch.Tensor:
        """``(1, n_atoms)``: every atom is real."""
        return torch.ones(1, self.n_atoms)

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

    def build_schedule(self, num_sampling_steps: int | None = None) -> None:
        n = int(num_sampling_steps if num_sampling_steps is not None else self.num_sampling_steps)
        self.num_sampling_steps = n
        self._ladder = sigma_ladder(self.params, n)
        self._steps = None

    def set_sigma_ladder(self, sigmas: Sequence[float]) -> None:
        """Replace the noise levels (the last one ends the walk, normally 0)."""
        self._ladder = [float(s) for s in sigmas]
        self.num_sampling_steps = len(self._ladder) - 1
        self._steps = None

    @property
    def _schedule(self) -> list[StepSchedule] | None:
        """The steps once a schedule is built, else ``None`` (kernels test this before building one)."""
        if self._ladder is None:
            return None
        if self._steps is None:
            self._steps = af3_schedule(self.params, self._ladder)
        return self._steps

    @property
    def schedule(self) -> list[StepSchedule]:
        if self._ladder is None:
            self.build_schedule()
        steps = self._schedule
        assert steps is not None
        return steps

    def sample_initial_noise(self, batch_size: int | None = None) -> torch.Tensor:
        """Gaussian start at the first noise level, ``(batch_size, n_atoms, 3)``."""
        sigma0 = float(self.schedule[0].sigma_tm)
        b = self.multiplicity if batch_size is None else int(batch_size)
        if b < 1:
            raise ValueError(f"batch_size must be >= 1; got {b}")
        return sigma0 * torch.randn((b, self.n_atoms, 3), dtype=self.dtype)

    def _call_denoiser(self, x_noisy: torch.Tensor, sigma: Any, *, batch_size: int) -> torch.Tensor:
        """``D(x, sigma)`` in closed form, counted as one model call per row like a network evaluation."""
        from tps_cofolding.io.compute_cost import increment_nfe

        increment_nfe(int(batch_size))
        return self.model.denoise_atoms(x_noisy, sigma)

    def call_denoiser(self, x_noisy: torch.Tensor, t_hat: float) -> torch.Tensor:
        """The denoiser without call accounting."""
        return self.model.denoise_atoms(x_noisy, t_hat)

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
        """Steps ``[start_step, end_step)`` of Algorithm 18 through the shared segment loop."""
        from tps_cofolding.diffusion.segment import af3_segment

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

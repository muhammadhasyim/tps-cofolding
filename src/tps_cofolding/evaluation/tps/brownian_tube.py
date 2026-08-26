"""Brownian-tube (correlated-noise) path proposals for TPS.

Implements Stoltz (2007) Eq. (12) partial refresh of stored diffusion noise
``dW`` on :class:`~tps_cofolding.evaluation.tps.kernel.TPSPath` latents.
The tempered form

    dW'_m = alpha_m dW_m + sqrt(1 - alpha_m^2) c_a sqrt(q_m) R_m

leaves ``N(0, c_a^2 q_m I)`` invariant, so the proposal ratio is unity and
acceptance is ``min(1, exp(-beta Delta V) 1_reactive)`` (Gingrich & Geissler
2015: vanishing entropy production).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from enum import Enum
from typing import Literal

import torch

from tps_cofolding.backends.boltz.reverse_sde_sampler import tempering_schedule_c

__all__ = [
    "AlphaScheduleKind",
    "TubeConfig",
    "alpha_schedule_for_suffix",
    "perturb_step_eps",
    "perturb_suffix_step_eps",
    "tube_config_from_dict",
]


class AlphaScheduleKind(str, Enum):
    """One-parameter alpha families from Stoltz (2007)."""

    CONSTANT = "constant"
    SHOOTING_DISTANCE = "shooting_distance"
    SIGMA_AWARE = "sigma_aware"


@dataclass(frozen=True)
class TubeConfig:
    """Configuration for Brownian-tube noise refresh."""

    schedule: AlphaScheduleKind = AlphaScheduleKind.CONSTANT
    alpha: float = 0.8
    K: float = 0.5
    sigma_max: float = 1.0
    sigma_min: float = 0.032
    schedule_power: float = 2.0

    def __post_init__(self) -> None:
        if not (0.0 <= float(self.alpha) <= 1.0):
            raise ValueError(f"tube.alpha must be in [0, 1]; got {self.alpha}")
        if float(self.K) < 0.0:
            raise ValueError(f"tube.K must be >= 0; got {self.K}")
        if float(self.sigma_max) <= float(self.sigma_min):
            raise ValueError(
                "tube.sigma_max must exceed tube.sigma_min; "
                f"got {self.sigma_max} <= {self.sigma_min}",
            )


def tube_config_from_dict(raw: dict | None) -> TubeConfig | None:
    """Parse ``study.tube`` block from campaign YAML."""
    if not raw:
        return None
    schedule_raw = str(raw.get("schedule", "constant")).strip().lower()
    try:
        schedule = AlphaScheduleKind(schedule_raw)
    except ValueError as exc:
        valid = ", ".join(s.value for s in AlphaScheduleKind)
        raise ValueError(
            f"tube.schedule must be one of {{{valid}}}; got {schedule_raw!r}",
        ) from exc
    return TubeConfig(
        schedule=schedule,
        alpha=float(raw.get("alpha", 0.8)),
        K=float(raw.get("K", 0.5)),
        sigma_max=float(raw.get("sigma_max", 1.0)),
        sigma_min=float(raw.get("sigma_min", 0.032)),
        schedule_power=float(raw.get("schedule_power", 2.0)),
    )


def alpha_schedule_for_suffix(
    config: TubeConfig,
    *,
    shoot_index: int,
    sigmas: torch.Tensor | list[float],
    n_steps: int,
) -> list[float]:
    """Return per-step ``alpha_m`` for suffix steps ``m in [shoot_index, n_steps)``."""
    if shoot_index < 0 or shoot_index >= n_steps:
        raise ValueError(
            f"shoot_index={shoot_index} out of range for n_steps={n_steps}",
        )
    sigma_list = (
        [float(s) for s in sigmas.detach().cpu().tolist()]
        if isinstance(sigmas, torch.Tensor)
        else [float(s) for s in sigmas]
    )
    if len(sigma_list) < n_steps + 1:
        raise ValueError(
            f"sigmas length {len(sigma_list)} < n_steps + 1 = {n_steps + 1}",
        )
    alphas: list[float] = []
    for m in range(shoot_index, n_steps):
        if config.schedule is AlphaScheduleKind.CONSTANT:
            alpha_m = float(config.alpha)
        elif config.schedule is AlphaScheduleKind.SHOOTING_DISTANCE:
            dist = float(m - shoot_index)
            alpha_m = min(1.0, float(config.K) * dist)
        elif config.schedule is AlphaScheduleKind.SIGMA_AWARE:
            sigma_m = sigma_list[m]
            c = tempering_schedule_c(
                sigma_m,
                sigma_max=float(config.sigma_max),
                sigma_min=float(config.sigma_min),
                power=float(config.schedule_power),
            )
            alpha_min = float(config.alpha)
            alpha_m = 1.0 - (1.0 - alpha_min) * c
        else:
            _exhaustive: Literal[AlphaScheduleKind.SIGMA_AWARE] = config.schedule
            raise AssertionError(f"unhandled AlphaScheduleKind: {_exhaustive!r}")
        alphas.append(float(max(0.0, min(1.0, alpha_m))))
    return alphas


def _fill_standard_normal(
    tensor: torch.Tensor,
    *,
    rng: random.Random | None = None,
    generator: torch.Generator | None = None,
) -> None:
    if generator is not None:
        tensor.normal_(generator=generator)
        return
    if rng is not None:
        seed = int(rng.getrandbits(63))
        gen = torch.Generator(device=tensor.device)
        gen.manual_seed(seed)
        tensor.normal_(generator=gen)
        return
    tensor.normal_()


def perturb_step_eps(
    dW: torch.Tensor,
    alpha: float,
    q: float,
    noise_scale: float,
    *,
    rng: random.Random | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Partially refresh one step's Brownian increment (Stoltz Eq. 12).

    Parameters
    ----------
    dW
        Stored increment with law ``N(0, c_a^2 q I)``.
    alpha
        Correlation parameter in ``[0, 1]``.
    q
        Step noise variance from the diffusion schedule.
    noise_scale
        Tempering scale ``c_a`` applied to the fresh draw.
    """
    alpha_f = float(max(0.0, min(1.0, alpha)))
    q_f = float(q)
    if q_f <= 0.0:
        return torch.zeros_like(dW)
    if alpha_f >= 1.0 - 1e-15:
        return dW.clone()
    if alpha_f <= 0.0:
        out = torch.empty_like(dW)
        _fill_standard_normal(out, rng=rng, generator=generator)
        return float(noise_scale) * math.sqrt(q_f) * out
    coeff = math.sqrt(max(0.0, 1.0 - alpha_f * alpha_f))
    fresh = torch.empty_like(dW)
    _fill_standard_normal(fresh, rng=rng, generator=generator)
    return alpha_f * dW + coeff * float(noise_scale) * math.sqrt(q_f) * fresh


def perturb_suffix_step_eps(
    step_eps: torch.Tensor,
    step_noise_var: torch.Tensor,
    alphas: list[float],
    *,
    shoot_index: int,
    noise_scale: float,
    rng: random.Random | None = None,
) -> list[torch.Tensor]:
    """Perturb ``step_eps[shoot_index:]`` and return per-step overrides for replay.

    Returns one tensor per suffix integration step (length ``n_steps - shoot_index``).
    """
    n_steps = int(step_eps.shape[0])
    if shoot_index < 0 or shoot_index >= n_steps:
        raise ValueError(f"shoot_index={shoot_index} out of range for L={n_steps}")
    if len(alphas) != n_steps - shoot_index:
        raise ValueError(
            f"alphas length {len(alphas)} != suffix length {n_steps - shoot_index}",
        )
    overrides: list[torch.Tensor] = []
    for j, alpha_m in enumerate(alphas):
        m = shoot_index + j
        q_m = float(step_noise_var[m].item())
        overrides.append(
            perturb_step_eps(
                step_eps[m],
                alpha_m,
                q_m,
                noise_scale,
                rng=rng,
            ),
        )
    return overrides

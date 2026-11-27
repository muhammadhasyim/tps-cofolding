"""Hyperparameters and schedule of Algorithm 18.

The ladder of noise levels is the EDM/Karras one,
``sigma_i = sigma_data (sigma_max^(1/rho) + i/(n-1) (sigma_min^(1/rho) - sigma_max^(1/rho)))^rho``
with a trailing zero, and each step ``sigma_k -> sigma_{k+1}`` raises the noise
to ``t_hat_k = sigma_k (1 + gamma_k)`` before denoising, where
``gamma_k = gamma_0`` while ``sigma_{k+1} > gamma_min`` and 0 below. The injected
noise has variance ``lambda^2 (t_hat_k^2 - sigma_k^2)``, so the steps below
``gamma_min`` are deterministic: they are the same on every tempering replica.

Boltz-2 uses ``gamma_0 = 0.8``, ``gamma_min = 1``, ``lambda = 1.003``,
``eta = 1.5``, ``rho = 7``, ``sigma_data = 16`` and ``sigma_min = 1e-4``, and aligns
the noised structure rigidly onto the denoised one before the Euler step. These
settings stay native per model and are part of the checkpoint fingerprint.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import torch

AUGMENTATION_RANDOM_SE3 = "random_se3"
AUGMENTATION_IDENTITY = "identity"
AUGMENTATIONS = frozenset({AUGMENTATION_RANDOM_SE3, AUGMENTATION_IDENTITY})


#: ``sampling_solver`` names of a Boltz core that runs Algorithm 18 (``euler`` is the legacy alias).
#: Kept here, boltz-free, because the replay helpers consult it where ``boltz`` is not installed.
AF3_SOLVERS = frozenset({"af3", "euler"})


@dataclass(frozen=True)
class StepSchedule:
    """One sampling step: sigma_tm -> sigma_t with gamma on the upper index."""

    sigma_tm: float
    sigma_t: float
    gamma: float
    t_hat: float
    noise_var: float


@dataclass(frozen=True)
class AF3Params:
    """The knobs of Algorithm 18 that a replica ladder must share."""

    gamma_0: float = 0.8
    gamma_min: float = 1.0
    lambda_: float = 1.003
    eta: float = 1.5
    rho: float = 7.0
    sigma_min: float = 1e-4
    sigma_max: float = 160.0
    sigma_data: float = 16.0
    align_to_denoised: bool = False
    augmentation: str = AUGMENTATION_RANDOM_SE3

    def __post_init__(self) -> None:
        if self.augmentation not in AUGMENTATIONS:
            raise ValueError(
                f"augmentation must be one of {sorted(AUGMENTATIONS)}; got {self.augmentation!r}",
            )
        for name in ("gamma_0", "gamma_min", "lambda_", "eta", "rho", "sigma_min", "sigma_max", "sigma_data"):
            value = float(getattr(self, name))
            if value != value or value < 0.0:
                raise ValueError(f"{name} must be a finite non-negative number; got {value!r}")

    @classmethod
    def from_boltz_diffusion(cls, diffusion: Any) -> "AF3Params":
        """Native Boltz-2 details from an ``AtomDiffusion`` (or a mock of one)."""
        return cls(
            gamma_0=float(diffusion.gamma_0),
            gamma_min=float(diffusion.gamma_min),
            lambda_=float(diffusion.noise_scale),
            eta=float(diffusion.step_scale),
            rho=float(diffusion.rho),
            sigma_min=float(diffusion.sigma_min),
            sigma_max=float(diffusion.sigma_max),
            sigma_data=float(diffusion.sigma_data),
            align_to_denoised=bool(getattr(diffusion, "alignment_reverse_diff", False)),
        )

    def fingerprint_dict(self) -> dict[str, Any]:
        """Plain JSON for the checkpoint fingerprint."""
        return asdict(self)

    @classmethod
    def from_fingerprint_dict(cls, data: dict[str, Any]) -> "AF3Params":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


def native_sigma_ladder(params: AF3Params, n_steps: int) -> list[float]:
    """The Boltz-2 sigma ladder: float32 arithmetic, ``n_steps`` levels plus a zero.

    This reproduces ``AtomDiffusion.sample_schedule`` bitwise. A backend that
    wants its own numerics passes its ladder to :func:`af3_schedule`.
    """
    n = int(n_steps)
    inv_rho = 1.0 / params.rho
    steps = torch.arange(n, dtype=torch.float32)
    sigmas = (
        params.sigma_max**inv_rho
        + steps / (n - 1) * (params.sigma_min**inv_rho - params.sigma_max**inv_rho)
    ) ** params.rho
    sigmas = sigmas * params.sigma_data
    return torch.nn.functional.pad(sigmas, (0, 1), value=0.0).tolist()


def af3_schedule(params: AF3Params, sigmas: Sequence[float]) -> list[StepSchedule]:
    """Per-step (gamma, t_hat, noise variance) for a sigma ladder that ends the walk.

    ``gamma`` is keyed on the *lower* sigma of the step, as Boltz-2 and OF3 do.
    """
    ladder = [float(s) for s in sigmas]
    if len(ladder) < 2:
        raise ValueError("a schedule needs at least two sigma levels")
    # Boltz keys gamma through a float32 ``torch.where``; keep that rounding so
    # the two schedules agree bitwise.
    gamma_0 = float(torch.tensor(float(params.gamma_0), dtype=torch.float32))
    out: list[StepSchedule] = []
    for s_tm, s_t in zip(ladder[:-1], ladder[1:]):
        g = gamma_0 if s_t > params.gamma_min else 0.0
        t_hat = s_tm * (1.0 + g)
        noise_var = float((params.lambda_**2) * (t_hat**2 - s_tm**2))
        out.append(StepSchedule(sigma_tm=s_tm, sigma_t=s_t, gamma=g, t_hat=t_hat, noise_var=noise_var))
    return out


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

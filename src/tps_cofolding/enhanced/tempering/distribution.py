"""Score-tempering noise and drift scales, direction names, and tilt placement.

Paper: Eq. (14) [eq:main-tempering]; SI Alg. S5 [alg:score-temper].
"""

from __future__ import annotations

import torch

__all__ = [
    "as_scale_tensor",
    "drift_shift_scale",
    "TILT_DIRECTIONS",
    "TILT_DIRECTION_BANDPASS",
    "TILT_DIRECTION_DRIFT",
    "TILT_PLACEMENTS",
    "TILT_PLACEMENT_INNOVATION",
    "TILT_PLACEMENT_LEGACY",
    "normalize_tilt_direction",
    "normalize_tilt_placement",
]


Scale = float | torch.Tensor


def as_scale_tensor(
    value: Scale,
    *,
    batch: int,
    like: torch.Tensor,
) -> torch.Tensor:
    """Broadcast a scalar or ``(B,)`` scale onto ``like``'s batch and dtype."""
    if isinstance(value, torch.Tensor):
        t = value.to(device=like.device, dtype=like.dtype).reshape(-1)
        if t.numel() == 1:
            return t.expand(int(batch))
        if int(t.numel()) != int(batch):
            raise ValueError(
                f"scale tensor has {int(t.numel())} entries; expected 1 or {int(batch)}",
            )
        return t
    return torch.full((int(batch),), float(value), device=like.device, dtype=like.dtype)


def drift_shift_scale(
    *,
    score_scale: Scale,
    noise_scale: Scale,
) -> float | torch.Tensor:
    """Drift-shift multiplier ``m_i = c_i^2 gamma_i - 1`` of the joint tempering family.

    Paper: Eq. (14) [eq:main-tempering]; SI Alg. S5 [alg:score-temper].

    Parameters
    ----------
    score_scale :
        Target exponent ``gamma`` (``p -> p^gamma``); dimensionless.
        A ``(B,)`` tensor yields a ``(B,)`` shift.
    noise_scale :
        Noise standard-deviation multiplier ``c`` (diffusion scales as
        ``c^2``); dimensionless and strictly positive.

    Returns
    -------
    float or Tensor
        ``s`` such that the tempered mean shift is ``s * d_j``. Zero on the
        fluctuation--dissipation ladder ``gamma = 1 / c^2``, and ``gamma - 1``
        at fixed variance ``c = 1``.
    """
    if isinstance(score_scale, torch.Tensor) or isinstance(noise_scale, torch.Tensor):
        ref = score_scale if isinstance(score_scale, torch.Tensor) else noise_scale
        assert isinstance(ref, torch.Tensor)
        batch = int(ref.reshape(-1).numel()) if ref.numel() > 1 else 1
        if isinstance(score_scale, torch.Tensor) and int(score_scale.reshape(-1).numel()) > 1:
            batch = int(score_scale.reshape(-1).numel())
        if isinstance(noise_scale, torch.Tensor) and int(noise_scale.reshape(-1).numel()) > 1:
            batch = int(noise_scale.reshape(-1).numel())
        gamma = as_scale_tensor(score_scale, batch=batch, like=ref)
        c = as_scale_tensor(noise_scale, batch=batch, like=ref)
        return c * c * gamma - 1.0
    c = float(noise_scale)
    return c * c * float(score_scale) - 1.0


#: Where the replica tilt ``s d`` enters a stochastic-Heun step. ``innovation``
#: passes it through the predictor (exact weights); ``legacy_corrector`` adds
#: it after the predictor and exists to reproduce runs made that way.
TILT_PLACEMENT_INNOVATION = "innovation"


TILT_PLACEMENT_LEGACY = "legacy_corrector"


TILT_PLACEMENTS = frozenset({TILT_PLACEMENT_INNOVATION, TILT_PLACEMENT_LEGACY})


#: What a replica tilts along. ``drift`` is the predictor drift ``h v0``: it heats
#: every mode at every noise level, the noise shell included. ``bandpass`` is
#: ``D(x, sigma_k) - D(x, sigma_{k+1})``, the change of the denoised structure
#: with the declared noise level at fixed input: it vanishes on modes that are
#: still noise, so only resolved modes are heated. Both depend on the state
#: before the step's noise is drawn, so both keep the path weights exact.
TILT_DIRECTION_DRIFT = "drift"


TILT_DIRECTION_BANDPASS = "bandpass"


TILT_DIRECTIONS = frozenset({TILT_DIRECTION_DRIFT, TILT_DIRECTION_BANDPASS})


def normalize_tilt_direction(value: str | None) -> str:
    """Validate a ``tempering_direction`` name; ``None`` is ``drift``."""
    if value is None:
        return TILT_DIRECTION_DRIFT
    name = str(value).strip().lower()
    if name not in TILT_DIRECTIONS:
        raise ValueError(
            f"unknown tempering_direction {value!r}; expected one of "
            f"{sorted(TILT_DIRECTIONS)}",
        )
    return name


def normalize_tilt_placement(value: str | None) -> str:
    """Validate a ``tilt_placement`` name; ``None`` is the exact placement."""
    if value is None:
        return TILT_PLACEMENT_INNOVATION
    name = str(value).strip().lower()
    if name not in TILT_PLACEMENTS:
        raise ValueError(
            f"unknown tilt_placement {value!r}; expected one of {sorted(TILT_PLACEMENTS)}",
        )
    return name

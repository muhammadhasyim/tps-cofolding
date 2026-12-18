"""Shoot-index law pi_k and local-move selection for TPS proposals.

Paper: Eq. (7) [eq:main-proposal]; SI Algs. S2, S4 [alg:tps, alg:tps-opes].
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any
import torch

__all__ = [
    "ShootIndexConfig",
    "parse_shoot_index_config",
]


_DEFAULT_EDM_P_MEAN = -1.2


_DEFAULT_EDM_P_STD = 1.5


_DEFAULT_EDM_SIGMA_DATA = 16.0


_SHOOT_INDEX_MODES = frozenset({"uniform", "edm"})


#: Redraw cap of the edm distribution conditioned on a noisy suffix. On the 200-step
#: ladders 16% of draws snap into the tail, so the cap is never reached.
_EDM_MAX_REDRAWS = 10_000


@dataclass(frozen=True)
class ShootIndexConfig:
    """How to draw the TPS shooting index ``k``."""

    mode: str = "uniform"
    p_mean: float = _DEFAULT_EDM_P_MEAN
    p_std: float = _DEFAULT_EDM_P_STD
    sigma_data: float = _DEFAULT_EDM_SIGMA_DATA
    p_zero: float = 0.0
    independent_shoot_index: bool = False

    def __post_init__(self) -> None:
        mode_norm = str(self.mode).strip().lower()
        if mode_norm not in _SHOOT_INDEX_MODES:
            allowed = ", ".join(sorted(_SHOOT_INDEX_MODES))
            raise ValueError(f"shoot_index_mode must be one of {{{allowed}}}; got {self.mode!r}")
        p_zero_f = float(self.p_zero)
        if not (0.0 <= p_zero_f <= 1.0):
            raise ValueError(f"p_zero must be in [0, 1]; got {self.p_zero}")


def parse_shoot_index_config(study_block: Mapping[str, Any] | None) -> ShootIndexConfig:
    """Read ``study.shoot_index_mode`` and optional EDM / shooting hyperparameters.

    By default, EDM mode assigns ``shoot_p_zero = 0.02`` so the initial Gaussian
    prior ``x_0`` is regularly refreshed via pCN, and ``independent_shoot_index``
    is enabled (``True``) so parallel walkers draw independent shooting indices.
    """
    block = study_block or {}
    mode = str(block.get("shoot_index_mode", "uniform")).strip().lower()
    if mode not in _SHOOT_INDEX_MODES:
        allowed = ", ".join(sorted(_SHOOT_INDEX_MODES))
        raise ValueError(f"shoot_index_mode must be one of {{{allowed}}}; got {mode!r}")
    default_p_zero = 0.02 if mode == "edm" else 0.0
    p_zero = float(block.get("shoot_p_zero", default_p_zero))
    if not (0.0 <= p_zero <= 1.0):
        raise ValueError(f"study.shoot_p_zero must be in [0, 1]; got {p_zero}")
    return ShootIndexConfig(
        mode=mode,
        p_mean=float(block.get("shoot_edm_p_mean", _DEFAULT_EDM_P_MEAN)),
        p_std=float(block.get("shoot_edm_p_std", _DEFAULT_EDM_P_STD)),
        sigma_data=float(block.get("shoot_edm_sigma_data", _DEFAULT_EDM_SIGMA_DATA)),
        p_zero=p_zero,
        independent_shoot_index=bool(block.get("independent_shoot_index", True)),
    )


def _sample_shoot_index(
    L: int,
    rng: random.Random,
    *,
    shoot_min_frac: float = 0.0,
    sigmas: Sequence[float] | torch.Tensor | None = None,
    mode: str = "uniform",
    p_mean: float = _DEFAULT_EDM_P_MEAN,
    p_std: float = _DEFAULT_EDM_P_STD,
    sigma_data: float = _DEFAULT_EDM_SIGMA_DATA,
    p_zero: float = 0.0,
    config: ShootIndexConfig | None = None,
    noise_var: Sequence[float] | torch.Tensor | None = None,
) -> int:
    """Sample a shooting index ``k`` from ``pi_k``, conditioned on a noisy suffix.

    Paper: Eq. (7) [eq:main-proposal]; SI Alg. S2 [alg:tps].

    ``mode='uniform'`` draws ``k`` in ``[1, L-1]``, optionally biased late by
    ``shoot_min_frac`` (classic TPS shooting-point selection).

    ``mode='edm'`` draws Boltz/EDM training noise
    ``σ = σ_data · exp(P_mean + P_std · Z)`` and snaps to the nearest path
    node in ``log σ`` over ``k ∈ [0, L-1]`` (skipping non-positive terminal
    σ). That is the score-matching noise distribution discretized onto the actual
    generation ladder.

    ``p_zero`` mixes a point mass on ``k = 0`` (when ``shoot_min_frac <= 0`` and
    the path has at least one noisy step) so that ``x_0`` and all ``L`` steps can
    be refreshed under ``edm`` (where ``sigma_0 = 160`` sits ~2.2 sigma above
    ``P_mean``).

    ``noise_var`` is the path's per-step injected variance
    (``TPSPath.step_noise_var``). When it is given the distribution is conditioned on a
    suffix that injects noise. Past the last noisy step (Algorithm 18's tail,
    ``σ_{k+1} <= γ_min``) a suffix move replays the stored rigid motions with
    no noise and regenerates the current path, so those indices are never
    returned: ``uniform`` stops at the last noisy index, and ``edm`` discards a
    draw that snaps into the tail and redraws ``Z``. Noisy indices keep their
    relative odds, and a first draw that lands on one is returned unchanged.
    """
    if config is not None:
        mode = config.mode
        p_mean = config.p_mean
        p_std = config.p_std
        sigma_data = config.sigma_data
        p_zero = config.p_zero
    if L <= 1:
        return L
    p_zero_f = float(p_zero)
    if not (0.0 <= p_zero_f <= 1.0):
        raise ValueError(f"p_zero must be in [0, 1]; got {p_zero}")
    last_noisy = _last_noisy_step(noise_var, L)
    if p_zero_f > 0.0 and shoot_min_frac <= 0.0 and (last_noisy is None or last_noisy >= 0):
        if rng.random() < p_zero_f:
            return 0
    mode_norm = str(mode).strip().lower()
    if mode_norm == "uniform":
        lo = 1
        if shoot_min_frac > 0.0:
            frac = min(max(float(shoot_min_frac), 0.0), 1.0)
            lo = min(max(1, math.ceil(frac * (L - 1))), L - 1)
        hi = L - 1 if last_noisy is None else min(L - 1, last_noisy)
        if hi < lo:
            raise ValueError(
                f"no shoot index in [{lo}, {L - 1}] has a suffix that injects noise "
                f"(last noisy step {last_noisy})",
            )
        return rng.randint(lo, hi)
    if mode_norm != "edm":
        allowed = ", ".join(sorted(_SHOOT_INDEX_MODES))
        raise ValueError(f"shoot index mode must be one of {{{allowed}}}; got {mode!r}")
    if sigmas is None:
        raise ValueError("edm shoot index requires path sigmas")
    if isinstance(sigmas, torch.Tensor):
        values = [float(s) for s in sigmas.detach().cpu().reshape(-1).tolist()]
    else:
        values = [float(s) for s in sigmas]
    lo = 0
    if shoot_min_frac > 0.0:
        frac = min(max(float(shoot_min_frac), 0.0), 1.0)
        lo = min(max(0, math.ceil(frac * (L - 1))), L - 1)
    candidates: list[int] = []
    log_sigmas: list[float] = []
    upper = min(int(L), len(values))
    for idx in range(lo, upper):
        sigma_k = values[idx]
        if sigma_k > 0.0:
            candidates.append(idx)
            log_sigmas.append(math.log(sigma_k))
    if not candidates:
        return lo
    if last_noisy is not None and candidates[0] > last_noisy:
        raise ValueError(
            f"no shoot index in [{lo}, {upper - 1}] has a suffix that injects noise "
            f"(last noisy step {last_noisy})",
        )
    for _ in range(_EDM_MAX_REDRAWS):
        z = rng.gauss(0.0, 1.0)
        sigma = float(sigma_data) * math.exp(float(p_mean) + float(p_std) * z)
        log_target = math.log(sigma) if sigma > 0.0 else float("-inf")
        best_i = 0
        best_dist = abs(log_sigmas[0] - log_target)
        for i, log_sigma_k in enumerate(log_sigmas):
            dist = abs(log_sigma_k - log_target)
            if dist < best_dist:
                best_dist = dist
                best_i = i
        if last_noisy is None or candidates[best_i] <= last_noisy:
            return candidates[best_i]
    raise RuntimeError(
        f"edm shoot index: {_EDM_MAX_REDRAWS} draws in a row snapped past the last "
        f"noisy step {last_noisy}; the distribution has almost no mass on noisy indices",
    )


def _last_noisy_step(
    noise_var: Sequence[float] | torch.Tensor | None, L: int,
) -> int | None:
    """Largest ``k < L`` whose step injects noise; ``-1`` if none, ``None`` if unknown."""
    if noise_var is None:
        return None
    if isinstance(noise_var, torch.Tensor):
        flat = noise_var.detach().reshape(int(noise_var.shape[0]), -1)
        values = flat.amax(dim=1).cpu().tolist()
    else:
        values = [float(q) for q in noise_var]
    for k in range(min(int(L), len(values)) - 1, -1, -1):
        if values[k] > 0.0:
            return k
    return -1


def _sample_local_move(
    rng: random.Random,
    *,
    reshuffle_prob: float,
    pcn_prob: float,
) -> str:
    """Sample among the local moves: independent generation (reshuffle), shooting move, plain shoot."""
    rp = max(float(reshuffle_prob), 0.0)
    tp = max(float(pcn_prob), 0.0)
    if rp + tp > 1.0 + 1e-12:
        raise ValueError(
            f"reshuffle_prob + pcn_prob must be <= 1; "
            f"got {rp} + {tp}",
        )
    u = rng.random()
    if rp > 0.0 and u < rp:
        return "reshuffle"
    if tp > 0.0 and u < rp + tp:
        return "pcn"
    return "shoot"

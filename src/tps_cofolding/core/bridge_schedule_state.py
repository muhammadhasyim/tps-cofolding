"""Map EDM noise levels to bridge schedule state (t, a_t, κ_{1|t})."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from tps_cofolding.core.bridge import AdjointNoiseSchedule
from tps_cofolding.core.preconditioning import a_t_from_sigma_edm, t_from_sigma_edm


@dataclass(frozen=True)
class BridgeScheduleState:
    """Bridge quantities at a batch of EDM query noise levels."""

    sigma: torch.Tensor
    t: torch.Tensor
    a: torch.Tensor
    _kappa_1t: torch.Tensor

    def kappa_1t(self) -> torch.Tensor:
        return self._kappa_1t


def a_from_sigma(sigma: torch.Tensor, h1: float) -> torch.Tensor:
    """Bridge interpolation coefficient ``a_t`` from EDM ``sigma``."""
    return a_t_from_sigma_edm(sigma, h1)


def sigma_sde_from_sigma(
    sigma: torch.Tensor,
    schedule: AdjointNoiseSchedule,
    h1: float,
) -> torch.Tensor:
    """ASBS SDE diffusion coefficient σ_t at the bridge time for ``sigma``."""
    t = t_from_sigma_edm(sigma, schedule, h1)
    return schedule.sigma_t(t)


def bridge_state_from_sigma(
    sigma: torch.Tensor,
    schedule: AdjointNoiseSchedule,
    h1: float,
) -> BridgeScheduleState:
    """Resolve ``(sigma, t, a, κ_{1|t})`` for a batch of EDM noise levels."""
    dtype = sigma.dtype
    sigma_work = sigma.reshape(-1).to(dtype=torch.float64)
    a = a_t_from_sigma_edm(sigma_work, h1).to(dtype=dtype)
    t = t_from_sigma_edm(sigma_work, schedule, h1).to(dtype=dtype)
    kappa = schedule.kappa_1_given_t(t.to(torch.float64)).to(dtype=dtype)
    return BridgeScheduleState(sigma=sigma_work.to(dtype=dtype), t=t, a=a, _kappa_1t=kappa)


def schedule_tensors_from_sigma(
    sigma: torch.Tensor,
    schedule: AdjointNoiseSchedule,
    h1: float,
    *,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(sigma_sde_t, kappa_1t, bridge_gain_t)`` for EDM ``sigma`` batch."""
    from tps_cofolding.core.rollout_support.asbs_notation import sigma_over_kappa_1t

    state = bridge_state_from_sigma(sigma, schedule, h1)
    sigma_sde = schedule.sigma_t(state.t).view(-1, 1, 1).to(dtype)
    kappa_1t = state.kappa_1t().view(-1, 1, 1).to(dtype)
    bridge_gain = sigma_over_kappa_1t(state.t, schedule).to(dtype)
    return sigma_sde, kappa_1t, bridge_gain

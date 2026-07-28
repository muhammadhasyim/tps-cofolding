"""Backend-agnostic VE reverse-SDE kernel for score-tempering TPS-OPES-PT.

Any sampler core implementing :class:`~tps_cofolding.backends.score_provider.DenoiserScoreProvider`
(``call_denoiser``) can be wrapped. Emits ``(L_k, Q_k)`` statistics for replica
exchange. Promoted from the OF3p-specific kernel so DeCAF / Protenix share one
implementation.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from tps_cofolding.backends.boltz.reverse_sde_sampler import (
    score_tempering_log_weight_from_stats,
    tempering_schedule_c,
)
from tps_cofolding.backends.score_provider import score_from_denoiser
from tps_cofolding.evaluation.tps.kernel import TPSPath

__all__ = ["ScoreTemperingReverseSDEKernel"]


class ScoreTemperingReverseSDEKernel:
    """VE reverse-SDE Euler on any core with ``call_denoiser`` + a sigma schedule."""

    def __init__(
        self,
        session: Any,
        *,
        n_steps: int | None = None,
        schedule_power: float = 2.0,
    ) -> None:
        self.session = session
        self._core = session.core
        self._schedule_power = float(schedule_power)
        if not hasattr(self._core, "call_denoiser"):
            raise TypeError(
                f"{type(self._core).__name__} lacks call_denoiser; "
                "cannot build score-tempering reverse-SDE kernel"
            )
        if n_steps is not None:
            self._core.build_schedule(int(n_steps))
        elif getattr(self._core, "_schedule", None) is None:
            self._core.build_schedule()

    @property
    def device(self) -> torch.device:
        return self._core.device

    @property
    def n_steps(self) -> int:
        schedule = getattr(self._core, "_schedule", None)
        if schedule is None:
            self._core.build_schedule()
            schedule = self._core._schedule
        assert schedule is not None
        if isinstance(schedule, torch.Tensor):
            return int(schedule.numel()) - 1
        if isinstance(schedule, (list, tuple)):
            # DeCAF stores (sigma_t, sigma_r) pairs — one pair per transition.
            if schedule and isinstance(schedule[0], tuple):
                return int(len(schedule))
            return max(int(len(schedule)) - 1, 0)
        return int(self._core.num_sampling_steps)

    def _sigmas(self) -> list[float]:
        schedule = getattr(self._core, "_schedule", None)
        if schedule is None:
            self._core.build_schedule()
            schedule = self._core._schedule
        assert schedule is not None
        if isinstance(schedule, torch.Tensor):
            return [float(s) for s in schedule.tolist()]
        if isinstance(schedule, (list, tuple)):
            if schedule and isinstance(schedule[0], tuple):
                # Pairs (sigma_tm, sigma_t) → ladder [σ0, σ1, …, σN]
                out = [float(schedule[0][0])]
                for pair in schedule:
                    out.append(float(pair[1]))
                return out
            return [float(s) for s in schedule]
        raise TypeError(f"unsupported schedule type: {type(schedule)!r}")

    def generate_path(
        self,
        *,
        batch_size: int = 1,
        score_scale: float = 1.0,
        noise_scale: float = 1.0,
    ) -> TPSPath:
        del noise_scale
        multiplicity = int(getattr(self._core, "multiplicity", batch_size))
        if batch_size != multiplicity:
            raise ValueError(
                f"batch_size={batch_size} != multiplicity={multiplicity}"
            )
        init = self._core.sample_initial_noise()
        return self.generate_suffix(init, start_step=0, score_scale=float(score_scale))

    def generate_suffix(
        self,
        x_k: torch.Tensor,
        start_step: int,
        *,
        batch_size: int | None = None,
        score_scale: float = 1.0,
        noise_scale: float = 1.0,
    ) -> TPSPath:
        del batch_size, noise_scale
        sigmas = self._sigmas()
        n_trans = len(sigmas) - 1
        gamma = float(score_scale)
        sigma_max = float(sigmas[0])
        sigma_min = float(next((s for s in reversed(sigmas) if s > 0.0), 1e-4))

        traj = [x_k]
        linear_list: list[torch.Tensor] = []
        quadratic_list: list[torch.Tensor] = []
        sigma_out = [sigmas[start_step]]
        x = x_k
        for j in range(start_step, n_trans):
            sigma_j = float(sigmas[j])
            sigma_jp1 = float(sigmas[j + 1])
            if sigma_j <= sigma_jp1 + 1e-12:
                h = 1e-12
            else:
                h = sigma_j * sigma_j - sigma_jp1 * sigma_jp1
            s = score_from_denoiser(self._core, x, sigma_j)
            c = tempering_schedule_c(
                sigma_j,
                sigma_max=sigma_max,
                sigma_min=sigma_min,
                power=self._schedule_power,
            )
            d = c * h * s
            mu_base = x + h * s
            mu_gamma = mu_base + (gamma - 1.0) * d
            z = torch.randn_like(x)
            x_next = mu_gamma + math.sqrt(max(h, 0.0)) * z
            r = x_next - mu_base
            h_safe = max(h, 1e-12)
            linear_list.append(((r * d).sum(dim=(-2, -1)) / h_safe).detach())
            quadratic_list.append(((d * d).sum(dim=(-2, -1)) / h_safe).detach())
            x = x_next
            traj.append(x)
            sigma_out.append(sigma_jp1)

        trajectory = torch.stack(traj, dim=0)
        step_score_linear = torch.stack(
            [t.reshape(-1)[0] for t in linear_list], dim=0
        ).to(dtype=torch.float64, device=trajectory.device)
        step_score_quadratic = torch.stack(
            [t.reshape(-1)[0] for t in quadratic_list], dim=0
        ).to(dtype=torch.float64, device=trajectory.device)
        return TPSPath(
            trajectory=trajectory,
            sigmas=torch.tensor(sigma_out, dtype=torch.float32, device=trajectory.device),
            step_score_linear=step_score_linear,
            step_score_quadratic=step_score_quadratic,
        )

    def score_tempering_log_weight(self, path: TPSPath, score_scale: float) -> float:
        return score_tempering_log_weight_from_stats(
            path.step_score_linear,
            path.step_score_quadratic,
            score_scale,
        )

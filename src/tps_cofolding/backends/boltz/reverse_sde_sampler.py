"""VE reverse-SDE Euler–Maruyama kernel for score tempering (Gaussian transitions)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

__all__ = [
    "BoltzReverseSDECore",
    "ScoreTemperingStepStats",
    "tempering_schedule_c",
    "score_tempering_log_weight_from_stats",
]


@dataclass(frozen=True)
class ScoreTemperingStepStats:
    """Per-step sufficient statistics for rescorable score-tempering weights."""

    linear: torch.Tensor
    quadratic: torch.Tensor
    h_k: float


def tempering_schedule_c(
    sigma: float,
    *,
    sigma_max: float,
    sigma_min: float,
    power: float = 2.0,
) -> float:
    """Ramp tempering off at high noise: c(sigma_max)=0, c(sigma_min)=1."""
    if sigma_max <= sigma_min:
        return 1.0
    if sigma <= sigma_min:
        return 1.0
    if sigma >= sigma_max:
        return 0.0
    log_ratio = (math.log(sigma_max) - math.log(max(sigma, 1e-12))) / (
        math.log(sigma_max) - math.log(max(sigma_min, 1e-12))
    )
    return float(max(0.0, min(1.0, log_ratio**power)))


def score_tempering_log_weight_from_stats(
    linear: torch.Tensor | None,
    quadratic: torch.Tensor | None,
    score_scale: float,
) -> float:
    """Evaluate ``log W_gamma = sum_k [-(gamma-1)L_k + 0.5(gamma-1)^2 Q_k]``."""
    if linear is None or quadratic is None:
        return 0.0
    delta = float(score_scale) - 1.0
    if abs(delta) < 1e-15:
        return 0.0
    value = -delta * linear + 0.5 * delta * delta * quadratic
    return float(value.sum().detach().cpu().item())


class BoltzReverseSDECore:
    """Reverse-SDE segment generator using a Boltz denoiser (score before noise)."""

    def __init__(
        self,
        boltz_core: Any,
        *,
        n_steps: int | None = None,
        schedule_power: float = 2.0,
        sigma_min_stop: float | None = None,
    ) -> None:
        self._core = boltz_core
        self._n_steps_override = n_steps
        self._schedule_power = float(schedule_power)
        self._sigma_min_stop = sigma_min_stop

    @property
    def device(self) -> torch.device:
        return self._core.diffusion.device

    @property
    def n_steps(self) -> int:
        if self._n_steps_override is not None:
            return int(self._n_steps_override)
        if self._core._schedule is None:
            self._core.build_schedule()
        return int(self._core.num_sampling_steps)

    def _schedule_sigmas(self) -> tuple[float, float]:
        if self._core._schedule is None:
            self._core.build_schedule(self._n_steps_override)
        sch = self._core.schedule
        sigma_max = float(sch[0].sigma_tm)
        sigma_min = float(sch[-1].sigma_t)
        if self._sigma_min_stop is not None:
            sigma_min = max(float(self._sigma_min_stop), sigma_min)
        return sigma_max, sigma_min

    def sample_initial_noise(self) -> torch.Tensor:
        if self._core._schedule is None:
            self._core.build_schedule(self._n_steps_override)
        return self._core.sample_initial_noise()

    def _masked_center(self, atom_coords: torch.Tensor) -> torch.Tensor:
        return self._core._masked_center(atom_coords)

    def _score_at(
        self,
        x_k: torch.Tensor,
        sigma_k: float,
    ) -> torch.Tensor:
        b = x_k.shape[0]
        denoised = self._core._call_denoiser(x_k, sigma_k, batch_size=b)
        sig_sq = max(float(sigma_k) ** 2, 1e-12)
        return (denoised - x_k) / sig_sq

    def _step_stats(
        self,
        r_k: torch.Tensor,
        d_k: torch.Tensor,
        h_k: float,
    ) -> ScoreTemperingStepStats:
        h = max(float(h_k), 1e-12)
        linear = (r_k * d_k).sum(dim=(-2, -1)) / h
        quadratic = (d_k * d_k).sum(dim=(-2, -1)) / h
        return ScoreTemperingStepStats(
            linear=linear.detach(),
            quadratic=quadratic.detach(),
            h_k=h,
        )

    @torch.inference_mode()
    def generate_segment(
        self,
        atom_coords: torch.Tensor,
        start_step: int,
        end_step: int,
        *,
        score_scale: float = 1.0,
    ) -> tuple[
        list[torch.Tensor],
        list[dict[str, Any]],
        list[torch.Tensor],
        list[torch.Tensor],
    ]:
        """Integrate reverse-SDE steps ``start_step .. end_step - 1`` inclusive."""
        if self._core._schedule is None:
            self._core.build_schedule(self._n_steps_override)
        sigma_max, sigma_min = self._schedule_sigmas()
        gamma = float(score_scale)
        traj = [atom_coords]
        meta_list: list[dict[str, Any]] = []
        linear_list: list[torch.Tensor] = []
        quadratic_list: list[torch.Tensor] = []
        x = atom_coords
        for step_idx in range(start_step, end_step):
            sch = self._core.schedule[step_idx]
            sigma_k = float(sch.sigma_tm)
            sigma_kp1 = float(sch.sigma_t)
            if sigma_k <= sigma_kp1 + 1e-12:
                raise ValueError(
                    f"reverse-SDE requires decreasing sigma; got {sigma_k} -> {sigma_kp1}",
                )
            h_k = sigma_k * sigma_k - sigma_kp1 * sigma_kp1
            if h_k <= 0.0:
                raise ValueError(f"non-positive variance increment h_k={h_k}")

            x = self._masked_center(x)
            s_k = self._score_at(x, sigma_k)
            c_k = tempering_schedule_c(
                sigma_k,
                sigma_max=sigma_max,
                sigma_min=sigma_min,
                power=self._schedule_power,
            )
            d_k = c_k * h_k * s_k
            mu_base = x + h_k * s_k
            mu_gamma = mu_base + (gamma - 1.0) * d_k
            z_k = torch.randn_like(x)
            x_next = mu_gamma + math.sqrt(h_k) * z_k
            r_k = x_next - mu_base
            stats = self._step_stats(r_k, d_k, h_k)
            linear_list.append(stats.linear)
            quadratic_list.append(stats.quadratic)
            meta_list.append(
                {
                    "sigma_tm": sigma_k,
                    "sigma_t": sigma_kp1,
                    "h_k": h_k,
                    "score_scale": gamma,
                    "tempering_c": c_k,
                },
            )
            x = x_next
            traj.append(x)

        if end_step >= self.n_steps and sigma_min > 0.0:
            x = self._masked_center(x)
            denoised = self._core._call_denoiser(x, sigma_min, batch_size=x.shape[0])
            traj.append(denoised)
            meta_list.append(
                {
                    "sigma_tm": sigma_min,
                    "sigma_t": 0.0,
                    "h_k": 0.0,
                    "terminal_denoise": True,
                },
            )

        return traj, meta_list, linear_list, quadratic_list

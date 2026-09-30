"""Backend-agnostic VE reverse-SDE kernel for score-tempering TPS-OPES-PT.

Any sampler core implementing :class:`~tps_cofolding.backends.score_provider.DenoiserScoreProvider`
(``call_denoiser``) can be wrapped. Emits ``(L_k, Q_k)`` statistics for replica
exchange. Promoted from the OF3p-specific kernel so DeCAF / Protenix share one
implementation.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Sequence
from typing import Any

import torch

from tps_cofolding.backends.boltz.reverse_sde_sampler import (
    TemperingGate,
    resolve_tempering_window,
    score_tempering_log_weight_from_stats,
    tempering_gate_value,
    validate_tempering_bound,
)
from tps_cofolding.backends.score_provider import score_from_denoiser
from tps_cofolding.evaluation.tps.kernel import TPSPath, stack_step_stat

__all__ = ["ScoreTemperingReverseSDEKernel"]


def _broadcast_tempering_scale(
    scale: float | torch.Tensor,
    *,
    batch: int,
    ref: torch.Tensor,
) -> torch.Tensor:
    """Per-walker tempering knob aligned with ``ref``'s batch axis."""
    if isinstance(scale, torch.Tensor):
        out = scale.to(device=ref.device, dtype=ref.dtype)
        if out.ndim == 0 or out.numel() == 1:
            return out.reshape(()).expand(batch)
        if int(out.shape[0]) != batch:
            raise ValueError(
                f"tempering scale batch {int(out.shape[0])} != walker batch {batch}",
            )
        return out
    return torch.full((batch,), float(scale), device=ref.device, dtype=ref.dtype)


def _scale_for_coords(scale_b: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return scale_b.view(-1, *([1] * (x.ndim - 1)))


class ScoreTemperingReverseSDEKernel:
    """VE reverse-SDE Euler on any core with ``call_denoiser`` + a sigma schedule."""

    def __init__(
        self,
        session: Any,
        *,
        n_steps: int | None = None,
        schedule_power: float = 2.0,
        sigma_tempering_max: float | None = None,
        sigma_tempering_min: float | None = None,
        record_tilt_direction: bool = False,
    ) -> None:
        self.session = session
        self._core = session.core
        self._schedule_power = float(schedule_power)
        # A replica ladder needs each step's tilt direction to re-standardize
        # stored noise after a swap; it costs one trajectory-sized tensor.
        self._record_tilt_direction = bool(record_tilt_direction)
        # ``None`` keeps the legacy ramp driven by ``schedule_power``.
        self._tempering_gate: TemperingGate | None = None
        self._tempering_direction: str = "drift"
        # Validate now rather than at the first rollout: a bad ramp bound is a
        # config error, and discovering it 200 denoiser calls into a
        # 10,000-round cell is far too late.
        self._sigma_tempering_max = validate_tempering_bound(
            "sigma_tempering_max", sigma_tempering_max,
        )
        self._sigma_tempering_min = validate_tempering_bound(
            "sigma_tempering_min", sigma_tempering_min,
        )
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

    @property
    def initial_sigma(self) -> float:
        """Prior width of ``x_0`` from the first schedule sigma."""
        return float(self._sigmas()[0])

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

    def tempering_window(self) -> tuple[float, float]:
        """Resolved ``(sigma_max, sigma_min)`` the ``c`` ramp interpolates over.

        Defaults to the native schedule's own top and bottom, so an unconfigured
        kernel reproduces the historical behaviour exactly.
        """
        sigmas = self._sigmas()
        native_max = float(sigmas[0])
        native_min = float(next((s for s in reversed(sigmas) if s > 0.0), 1e-4))
        return resolve_tempering_window(
            native_max,
            native_min,
            sigma_tempering_max=self._sigma_tempering_max,
            sigma_tempering_min=self._sigma_tempering_min,
        )

    def tempering_sigma_max(self) -> float:
        """Sigma at and above which ``c`` is exactly 0 (no tempering)."""
        return self.tempering_window()[0]

    def tempering_sigma_min(self) -> float:
        """Sigma at and below which ``c`` is exactly 1 (full tempering)."""
        return self.tempering_window()[1]

    def generate_path(
        self,
        *,
        batch_size: int = 1,
        score_scale: float | torch.Tensor = 1.0,
        noise_scale: float | torch.Tensor = 1.0,
    ) -> TPSPath:
        del noise_scale
        init = self._sample_initial_noise(int(batch_size))
        return self.generate_suffix(init, start_step=0, score_scale=score_scale)

    def _sample_initial_noise(self, batch_size: int) -> torch.Tensor:
        """Open ``batch_size`` walkers on cores that support it.

        Boltz and OF3p cores take ``batch_size``; DeCAF and Protenix cores are
        still fixed to their ``multiplicity``, so ask them for their default
        and refuse a mismatch rather than silently sampling the wrong width.
        """
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1; got {batch_size}")
        sampler = self._core.sample_initial_noise
        if "batch_size" in inspect.signature(sampler).parameters:
            return sampler(batch_size=batch_size)
        init = sampler()
        rows = int(init.shape[0])
        if rows != batch_size:
            raise ValueError(
                f"{type(self._core).__name__}.sample_initial_noise takes no "
                f"batch_size and returned {rows} rows, but batch_size="
                f"{batch_size} was requested",
            )
        return init

    def generate_suffix(
        self,
        x_k: torch.Tensor,
        start_step: int,
        *,
        batch_size: int | None = None,
        score_scale: float | torch.Tensor = 1.0,
        noise_scale: float | torch.Tensor = 1.0,
        step_eps_override: Sequence[torch.Tensor] | None = None,
    ) -> TPSPath:
        """Integrate from ``x_k`` at ``start_step`` to the end of the ladder.

        Each step adds a Brownian increment ``eta_j ~ N(0, h_j I)`` to the
        tempered mean. The increment is stored on the path as ``step_eps`` (with
        ``step_noise_var = h_j``): it is rung-independent -- ``score_scale``
        only moves the mean -- which is the base draw pCN refreshes.
        ``step_eps_override`` (one ``(B, N, 3)`` tensor per suffix step)
        replaces the fresh draws, so a pCN proposal replays refreshed noise
        through the same integrator.
        """
        del batch_size, noise_scale
        sigmas = self._sigmas()
        n_trans = len(sigmas) - 1
        if step_eps_override is not None and len(step_eps_override) != n_trans - start_step:
            raise ValueError(
                f"step_eps_override has {len(step_eps_override)} steps; the suffix "
                f"from step {start_step} has {n_trans - start_step}",
            )
        gamma_b = _broadcast_tempering_scale(
            score_scale, batch=int(x_k.shape[0]), ref=x_k,
        )
        sigma_max, sigma_min = self.tempering_window()

        traj = [x_k]
        linear_list: list[torch.Tensor] = []
        quadratic_list: list[torch.Tensor] = []
        eps_quadratic_list: list[torch.Tensor] = []
        eps_list: list[torch.Tensor] = []
        shell_list: list[torch.Tensor] = []
        virial_list: list[torch.Tensor] = []
        dir_list: list[torch.Tensor] = []
        noise_var_list: list[float] = []
        sigma_out = [sigmas[start_step]]
        x = x_k
        for offset, j in enumerate(range(start_step, n_trans)):
            sigma_j = float(sigmas[j])
            sigma_jp1 = float(sigmas[j + 1])
            if sigma_j <= sigma_jp1 + 1e-12:
                h = 1e-12
            else:
                h = sigma_j * sigma_j - sigma_jp1 * sigma_jp1
            s = score_from_denoiser(self._core, x, sigma_j)
            c = tempering_gate_value(
                sigma_j,
                gate=self._tempering_gate,
                sigma_max=sigma_max,
                sigma_min=sigma_min,
                power=self._schedule_power,
            )
            if self._tempering_direction == "bandpass":
                # D(x, sigma_j) - D(x, sigma_{j+1}) at fixed input; the final
                # step and gated-off steps stay untilted.
                if c > 0.0 and sigma_jp1 > 0.0:
                    lower = x + sigma_jp1 * sigma_jp1 * score_from_denoiser(
                        self._core, x, sigma_jp1,
                    )
                    d = c * ((x + sigma_j * sigma_j * s) - lower)
                else:
                    d = torch.zeros_like(x)
            else:
                d = c * h * s
            mu_base = x + h * s
            gamma = _scale_for_coords(gamma_b, x)
            mu_gamma = mu_base + (gamma - 1.0) * d
            if step_eps_override is None:
                eta = math.sqrt(max(h, 0.0)) * torch.randn_like(x)
            else:
                eta = step_eps_override[offset].to(device=x.device, dtype=x.dtype)
                if eta.shape != x.shape:
                    raise ValueError(
                        f"step_eps_override[{offset}] has shape {tuple(eta.shape)}; "
                        f"expected {tuple(x.shape)}",
                    )
            x_next = mu_gamma + eta
            r = x_next - mu_base
            h_safe = max(h, 1e-12)
            linear_list.append(((r * d).sum(dim=(-2, -1)) / h_safe).detach())
            quadratic_list.append(((d * d).sum(dim=(-2, -1)) / h_safe).detach())
            eps_quadratic_list.append(((r * r).sum(dim=(-2, -1)) / h_safe).detach())
            eps_list.append(eta.detach())
            # Thermometer statistics: ungated tilt quadratic and -(x - xbar) . s.
            shell_list.append((h * (s * s).sum(dim=(-2, -1))).detach())
            centred = x - x.mean(dim=-2, keepdim=True)
            virial_list.append((-(centred * s).sum(dim=(-2, -1))).detach())
            if self._record_tilt_direction:
                dir_list.append(d.detach())
            noise_var_list.append(max(h, 0.0))
            x = x_next
            traj.append(x)
            sigma_out.append(sigma_jp1)

        trajectory = torch.stack(traj, dim=0)
        if eps_list:
            step_eps = torch.stack(eps_list, dim=0)
        else:
            step_eps = x_k.new_zeros((0, *x_k.shape))
        step_noise_var = torch.tensor(
            noise_var_list, dtype=torch.float64, device=trajectory.device,
        )
        step_score_linear = stack_step_stat(linear_list, trajectory)
        step_score_quadratic = stack_step_stat(quadratic_list, trajectory)
        step_eps_quadratic = stack_step_stat(eps_quadratic_list, trajectory)
        # Every coordinate slot gets its own increment here -- ``z`` above is a
        # bare ``randn_like`` with no atom mask -- so the stochastically driven
        # dimension per walker is the full coordinate count, not ``3 * n_real``.
        # Masking this without also masking ``z`` would break the E-vs-D
        # consistency the joint weight ``D log c + (c^-2 - 1) E / 2`` relies on.
        step_noise_dof = torch.full_like(
            step_eps_quadratic,
            float(int(x_k.shape[-2]) * int(x_k.shape[-1])),
        )
        step_shell_quadratic = None
        step_virial = None
        if shell_list:
            step_shell_quadratic = stack_step_stat(shell_list, trajectory)
            step_virial = stack_step_stat(virial_list, trajectory)
        step_tilt_dir = None
        step_tilt_shift = None
        step_noise_scale = None
        if self._record_tilt_direction and dir_list:
            step_tilt_dir = torch.stack(dir_list, dim=0)
            # This kernel tempers at fixed variance: shift = gamma - 1, c = 1.
            shift_b = (gamma_b.to(dtype=torch.float64) - 1.0).detach()
            step_tilt_shift = stack_step_stat([shift_b] * len(dir_list), trajectory)
            step_noise_scale = torch.ones_like(step_tilt_shift)
        return TPSPath(
            trajectory=trajectory,
            sigmas=torch.tensor(sigma_out, dtype=torch.float32, device=trajectory.device),
            step_eps=step_eps,
            step_noise_var=step_noise_var,
            # No SE(3) augmentation is applied between steps.
            step_aug_identity=True,
            step_score_linear=step_score_linear,
            step_score_quadratic=step_score_quadratic,
            step_eps_quadratic=step_eps_quadratic,
            step_noise_dof=step_noise_dof,
            step_tilt_dir=step_tilt_dir,
            step_tilt_shift=step_tilt_shift,
            step_noise_scale=step_noise_scale,
            step_shell_quadratic=step_shell_quadratic,
            step_virial=step_virial,
        )

    def score_tempering_log_weight(self, path: TPSPath, score_scale: float) -> float:
        return score_tempering_log_weight_from_stats(
            path.step_score_linear,
            path.step_score_quadratic,
            score_scale,
        )

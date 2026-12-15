"""Boltz-2 native EDM Heun kernel for architecture-agnostic TPS.

Guided stochastic-Heun propagation follows the controlled-SMC contract: the
Heun map itself is unchanged, while ``guide_fn`` supplies a mean shift of the
stored Brownian increment ``dW``.  The exact latent proposal ratio
``log p(dW) / q_u(dW)`` is recorded in ``guide_log_rn``; no coordinate-space
Heun Jacobian is required.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import torch

from tps_cofolding.backends.base import path_from_segment as path_from_boltz_segment
from tps_cofolding.backends.boltz.reverse_sde_sampler import tempering_gate_value
from tps_cofolding.backends.boltz.stochastic_heun import (
    STOCHASTIC_HEUN_SOLVERS,
    TILT_PLACEMENT_INNOVATION,
    reverse_sde_heun_innovation_step,
    reverse_sde_sigma_increment,
    reverse_sde_step_variance,
    step_thermometer_stats,
)
from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.physics.tilt import as_scale_tensor, drift_shift_scale, log_rn_increment

if TYPE_CHECKING:
    from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore

__all__ = ["BoltzHeunKernel", "path_from_boltz_segment"]


def _stat_payload(value: torch.Tensor | float) -> float | torch.Tensor:
    if not isinstance(value, torch.Tensor):
        return float(value)
    flat = value.detach().reshape(-1)
    if int(flat.numel()) == 1:
        return flat.reshape(1)
    return flat


def _masked(t: torch.Tensor, mask_3: torch.Tensor) -> torch.Tensor:
    return t * mask_3


class BoltzHeunKernel:
    """TPS forward kernel wrapping Boltz-2's stochastic-Heun sampler."""

    def __init__(
        self,
        core: BoltzSamplerCore,
        *,
        n_steps: int | None = None,
        schedule_power: float = 2.0,
    ) -> None:
        self._core = core
        self._n_steps_override = n_steps
        self._schedule_power = float(schedule_power)

    @property
    def core(self) -> BoltzSamplerCore:
        return self._core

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

    @property
    def initial_sigma(self) -> float:
        """Prior width of ``x_0`` from the first schedule node."""
        self._ensure_schedule()
        return float(self._core._schedule[0].sigma_tm)

    def _ensure_schedule(self) -> None:
        """Make the core's schedule agree with :attr:`n_steps`.

        Rebuilding only when the schedule is absent is not enough. The live
        builder constructs the Boltz session first, and that session already
        calls ``core.build_schedule(system.diffusion_steps)``, so by the time an
        explicit ``n_steps`` override arrives the schedule exists at the
        campaign's length. ``n_steps`` would then report the override while the
        walk indexed a longer schedule and stopped partway down it, ending the
        path at a mid-schedule sigma -- a half-denoised structure, with nothing
        in the output to show for it.

        A coarser step count must mean a coarser discretization of the whole
        sigma range, not a prefix of a finer one.
        """
        schedule = self._core._schedule
        if schedule is None:
            self._core.build_schedule(
                self.n_steps if self._n_steps_override is not None else None,
            )
            return
        if (
            self._n_steps_override is not None
            and len(schedule) != int(self._n_steps_override)
        ):
            self._core.build_schedule(int(self._n_steps_override))

    def generate_path(
        self,
        *,
        batch_size: int = 1,
        score_scale: float | torch.Tensor = 1.0,
        noise_scale: float | torch.Tensor = 1.0,
        guide_fn=None,
    ) -> TPSPath:
        """Full Boltz-2 denoising path from the Gaussian prior."""
        self._ensure_schedule()
        init = self._core.sample_initial_noise(batch_size=int(batch_size))
        return self.generate_suffix(
            init,
            start_step=0,
            score_scale=score_scale,
            noise_scale=noise_scale,
            guide_fn=guide_fn,
        )

    def score_tempering_log_weight(self, path: TPSPath, score_scale: float) -> float:
        return path.score_tempering_log_weight(score_scale)

    def prefix_velocity(self, path: TPSPath, k: int) -> torch.Tensor | None:
        """Velocity of step ``k-1`` for an Algorithm 18 suffix starting at ``k``."""
        from tps_cofolding.backends.af3.segment import af3_prefix_velocity
        from tps_cofolding.backends.af3.params import AF3_SOLVERS

        if getattr(self._core, "sampling_solver", None) not in AF3_SOLVERS:
            return None
        self._ensure_schedule()
        return af3_prefix_velocity(self._core, path, int(k))

    def _guided_segment(
        self,
        atom_coords: torch.Tensor,
        start_step: int,
        end_step: int,
        *,
        noise_scale: float | torch.Tensor,
        score_scale: float | torch.Tensor,
        guide_fn: Callable[[torch.Tensor, int], torch.Tensor],
        eps_overrides: Sequence[torch.Tensor | None] | None,
    ) -> tuple[
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor],
        list[dict[str, Any]],
    ]:
        """Controlled latent-noise stochastic Heun with one unchanged map ``F0``.

        ``guide_fn(x, step)`` returns the mean ``u`` of the *actual* Brownian
        increment.  We draw ``dW ~ N(u, c^2 q I)`` and use that same realised
        increment in both predictor and corrector.  Statistics used by score /
        noise tempering are computed from the centered increment ``dW-u``.

        When ``eps_overrides`` is supplied, each override is a standardized
        base draw ``N(0, q_k)``.  The kernel applies rung ``c`` and the guide
        mean ``u`` downstream; stored ``step_eps`` remains guide-free and
        rung-independent.
        """
        core = self._core
        if core.sampling_solver not in STOCHASTIC_HEUN_SOLVERS:
            raise ValueError(
                "controlled latent guidance requires stochastic_heun; "
                f"got sampling_solver={core.sampling_solver!r}",
            )
        n_steps = int(end_step) - int(start_step)
        if n_steps < 0:
            raise ValueError(f"end_step {end_step} < start_step {start_step}")
        if eps_overrides is not None and len(eps_overrides) != n_steps:
            raise ValueError(
                f"eps_overrides length {len(eps_overrides)} != segment length {n_steps}",
            )

        traj: list[torch.Tensor] = [atom_coords]
        eps_list: list[torch.Tensor] = []
        meta_list: list[dict[str, Any]] = []
        x_in = atom_coords

        for local_idx, step_idx in enumerate(range(int(start_step), int(end_step))):
            sch = core.schedule[step_idx]
            batch = int(x_in.shape[0])
            x, center_mean = core._center_and_com(x_in)
            mask, mask_3 = core._step_mask(batch, x.device, x.dtype)
            sigma_k = float(sch.sigma_tm)
            sigma_kp1 = float(sch.sigma_t)

            try:
                q_base = reverse_sde_step_variance(sigma_k, sigma_kp1)
                h_sigma = reverse_sde_sigma_increment(sigma_k, sigma_kp1)
            except ValueError:
                denoised = core._call_denoiser(
                    x, max(sigma_k, sigma_kp1, 1e-6), batch_size=batch,
                )
                zero = torch.zeros_like(x)
                meta_list.append(
                    {
                        "sigma_tm": sigma_k,
                        "sigma_t": sigma_kp1,
                        "t_hat": sigma_k,
                        "noise_var": 0.0,
                        "step_scale": 1.0,
                        "center_mean": center_mean,
                        "log_w_k": 0.0,
                        "noise_scale": noise_scale,
                        "score_scale": score_scale,
                        "score_linear": 0.0,
                        "score_quadratic": 0.0,
                        "eps_quadratic": 0.0,
                        "noise_dof": 0.0,
                        "guide_log_rn": torch.zeros(
                            batch, dtype=torch.float64, device=x.device,
                        ),
                        "sampling_solver": str(core.sampling_solver),
                    }
                )
                x_in = denoised
                traj.append(x_in)
                eps_list.append(zero)
                continue

            sigma_max = float(core.schedule[0].sigma_tm)
            sigma_min = float(core.schedule[-1].sigma_t)
            c_gate = tempering_gate_value(
                sigma_k,
                gate=core.tempering_gate,
                sigma_max=sigma_max,
                sigma_min=sigma_min,
                power=float(self._schedule_power),
            )
            denoised_0, tilt_direction = core._denoise_with_tilt_direction(
                x, sigma_k, sigma_kp1, c_gate=float(c_gate), mask_3=mask_3,
            )
            if tilt_direction is not None and core.tilt_placement != TILT_PLACEMENT_INNOVATION:
                raise ValueError(
                    "a band-pass tilt needs tilt_placement=innovation: the legacy "
                    "corrector placement has no exact weight for it",
                )

            u = guide_fn(x, step_idx)
            u = _masked(u.detach().to(dtype=x.dtype, device=x.device), mask_3)
            if u.shape != x.shape:
                raise ValueError(
                    f"guide mean shape {tuple(u.shape)} != state shape {tuple(x.shape)}",
                )

            c = as_scale_tensor(noise_scale, batch=batch, like=x)
            if bool((c <= 0).any()):
                raise ValueError("noise_scale must be strictly positive")
            c3 = c.view(batch, 1, 1)
            q_eff = (c * c) * float(q_base)

            override = None if eps_overrides is None else eps_overrides[local_idx]
            z = None
            if override is not None:
                base_draw = _masked(
                    override.detach().to(dtype=x.dtype, device=x.device), mask_3,
                )
                if base_draw.shape != x.shape:
                    raise ValueError(
                        f"base-draw eps override shape {tuple(base_draw.shape)} "
                        f"!= state shape {tuple(x.shape)}",
                    )
                z = base_draw / math.sqrt(float(q_base))
            use_euler = (
                sigma_kp1 <= 0.0
                or step_idx >= core.num_sampling_steps - 1
            )
            denoise = None
            if not use_euler:
                denoise = lambda state, sigma, _b=batch: core._call_denoiser(  # noqa: E731
                    state, sigma, batch_size=_b,
                )

            # One step function for guided and unguided propagation: the guide
            # and the rung tilt are both means of the same innovation.
            step = reverse_sde_heun_innovation_step(
                x,
                denoised_0,
                sigma_k,
                sigma_kp1,
                denoise=denoise,
                score_scale=score_scale,
                noise_scale=noise_scale,
                c_gate=float(c_gate),
                z=z,
                mask=mask,
                guide_mean=u,
                tilt_in_predictor=core.tilt_placement == TILT_PLACEMENT_INNOVATION,
                tilt_direction=tilt_direction,
            )
            from tps_cofolding.evaluation.tps.kernel import assert_standardized_base_draw

            base_draw = step.base_eps
            assert_standardized_base_draw(base_draw)
            x_next = step.x_next
            dW = c3 * base_draw + u
            linear = step.linear
            quadratic = step.quadratic
            eps_quadratic = step.eps_quadratic
            noise_dof = 3.0 * mask.sum(dim=-1).to(dtype=x.dtype)

            log_w_k: float | torch.Tensor = 0.0
            c64 = c.to(dtype=torch.float64)
            if not bool(torch.allclose(c64, torch.ones_like(c64))):
                e64 = eps_quadratic.to(dtype=torch.float64)
                d64 = noise_dof.to(dtype=torch.float64)
                log_w_k = _stat_payload(
                    d64 * torch.log(c64)
                    + 0.5 * (1.0 / (c64 * c64) - 1.0) * e64
                )

            guide_log_rn = log_rn_increment(u, dW, q_eff).to(dtype=torch.float64)
            tilt_meta: dict[str, Any] = {}
            if core.record_tilt_direction:
                tilt_meta = {
                    "tilt_dir": step.d_k.detach(),
                    "tilt_shift": drift_shift_scale(
                        score_scale=as_scale_tensor(
                            score_scale, batch=batch, like=linear,
                        ),
                        noise_scale=c.to(dtype=linear.dtype),
                    ).detach(),
                }
            shell_quadratic, virial = step_thermometer_stats(
                x, denoised_0, sigma_k, sigma_kp1, mask=mask,
            )
            meta_list.append(
                {
                    **tilt_meta,
                    "shell_quadratic": _stat_payload(shell_quadratic),
                    "virial": _stat_payload(virial),
                    "sigma_tm": sigma_k,
                    "sigma_t": sigma_kp1,
                    "t_hat": sigma_k,
                    "noise_var": float(q_base),
                    "step_scale": 1.0,
                    "center_mean": center_mean,
                    "log_w_k": log_w_k,
                    "noise_scale": noise_scale,
                    "score_scale": score_scale,
                    "score_linear": _stat_payload(linear),
                    "score_quadratic": _stat_payload(quadratic),
                    "eps_quadratic": _stat_payload(eps_quadratic),
                    "noise_dof": _stat_payload(noise_dof),
                    "guide_log_rn": guide_log_rn,
                    "guide_noise_mean": u.detach(),
                    "sampling_solver": str(core.sampling_solver),
                    "tilt_placement": core.tilt_placement,
                }
            )
            x_in = x_next
            traj.append(x_in)
            eps_list.append(base_draw.detach())

        # Stochastic-Heun uses an implicit identity SE(3) augmentation.
        return traj, eps_list, [], [], meta_list

    def generate_segment(
        self,
        atom_coords: torch.Tensor,
        start_step: int,
        end_step: int,
        *,
        noise_scale: float | torch.Tensor = 1.0,
        score_scale: float | torch.Tensor = 1.0,
        schedule_power: float | None = None,
        guide_fn: Callable[[torch.Tensor, int], torch.Tensor] | None = None,
        eps_overrides: Sequence[torch.Tensor | None] | None = None,
        aug_overrides: Sequence[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
        prefix_velocity: torch.Tensor | None = None,
    ):
        """Segment API used by cSMC; guided calls use controlled latent noise."""
        self._ensure_schedule()
        if guide_fn is None:
            extra: dict[str, Any] = {}
            if aug_overrides is not None:
                extra["aug_overrides"] = aug_overrides
            if prefix_velocity is not None:
                extra["prefix_velocity"] = prefix_velocity
            return self._core.generate_segment(
                atom_coords,
                int(start_step),
                int(end_step),
                noise_scale=noise_scale,
                score_scale=score_scale,
                schedule_power=(
                    self._schedule_power if schedule_power is None else float(schedule_power)
                ),
                eps_overrides=eps_overrides,
                **extra,
            )
        if aug_overrides is not None or prefix_velocity is not None:
            raise ValueError("guided segments take no augmentation replay or prefix velocity")
        if schedule_power is not None and not math.isclose(
            float(schedule_power), self._schedule_power,
        ):
            raise ValueError(
                "guided BoltzHeunKernel uses its configured schedule_power; "
                f"got override {schedule_power} != {self._schedule_power}",
            )
        return self._guided_segment(
            atom_coords,
            int(start_step),
            int(end_step),
            noise_scale=noise_scale,
            score_scale=score_scale,
            guide_fn=guide_fn,
            eps_overrides=eps_overrides,
        )

    def generate_suffix(
        self,
        x_k: torch.Tensor,
        start_step: int,
        *,
        batch_size: int | None = None,
        noise_scale: float | torch.Tensor = 1.0,
        score_scale: float | torch.Tensor = 1.0,
        guide_fn=None,
        step_eps_override: Sequence[torch.Tensor] | None = None,
        step_aug_override: Sequence[
            tuple[torch.Tensor, torch.Tensor]
            | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            | None
        ] | None = None,
        prefix_velocity: torch.Tensor | None = None,
    ) -> TPSPath:
        """Forward-integrate from ``start_step`` with fresh or replayed noise.

        ``step_aug_override`` replays stored SE(3) augmentations and
        ``prefix_velocity`` seeds the ``prefix_velocity`` tilt direction; both
        are Algorithm 18 inputs (see :meth:`prefix_velocity`).
        """
        del batch_size
        self._ensure_schedule()
        L = self.n_steps
        if start_step < 0 or start_step > L:
            raise ValueError(f"start_step={start_step} out of range [0, {L}]")
        traj_frames, eps_list, r_list, t_list, meta_list = self.generate_segment(
            x_k,
            start_step,
            L,
            noise_scale=noise_scale,
            score_scale=score_scale,
            guide_fn=guide_fn,
            eps_overrides=(list(step_eps_override) if step_eps_override is not None else None),
            aug_overrides=(list(step_aug_override) if step_aug_override is not None else None),
            prefix_velocity=prefix_velocity,
        )
        solver = getattr(self._core, "sampling_solver", None)
        aug_identity = solver in STOCHASTIC_HEUN_SOLVERS
        return path_from_boltz_segment(
            traj_frames,
            meta_list,
            self._core._schedule,
            start_step,
            eps_list=eps_list if eps_list else None,
            rot_list=r_list if r_list else None,
            trans_list=t_list if t_list else None,
            aug_identity=aug_identity,
        )

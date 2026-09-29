"""VE reverse-SDE Euler–Maruyama kernel for score tempering (Gaussian transitions)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

from tps_cofolding.physics.tilt import drift_shift_scale

__all__ = [
    "BoltzReverseSDECore",
    "ScoreTemperingStepStats",
    "build_effective_sigmas",
    "resolve_tempering_window",
    "sigmas_from_meta",
    "tempering_schedule_c",
    "validate_tempering_bound",
    "score_tempering_log_weight_from_stats",
]


@dataclass(frozen=True)
class ScoreTemperingStepStats:
    """Per-step sufficient statistics for rescorable score-tempering weights.

    ``linear`` / ``quadratic`` are the drift channel ``(L_k, Q_k)``;
    ``eps_quadratic`` / ``noise_dof`` are the variance channel ``(E_k, D_k)``
    that :func:`~tps_cofolding.physics.tilt.joint_tempering_log_weight_from_stats`
    needs to rescore a path at ``noise_scale != 1``.
    """

    linear: torch.Tensor
    quadratic: torch.Tensor
    h_k: float
    eps_quadratic: torch.Tensor
    noise_dof: torch.Tensor


def _dedupe_strict_decrease(values: list[float]) -> list[float]:
    out: list[float] = []
    for v in values:
        f = float(v)
        if not out:
            out.append(f)
        elif f < out[-1] - 1e-12:
            out.append(f)
    return out


def build_effective_sigmas(
    schedule: list[Any],
    *,
    sigma_min_stop: float | None,
) -> list[float]:
    """Build a strictly decreasing sigma ladder, truncated at ``sigma_min_stop``."""
    if not schedule:
        raise ValueError("schedule must be non-empty")
    raw = [float(schedule[0].sigma_tm)] + [float(step.sigma_t) for step in schedule]
    if sigma_min_stop is None:
        return _dedupe_strict_decrease(raw)
    stop = float(sigma_min_stop)
    stochastic = [s for s in raw if s > stop + 1e-12]
    return _dedupe_strict_decrease(stochastic + [stop])


def sigmas_from_meta(
    initial_sigma: float,
    meta_list: list[dict[str, Any]],
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Build a sigma ladder aligned with one segment's ``meta_list``."""
    values = [float(initial_sigma)]
    for meta in meta_list:
        values.append(float(meta.get("sigma_t", 0.0)))
    return torch.tensor(values, dtype=torch.float32, device=device)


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


GATE_LEGACY_RAMP = "legacy_ramp"
GATE_BAND = "band"
TEMPERING_GATE_KINDS = frozenset({GATE_LEGACY_RAMP, GATE_BAND})


@dataclass(frozen=True)
class TemperingGate:
    """Where along the noise schedule a rung applies its tilt.

    ``legacy_ramp`` is :func:`tempering_schedule_c`: 0 at the top of the ramp
    window, 1 at the bottom, so the tilt is strongest at the lowest noise.

    ``band`` is 1 for ``sigma_off_below <= sigma <= sigma_off_above`` and
    exactly 0 outside. A mode's temperature is set while ``sigma^2`` is
    comparable to its variance, so a floor heats modes softer than
    ``sigma_off_below`` and leaves stiffer ones, covalent geometry among them,
    at the base temperature. ``taper_log_width`` replaces each hard edge by a
    smoothstep over that many units of ``ln sigma`` inside the band.

    The gate depends on ``sigma`` alone, so it never affects the exactness of
    the path weights.

    Parameters
    ----------
    kind :
        ``"legacy_ramp"`` or ``"band"``.
    sigma_off_below, sigma_off_above :
        Band edges in sigma units; ``None`` means no limit on that side.
    taper_log_width :
        Smoothstep width in ``ln sigma``; 0 gives hard edges.
    """

    kind: str = GATE_LEGACY_RAMP
    sigma_off_below: float | None = None
    sigma_off_above: float | None = None
    taper_log_width: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in TEMPERING_GATE_KINDS:
            raise ValueError(
                f"tempering gate kind must be one of {sorted(TEMPERING_GATE_KINDS)}; "
                f"got {self.kind!r}",
            )
        lo, hi = self.sigma_off_below, self.sigma_off_above
        width = float(self.taper_log_width)
        if self.kind == GATE_LEGACY_RAMP:
            if lo is not None or hi is not None or width != 0.0:
                raise ValueError(
                    "a legacy_ramp gate takes no band edges; its window is "
                    "adjoint_sde.sigma_max / tempering_sigma_min",
                )
            return
        if lo is not None and (not math.isfinite(float(lo)) or float(lo) < 0.0):
            raise ValueError(f"sigma_off_below must be finite and >= 0; got {lo!r}")
        if hi is not None and (not math.isfinite(float(hi)) or float(hi) <= 0.0):
            raise ValueError(f"sigma_off_above must be finite and positive; got {hi!r}")
        if lo is not None and hi is not None and float(hi) <= float(lo):
            raise ValueError(
                f"sigma_off_above ({hi}) must exceed sigma_off_below ({lo})",
            )
        if not math.isfinite(width) or width < 0.0:
            raise ValueError(f"taper_log_width must be finite and >= 0; got {width!r}")

    def value(self, sigma: float) -> float:
        """Gate at ``sigma`` for a ``band`` gate, in ``[0, 1]``."""
        if self.kind != GATE_BAND:
            raise ValueError(
                "a legacy_ramp gate needs the ramp window; use tempering_gate_value",
            )
        s = float(sigma)
        lo = 0.0 if self.sigma_off_below is None else float(self.sigma_off_below)
        hi = math.inf if self.sigma_off_above is None else float(self.sigma_off_above)
        if s < lo or s > hi:
            return 0.0
        width = float(self.taper_log_width)
        if width <= 0.0 or s <= 0.0:
            return 1.0
        gate = 1.0
        if lo > 0.0:
            gate *= _smoothstep((math.log(s) - math.log(lo)) / width)
        if math.isfinite(hi):
            gate *= _smoothstep((math.log(hi) - math.log(s)) / width)
        return gate

    def canonical_dict(self) -> dict[str, Any]:
        """JSON record for manifests and checkpoint compatibility."""
        return {
            "kind": self.kind,
            "sigma_off_below": (
                None if self.sigma_off_below is None else float(self.sigma_off_below)
            ),
            "sigma_off_above": (
                None if self.sigma_off_above is None else float(self.sigma_off_above)
            ),
            "taper_log_width": float(self.taper_log_width),
        }


def _smoothstep(t: float) -> float:
    x = min(1.0, max(0.0, float(t)))
    return x * x * (3.0 - 2.0 * x)


def tempering_gate_value(
    sigma: float,
    *,
    gate: TemperingGate | None,
    sigma_max: float,
    sigma_min: float,
    power: float,
) -> float:
    """Gate at ``sigma``: the configured band, else the legacy ramp."""
    if gate is not None and gate.kind == GATE_BAND:
        return gate.value(sigma)
    return tempering_schedule_c(
        sigma, sigma_max=sigma_max, sigma_min=sigma_min, power=power,
    )


def validate_tempering_bound(name: str, value: float | None) -> float | None:
    """Reject a ramp bound that is not a usable sigma. ``None`` means "native"."""
    if value is None:
        return None
    if not math.isfinite(float(value)) or float(value) <= 0.0:
        raise ValueError(
            f"{name} must be finite and positive; got {value!r}. The ramp bound "
            "is a sigma, and sigma is strictly positive on a VE schedule; use "
            "None to keep the native bound.",
        )
    return float(value)


def resolve_tempering_window(
    native_sigma_max: float,
    native_sigma_min: float,
    *,
    sigma_tempering_max: float | None = None,
    sigma_tempering_min: float | None = None,
) -> tuple[float, float]:
    """Clamp a configured ramp window into the schedule the sampler will walk.

    :func:`tempering_schedule_c` interpolates ``c`` from 0 at ``sigma_max`` to 1
    at ``sigma_min``, so the pair fixes both where tempering switches on and
    where it reaches full strength. The two overrides do different jobs and one
    is not a substitute for the other:

    ``sigma_tempering_max`` (ceiling)
        Below the schedule top, every sigma above it gets ``c = 0`` exactly.
        This is the high-noise safety lever. It *lowers* average ``c``.
    ``sigma_tempering_min`` (floor)
        Above the schedule bottom, every sigma below it gets ``c = 1`` exactly,
        so full tempering starts earlier along the trajectory. This *raises*
        average ``c`` without forcing a shallow ``power``, which is what lets a
        long-sigma-range backend temper the bulk of its path while still rolling
        off steeply where ``h`` is enormous.

    Neither override may widen the window past the native schedule: extrapolating
    the ramp outside the sigmas actually visited would put ``c`` off the ``[0, 1]``
    interpolation entirely.

    Parameters
    ----------
    native_sigma_max, native_sigma_min :
        Top and bottom of the sampler's own effective sigma ladder.
    sigma_tempering_max, sigma_tempering_min :
        Optional overrides, in sigma units. ``None`` keeps the native bound.

    Returns
    -------
    tuple of float
        ``(sigma_max, sigma_min)`` to hand to :func:`tempering_schedule_c`.

    Raises
    ------
    ValueError
        If an override is non-finite or non-positive, or if the resolved window
        collapses (``sigma_max <= sigma_min``).
    """
    top = float(native_sigma_max)
    bottom = float(native_sigma_min)
    ceiling = validate_tempering_bound("sigma_tempering_max", sigma_tempering_max)
    floor = validate_tempering_bound("sigma_tempering_min", sigma_tempering_min)
    if ceiling is not None:
        top = min(top, ceiling)
    if floor is not None:
        bottom = max(bottom, floor)
    if top <= bottom:
        raise ValueError(
            f"tempering window collapsed: sigma_max={top} <= sigma_min={bottom} "
            f"(native [{native_sigma_min}, {native_sigma_max}], overrides "
            f"max={sigma_tempering_max!r} min={sigma_tempering_min!r}). The ramp "
            "needs a non-empty sigma range to interpolate c over.",
        )
    return top, bottom


def score_tempering_log_weight_from_stats(
    linear: torch.Tensor | None,
    quadratic: torch.Tensor | None,
    score_scale: float,
) -> float:
    """Evaluate ``log W_gamma = sum_k [-(gamma-1)L_k + 0.5(gamma-1)^2 Q_k]``.

    Delegates to :func:`tps_cofolding.physics.tilt.score_tempering_log_weight_from_stats`
    (unified drift-tilt RN primitive).
    """
    from tps_cofolding.physics.tilt import (
        score_tempering_log_weight_from_stats as _from_tilt,
    )

    return _from_tilt(linear, quadratic, score_scale)


class BoltzReverseSDECore:
    """Reverse-SDE segment generator using a Boltz denoiser (score before noise)."""

    def __init__(
        self,
        boltz_core: Any,
        *,
        n_steps: int | None = None,
        schedule_power: float = 2.0,
        sigma_min_stop: float | None = None,
        sigma_tempering_max: float | None = None,
        sigma_tempering_min: float | None = None,
    ) -> None:
        self._core = boltz_core
        self._n_steps_override = n_steps
        self._schedule_power = float(schedule_power)
        self._sigma_min_stop = sigma_min_stop
        self._sigma_tempering_max = sigma_tempering_max
        self._sigma_tempering_min = sigma_tempering_min
        self._tempering_gate: TemperingGate | None = None
        self._effective_sigmas: list[float] | None = None

    @property
    def device(self) -> torch.device:
        return self._core.diffusion.device

    def _ensure_schedule(self) -> None:
        # An explicit override has to rebuild a schedule that already exists,
        # not just fill in an absent one. Boltz sessions call
        # ``core.build_schedule(system.diffusion_steps)`` at construction, so by
        # the time the override arrives the schedule is already the campaign's
        # length, and walking a shorter count down it would end the path at a
        # mid-schedule sigma rather than re-discretizing the whole range.
        schedule = self._core._schedule
        if schedule is None:
            self._core.build_schedule(self._n_steps_override)
            self._effective_sigmas = None
        elif (
            self._n_steps_override is not None
            and len(schedule) != int(self._n_steps_override)
        ):
            self._core.build_schedule(int(self._n_steps_override))
            self._effective_sigmas = None
        if self._effective_sigmas is None:
            self._effective_sigmas = build_effective_sigmas(
                self._core.schedule,
                sigma_min_stop=self._sigma_min_stop,
            )

    @property
    def effective_sigmas(self) -> list[float]:
        self._ensure_schedule()
        assert self._effective_sigmas is not None
        return self._effective_sigmas

    @property
    def n_steps(self) -> int:
        """Total transitions in a full path (stochastic + optional terminal denoise)."""
        eff = self.effective_sigmas
        if not eff:
            return 0
        n_stoch = max(0, len(eff) - 1)
        if float(eff[-1]) > 0.0:
            return n_stoch + 1
        return n_stoch

    def _tempering_sigma_max(self) -> float:
        return self._schedule_sigmas()[0]

    def _schedule_sigmas(self) -> tuple[float, float]:
        eff = self.effective_sigmas
        return resolve_tempering_window(
            float(eff[0]),
            float(eff[-1]),
            sigma_tempering_max=self._sigma_tempering_max,
            sigma_tempering_min=self._sigma_tempering_min,
        )

    def sample_initial_noise(self) -> torch.Tensor:
        self._ensure_schedule()
        return self._core.sample_initial_noise()

    def _masked_center(self, atom_coords: torch.Tensor) -> torch.Tensor:
        return self._core._masked_center(atom_coords)

    def _score_at(
        self,
        x_k: torch.Tensor,
        sigma_k: float,
    ) -> torch.Tensor:
        # Prefer DenoiserScoreProvider when the core exposes call_denoiser
        # (OF3p / Protenix / wrappers); fall back to Boltz _call_denoiser.
        from tps_cofolding.backends.score_provider import score_from_denoiser

        if hasattr(self._core, "call_denoiser"):
            return score_from_denoiser(self._core, x_k, float(sigma_k))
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
        eps_quadratic = (r_k * r_k).sum(dim=(-2, -1)) / h
        # ``generate_segment`` draws an unmasked ``randn_like``, so every
        # coordinate slot is stochastically driven and the per-walker dimension
        # is the full coordinate count. This deliberately differs from the
        # stochastic-Heun core, which masks ``dW`` and therefore uses
        # ``3 * mask.sum()``; masking one without the other would desynchronize
        # ``E_k`` from ``D_k``.
        dof = float(int(r_k.shape[-2]) * int(r_k.shape[-1]))
        return ScoreTemperingStepStats(
            linear=linear.detach(),
            quadratic=quadratic.detach(),
            h_k=h,
            eps_quadratic=eps_quadratic.detach(),
            noise_dof=torch.full_like(eps_quadratic, dof).detach(),
        )

    def _zero_stats(self, x: torch.Tensor) -> ScoreTemperingStepStats:
        """Stats for a step that injects no noise: every channel is exactly 0."""
        batch = int(x.shape[0])
        dev = x.device
        z = torch.zeros(batch, dtype=torch.float64, device=dev)
        return ScoreTemperingStepStats(
            linear=z,
            quadratic=z,
            h_k=0.0,
            eps_quadratic=z.clone(),
            noise_dof=z.clone(),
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
        list[torch.Tensor],
        list[torch.Tensor],
    ]:
        """Integrate effective-ladder transitions ``start_step .. end_step - 1``.

        Returns ``(frames, meta, linear, quadratic, eps_quadratic, noise_dof)``;
        the last two are the variance channel needed for MBAR rescoring.
        """
        self._ensure_schedule()
        eff = self.effective_sigmas
        sigma_tempering_max, sigma_min = self._schedule_sigmas()
        gamma = float(score_scale)
        n_trans = self.n_steps
        if start_step < 0 or start_step > n_trans:
            raise ValueError(f"start_step={start_step} out of range [0, {n_trans}]")
        if end_step < start_step or end_step > n_trans:
            raise ValueError(f"end_step={end_step} invalid for start_step={start_step}")

        traj = [atom_coords]
        meta_list: list[dict[str, Any]] = []
        linear_list: list[torch.Tensor] = []
        quadratic_list: list[torch.Tensor] = []
        eps_quadratic_list: list[torch.Tensor] = []
        noise_dof_list: list[torch.Tensor] = []
        x = atom_coords

        for trans_idx in range(start_step, end_step):
            if trans_idx < len(eff) - 1:
                sigma_k = float(eff[trans_idx])
                sigma_kp1 = float(eff[trans_idx + 1])
                if sigma_k <= sigma_kp1 + 1e-12:
                    raise ValueError(
                        f"reverse-SDE requires decreasing sigma; got {sigma_k} -> {sigma_kp1}",
                    )
                h_k = sigma_k * sigma_k - sigma_kp1 * sigma_kp1
                if h_k <= 0.0:
                    raise ValueError(f"non-positive variance increment h_k={h_k}")

                x = self._masked_center(x)
                s_k = self._score_at(x, sigma_k)
                c_k = tempering_gate_value(
                    sigma_k,
                    gate=self._tempering_gate,
                    sigma_max=sigma_tempering_max,
                    sigma_min=sigma_min,
                    power=self._schedule_power,
                )
                d_k = c_k * h_k * s_k
                mu_base = x + h_k * s_k
                # Fixed-variance member of the joint family (c = 1), so the
                # drift shift reduces to (gamma - 1) d_k.
                mu_gamma = mu_base + drift_shift_scale(
                    score_scale=gamma, noise_scale=1.0,
                ) * d_k
                z_k = torch.randn_like(x)
                x_next = mu_gamma + math.sqrt(h_k) * z_k
                r_k = x_next - mu_base
                stats = self._step_stats(r_k, d_k, h_k)
                linear_list.append(stats.linear)
                quadratic_list.append(stats.quadratic)
                eps_quadratic_list.append(stats.eps_quadratic)
                noise_dof_list.append(stats.noise_dof)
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
            elif trans_idx == len(eff) - 1 and sigma_min > 0.0:
                x = self._masked_center(x)
                denoised = self._core._call_denoiser(x, sigma_min, batch_size=x.shape[0])
                zero = self._zero_stats(x)
                linear_list.append(zero.linear)
                quadratic_list.append(zero.quadratic)
                eps_quadratic_list.append(zero.eps_quadratic)
                noise_dof_list.append(zero.noise_dof)
                traj.append(denoised)
                meta_list.append(
                    {
                        "sigma_tm": sigma_min,
                        "sigma_t": 0.0,
                        "h_k": 0.0,
                        "terminal_denoise": True,
                    },
                )
            else:
                break

        return (
            traj,
            meta_list,
            linear_list,
            quadratic_list,
            eps_quadratic_list,
            noise_dof_list,
        )

"""One step of Boltz-2 / AlphaFold 3 Algorithm 18 with score tempering on injected noise.

Paper: Eq. (2) [eq:main-step], Eq. (14) [eq:main-tempering], Eq. (15) [eq:main-path-weight];
SI Alg. S1 [alg:iid-sampling], SI Alg. S5 [alg:score-temper].

Step ``k`` takes ``x_k`` to ``x_{k+1}``:

1. centre on the real atoms and change frame, ``x = (x_k - centre) R_k + t_k``;
2. draw the base noise ``eps = tau_k z``, ``tau_k^2 = lambda^2 (t_hat_k^2 - sigma_k^2)``
   (zero on the deterministic tail);
3. on a tempered step the replica enters only the distribution of the noise,
   ``eps_rung = c eps + s d_k`` with ``s = c^2 gamma - 1`` and a direction ``d_k``
   that depends on the path prefix alone;
4. ``x_hat = x + eps_rung``, ``D = denoise(x_hat, t_hat_k)``, optionally align
   ``x_hat`` onto ``D``, then the Euler step
   ``x_{k+1} = x_hat + eta (sigma_{k+1} - t_hat_k) (x_hat - D) / t_hat_k``.

Because every replica pushes its noise through the same map, the path density
ratio between replicas is a product of Gaussian ratios over the noisy steps, and
the statistics recorded here (``L = r.d/tau^2``, ``Q = |d|^2/tau^2``,
``E = |r|^2/tau^2``, ``D = 3 n_real``) are all it needs; see
``enhanced/tempering/path_weight.py``. Non-tempered steps record zeros.

Two prefix-only directions:

``pre_noise_score``
    ``d_k = gate tau_k^2 (D(x, sigma_k) - x) / sigma_k^2``, one extra denoiser
    call per tempered step (the churn branch's original choice).
``prefix_velocity``
    ``d_k = gate tau_k^2 (u_{k-1} R_k)`` with ``u_{k-1} = (D_{k-1} - x_hat_{k-1}) / t_hat_{k-1}^2``
    from the previous step, carried into this step's frame. No extra call;
    ``d_0 = 0``.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import log, sqrt
from typing import Any, Callable

import torch

from tps_cofolding.diffusion.augmentation import centre_and_augment, weighted_rigid_align
from tps_cofolding.diffusion.params import AF3Params, StepSchedule
from tps_cofolding.enhanced.tempering.distribution import Scale, as_scale_tensor, drift_shift_scale

SAMPLING_SOLVER_AF3 = "af3"
TILT_DIRECTION_PREFIX_VELOCITY = "prefix_velocity"
TILT_DIRECTION_PRE_NOISE_SCORE = "pre_noise_score"
AF3_TILT_DIRECTIONS = frozenset({TILT_DIRECTION_PREFIX_VELOCITY, TILT_DIRECTION_PRE_NOISE_SCORE})

Denoise = Callable[[torch.Tensor, float], torch.Tensor]


def normalize_af3_direction(value: str | None) -> str:
    name = str(value or TILT_DIRECTION_PREFIX_VELOCITY).lower()
    if name not in AF3_TILT_DIRECTIONS:
        raise ValueError(
            f"tempering_direction {value!r} is not an Algorithm 18 direction; "
            f"expected one of {sorted(AF3_TILT_DIRECTIONS)}",
        )
    return name


def _stat_payload(value: torch.Tensor | float) -> float | torch.Tensor:
    """Keep a ``(B,)`` statistic on device; singleton batches stay ``(1,)``."""
    if not isinstance(value, torch.Tensor):
        return float(value)
    flat = value.detach().reshape(-1)
    if int(flat.numel()) == 1:
        return flat.reshape(1)
    return flat


@dataclass
class AF3StepResult:
    x_next: torch.Tensor
    base_eps: torch.Tensor
    denoised: torch.Tensor
    x_noisy: torch.Tensor
    velocity: torch.Tensor
    centre: torch.Tensor
    meta: dict[str, Any]


def af3_step(
    x_prev: torch.Tensor,
    sch: StepSchedule,
    *,
    params: AF3Params,
    denoise: Denoise,
    mask: torch.Tensor,
    mask_3: torch.Tensor,
    count: torch.Tensor,
    rotation: torch.Tensor,
    translation: torch.Tensor,
    base_eps: torch.Tensor | None = None,
    noise_scale: Scale = 1.0,
    score_scale: Scale = 1.0,
    gate: float = 1.0,
    direction: str = TILT_DIRECTION_PREFIX_VELOCITY,
    prev_velocity: torch.Tensor | None = None,
    need_direction: bool = True,
    record_tilt: bool = False,
    c_is_one_hint: bool | None = None,
    shift_is_zero_hint: bool | None = None,
) -> AF3StepResult:
    """Execute one Algorithm 18 step on ``x_prev`` (``[B, N_atom, 3]``).

    Paper: Eq. (2) [eq:main-step], Eq. (14) [eq:main-tempering], Eq. (15) [eq:main-path-weight];
    SI Alg. S1 [alg:iid-sampling], SI Alg. S5 [alg:score-temper].

    ``mask`` is ``[B, N_atom]`` and ``mask_3`` its ``[B, N_atom, 1]`` view; ``count`` is
    the ``[B, 1, 1]`` real-atom count. ``base_eps`` replays a stored draw. ``gate``
    is the tempering gate at ``sigma_k`` and scales the direction ``d_k``.
    """
    direction = normalize_af3_direction(direction)
    b = int(x_prev.shape[0])
    # Eq. (2): rigid SE(3) frame augmentation x = (x_j - x_bar_j) R_j + t_j  [B, N_atom, 3]
    x, centre = centre_and_augment(x_prev, rotation, translation, mask_3=mask_3, count=count)
    noise_var = float(sch.noise_var)

    if base_eps is None:
        if noise_var > 0.0:
            from tps_cofolding.diffusion.row_rng import fill_standard_normal

            z = torch.empty_like(x)
            fill_standard_normal(z)
            base_eps = sqrt(noise_var) * z
        else:
            base_eps = torch.zeros_like(x)
    elif base_eps.shape != x.shape:
        raise ValueError(f"eps shape {tuple(base_eps.shape)} != expected {tuple(x.shape)}")

    c_t = as_scale_tensor(noise_scale, batch=b, like=x)
    g_t = as_scale_tensor(score_scale, batch=b, like=x)
    per_row = isinstance(noise_scale, torch.Tensor) or isinstance(score_scale, torch.Tensor)
    # Scalar knobs keep float64 arithmetic for the shift and the weight, as the
    # churn branch did; per-row tensors go through the batch tensors.
    shift_scalar = None if per_row else float(drift_shift_scale(score_scale=float(score_scale), noise_scale=float(noise_scale)))
    shift_t = drift_shift_scale(score_scale=g_t, noise_scale=c_t) if per_row else torch.full((b,), shift_scalar, device=x.device, dtype=x.dtype)
    c_is_one = (
        bool(c_is_one_hint)
        if c_is_one_hint is not None
        else ((float(noise_scale) == 1.0) if not per_row else bool((c_t == 1.0).all()))
    )
    shift_is_zero = (
        bool(shift_is_zero_hint)
        if shift_is_zero_hint is not None
        else ((abs(shift_scalar) <= 1e-15) if shift_scalar is not None else bool((shift_t.abs() <= 1e-15).all()))
    )
    # A gated mean shift is still a Gaussian distribution with a prefix-only mean, so a
    # fractional gate keeps the weight exact at any noise scale: the recorded
    # direction is the gated one.
    # Every noisy step is a tempered step: its variance channel (E, D) is live
    # whatever the gate; the gate only scales the direction.
    tempered = noise_var > 0.0

    actual_eps = base_eps
    if tempered and not c_is_one:
        if isinstance(noise_scale, torch.Tensor):
            actual_eps = base_eps + (c_t.view(-1, 1, 1) - 1.0) * mask_3 * base_eps
        else:
            actual_eps = base_eps + (float(noise_scale) - 1.0) * mask_3 * base_eps

    d_k: torch.Tensor | None = None
    d_raw: torch.Tensor | None = None
    if tempered and (need_direction or not shift_is_zero or record_tilt):
        if direction == TILT_DIRECTION_PRE_NOISE_SCORE:
            sigma_tm = float(sch.sigma_tm)
            denoised_pre = denoise(x, sch.sigma_tm)
            sig_sq = max(sigma_tm * sigma_tm, 1e-12)
            d_raw = noise_var * (((denoised_pre - x) / sig_sq) * mask_3)
        elif prev_velocity is None:
            d_raw = torch.zeros_like(x)
        else:
            # Eq. (14): prefix-velocity direction d_j = nu_j (u_{j-1} R_j)  [B, N_atom, 3]
            d_raw = noise_var * torch.bmm(prev_velocity, rotation) * mask_3
        d_k = float(gate) * d_raw
        if not shift_is_zero and float(gate) > 0.0:
            # Eq. (14): eps_j = m_i d_j + c_i sqrt(nu_j) xi_j, m_i = c_i^2 gamma_i - 1  [B, N_atom, 3]
            if per_row:
                actual_eps = actual_eps + shift_t.view(-1, 1, 1) * d_k
            else:
                actual_eps = actual_eps + shift_scalar * d_k

    meta: dict[str, Any] = {
        "sigma_tm": sch.sigma_tm,
        "sigma_t": sch.sigma_t,
        "t_hat": sch.t_hat,
        "noise_var": noise_var,
        "step_scale": float(params.eta),
        "center_mean": centre,
        "sampling_solver": SAMPLING_SOLVER_AF3,
        "tempering_direction": direction,
        "gate_value": float(gate),
        "tempered": bool(tempered),
        "noise_scale": noise_scale if not isinstance(noise_scale, torch.Tensor) else noise_scale.detach(),
        "score_scale": score_scale if not isinstance(score_scale, torch.Tensor) else score_scale.detach(),
    }
    log_w_k: float | torch.Tensor = 0.0
    if tempered:
        h_safe = max(noise_var, 1e-12)
        r_k = actual_eps * mask_3
        eps_quadratic = (r_k * r_k).sum(dim=(-2, -1)) / h_safe
        noise_dof = 3.0 * mask.sum(dim=-1).to(dtype=r_k.dtype)
        if d_k is not None:
            linear = (r_k * d_k).sum(dim=(-2, -1)) / h_safe
            quadratic = (d_k * d_k).sum(dim=(-2, -1)) / h_safe
        else:
            linear = torch.zeros_like(eps_quadratic)
            quadratic = torch.zeros_like(eps_quadratic)
        if not c_is_one:
            if isinstance(noise_scale, torch.Tensor):
                log_w_k = _stat_payload(noise_dof * torch.log(c_t) + 0.5 * (1.0 / (c_t * c_t) - 1.0) * eps_quadratic)
            else:
                cf = float(noise_scale)
                log_w_k = _stat_payload(noise_dof * log(cf) + 0.5 * (1.0 / (cf * cf) - 1.0) * eps_quadratic)
        meta.update(
            score_linear=_stat_payload(linear),
            score_quadratic=_stat_payload(quadratic),
            eps_quadratic=_stat_payload(eps_quadratic),
            noise_dof=_stat_payload(noise_dof),
        )
        if record_tilt and d_k is not None:
            meta["tilt_dir"] = d_k.detach()
            meta["tilt_shift"] = shift_t.detach()
            meta["noise_scale"] = c_t.detach()
    else:
        meta.update(score_linear=0.0, score_quadratic=0.0, eps_quadratic=0.0, noise_dof=0.0)
    meta["log_w_k"] = log_w_k

    # Eq. (2): x_hat_j = x_aug + eps_j, D_theta(x_hat_j; t_hat_j), Kabsch Align, Euler step  [B, N_atom, 3]
    x_noisy = x + actual_eps
    t_hat = float(sch.t_hat)
    denoised = denoise(x_noisy, sch.t_hat)
    if params.align_to_denoised:
        x_noisy = weighted_rigid_align(x_noisy.float(), denoised.float(), mask.float(), mask.float()).to(denoised)
    sig = torch.tensor(t_hat, device=x.device, dtype=x.dtype).reshape(()).clamp(min=1e-12)
    residual = x_noisy - denoised
    x_next = x_noisy + float(params.eta) * (sch.sigma_t - t_hat) * (residual / sig)
    velocity = -residual / (sig * sig)

    # Thermometer statistics: the shell reads |d_k|^2/tau^2 of the ungated
    # direction; the virial reads (x_hat - mean) . (x_hat - D) / t_hat^2 over
    # real atoms. Both are relative readings on this sampler (replica / base).
    nan = torch.full((b,), float("nan"), device=x.device, dtype=x.dtype)
    if tempered and d_raw is not None:
        meta["shell_quadratic"] = _stat_payload((d_raw * d_raw).sum(dim=(-2, -1)) / max(noise_var, 1e-12))
    else:
        meta["shell_quadratic"] = _stat_payload(nan)
    xm = x_noisy * mask_3
    centre_hat = xm.sum(dim=1, keepdim=True) / count
    meta["virial"] = _stat_payload(((xm - centre_hat * mask_3) * (residual * mask_3)).sum(dim=(-2, -1)) / (sig * sig))
    return AF3StepResult(
        x_next=x_next, base_eps=base_eps, denoised=denoised, x_noisy=x_noisy,
        velocity=velocity, centre=centre, meta=meta,
    )

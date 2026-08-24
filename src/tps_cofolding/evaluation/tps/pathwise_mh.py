"""Exact pathwise Metropolis–Hastings (LaTeX α) for path-density TPS.

Exact acceptance (Case A reactive filter)::

    alpha = A(X') * min(1, exp(
        -beta Delta V
        + Delta log q_fwd
        + Delta log K_rev
    ))

Extended-state reverse proposal density for Boltz Heun::

    Q ratio = product over regenerated suffix of
        p(eps) p(R) p(t)  (Haar R is constant ⇒ cancels in ratios)

Deterministic maps (COM centering, alignment_reverse_diff, Euler/Heun) live
inside F and do not contribute stochastic factors.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from tps_cofolding.evaluation.tps.kernel import TPSPath

__all__ = [
    "BOLTZ_HEUN_INVENTORY",
    "DEFAULT_SE3_TRANS_VAR",
    "PathDensityComponents",
    "assemble_pathwise_log_mh_ratio",
    "churn_log_density",
    "delta_log_churn_from_paths",
    "delta_log_k_rev_exact",
    "delta_log_translation_from_paths",
    "isotropic_gaussian_log_density",
    "log_ve_forward_path",
    "make_exact_pathwise_log_ratio_fn",
    "make_pathwise_log_ratio_fn_from_churn",
    "pathwise_mh_factor",
    "require_exact_path_latents",
    "toy_diffusion_log_k_rev",
    "toy_diffusion_log_q_fwd",
    "translation_log_density",
]

# Boltz ``compute_random_augmentation`` default ``s_trans=1.0`` ⇒ Var(t)=1 per coord.
DEFAULT_SE3_TRANS_VAR = 1.0


# ---------------------------------------------------------------------------
# Boltz Heun inventory (exact extended-state MH)
# ---------------------------------------------------------------------------

BOLTZ_HEUN_INVENTORY: tuple[dict[str, Any], ...] = (
    {
        "term": "churn_noise",
        "location": "BoltzSamplerCore._single_forward_step_core",
        "stochastic": True,
        "density": "eps ~ N(0, noise_var I); noise_var = eta^2 (t_hat^2 - sigma_tm^2)",
        "status": "closed",
    },
    {
        "term": "se3_haar_rotation",
        "location": "compute_random_augmentation",
        "stochastic": True,
        "density": "Haar on SO(3); constant density ⇒ ratio cancels",
        "status": "cancels",
    },
    {
        "term": "se3_translation",
        "location": "compute_random_augmentation",
        "stochastic": True,
        "density": "t ~ N(0, s_trans^2 I) with s_trans=1",
        "status": "closed",
    },
    {
        "term": "masked_com_centering",
        "location": "_masked_center / _masked_center_of_mass",
        "stochastic": False,
        "density": "deterministic F",
        "status": "deterministic_F",
    },
    {
        "term": "alignment_reverse_diff",
        "location": "weighted_rigid_align when alignment_reverse_diff",
        "stochastic": False,
        "density": "deterministic F given latents + denoiser",
        "status": "deterministic_F",
    },
    {
        "term": "heun_corrector",
        "location": "heun_velocity_blend + mid denoiser",
        "stochastic": False,
        "density": "deterministic F given latents",
        "status": "deterministic_F",
    },
    {
        "term": "euler_update",
        "location": "x_next = x_noisy + step_scale (sigma_t - t_hat) * v",
        "stochastic": False,
        "density": "deterministic F given latents",
        "status": "deterministic_F",
    },
    {
        "term": "zero_noise_steps",
        "location": "noise_var == 0",
        "stochastic": False,
        "density": "skip continuous churn density (Dirac)",
        "status": "guard_in_churn_log_density",
    },
    {
        "term": "forward_noising_R",
        "location": "auxiliary VE ladder on schedule sigmas",
        "stochastic": True,
        "density": "any normalized R; VE isotropic is valid for endpoint pi_U",
        "status": "closed",
    },
    {
        "term": "reactive_filter",
        "location": "tps_step _is_reactive",
        "stochastic": False,
        "density": "Case A: A(X') reject; no P_A normalization",
        "status": "ok_case_A",
    },
)


@dataclass(frozen=True)
class PathDensityComponents:
    """Additive pieces of ``log R_MH`` (excluding the Metropolis min)."""

    delta_v: float = 0.0
    kbt: float = 1.0
    delta_log_q_fwd: float = 0.0
    delta_log_k_rev: float = 0.0
    log_rho_ratio: float = 0.0
    log_s_ratio: float = 0.0


def assemble_pathwise_log_mh_ratio(comp: PathDensityComponents) -> float:
    """Return ``log R_MH`` for exact pathwise acceptance (before ``min(1,·)``).

    Bias-only (``-ΔV / kBT``) plus path-density terms; no physical ``ΔU``.
    """
    if comp.kbt <= 0.0:
        raise ValueError("kbt must be positive")
    return (
        -float(comp.delta_v) / float(comp.kbt)
        + float(comp.delta_log_q_fwd)
        + float(comp.delta_log_k_rev)
        + float(comp.log_rho_ratio)
        + float(comp.log_s_ratio)
    )


def pathwise_mh_factor(comp: PathDensityComponents) -> float:
    """``exp(log R_MH)`` clamped against overflow."""
    log_r = assemble_pathwise_log_mh_ratio(comp)
    log_r = max(min(log_r, 80.0), -80.0)
    return math.exp(log_r)


def isotropic_gaussian_log_density(
    x: torch.Tensor,
    mean: torch.Tensor,
    variance: float,
) -> float:
    """Sum of independent ``N(mean, variance I)`` log-densities over all entries."""
    var = float(variance)
    if var <= 0.0:
        raise ValueError(f"variance must be positive, got {var}")
    resid = (x - mean).reshape(-1).to(dtype=torch.float64)
    n = int(resid.numel())
    quad = float(torch.dot(resid, resid).item()) / var
    return -0.5 * quad - 0.5 * n * math.log(2.0 * math.pi * var)


def churn_log_density(eps: torch.Tensor, noise_var: float) -> float:
    """Log-density of Boltz churn noise ``eps ~ N(0, noise_var I)``."""
    return isotropic_gaussian_log_density(
        eps,
        torch.zeros_like(eps),
        float(noise_var),
    )


def translation_log_density(
    trans: torch.Tensor,
    *,
    variance: float = DEFAULT_SE3_TRANS_VAR,
) -> float:
    """Log-density of SE(3) translation ``t ~ N(0, variance I)``."""
    return isotropic_gaussian_log_density(
        trans,
        torch.zeros_like(trans),
        float(variance),
    )


def require_exact_path_latents(path: TPSPath, *, label: str = "path") -> None:
    """Raise if ``path`` lacks latents required for exact pathwise MH."""
    if not path.has_exact_path_latents:
        raise ValueError(
            f"{label} missing exact pathwise MH latents (need step_eps, "
            "step_noise_var, and either step_rot/step_trans or "
            "step_aug_identity); use BoltzHeunKernel.generate_suffix with "
            "current path_from_segment",
        )


def _suffix_slice(
    old: torch.Tensor,
    new: torch.Tensor,
    shoot_index: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Align old absolute ladder with new suffix-relative tensors."""
    k = int(shoot_index)
    n_new = int(new.shape[0])
    n_old = int(old.shape[0])
    if n_old > n_new:
        return old[k : k + n_new], new
    return old, new


def delta_log_churn_from_paths(
    old_path: TPSPath,
    new_path: TPSPath,
    shoot_index: int,
) -> float:
    """``Σ [log p(ε) - log p(ε')]`` on the regenerated suffix (old − new)."""
    old_eps = old_path.step_eps
    new_eps = new_path.step_eps
    old_var = old_path.step_noise_var
    new_var = new_path.step_noise_var
    if old_eps is None or new_eps is None or old_var is None or new_var is None:
        raise ValueError(
            "delta_log_churn_from_paths requires step_eps and step_noise_var on both paths",
        )
    old_eps_suf, new_eps_suf = _suffix_slice(old_eps, new_eps, shoot_index)
    old_var_full = old_var
    new_var_full = new_var
    k = int(shoot_index)
    if int(old_var_full.shape[0]) > int(new_var_full.shape[0]):
        old_var_suf = old_var_full[k : k + int(new_var_full.shape[0])]
        new_var_suf = new_var_full
    else:
        old_var_suf = old_var_full
        new_var_suf = new_var_full
    if old_eps_suf.shape[0] != new_eps_suf.shape[0]:
        raise ValueError(
            f"suffix length mismatch: old={old_eps_suf.shape[0]} new={new_eps_suf.shape[0]}",
        )
    total = 0.0
    for i in range(int(old_eps_suf.shape[0])):
        v_old = float(old_var_suf[i].item())
        v_new = float(new_var_suf[i].item())
        if v_old <= 0.0 or v_new <= 0.0:
            continue
        total += churn_log_density(old_eps_suf[i], v_old)
        total -= churn_log_density(new_eps_suf[i], v_new)
    return total


def delta_log_translation_from_paths(
    old_path: TPSPath,
    new_path: TPSPath,
    shoot_index: int,
    *,
    variance: float = DEFAULT_SE3_TRANS_VAR,
) -> float:
    """``Σ [log p(t) - log p(t')]`` on the regenerated suffix (old − new)."""
    if old_path.step_aug_identity and new_path.step_aug_identity:
        return 0.0
    old_t = old_path.translations()
    new_t = new_path.translations()
    if old_t is None or new_t is None:
        raise ValueError(
            "delta_log_translation_from_paths requires step_trans on both paths",
        )
    old_suf, new_suf = _suffix_slice(old_t, new_t, shoot_index)
    if old_suf.shape[0] != new_suf.shape[0]:
        raise ValueError(
            f"trans suffix length mismatch: old={old_suf.shape[0]} new={new_suf.shape[0]}",
        )
    total = 0.0
    for i in range(int(old_suf.shape[0])):
        total += translation_log_density(old_suf[i], variance=variance)
        total -= translation_log_density(new_suf[i], variance=variance)
    return total


def delta_log_k_rev_exact(
    old_path: TPSPath,
    new_path: TPSPath,
    shoot_index: int,
    *,
    trans_variance: float = DEFAULT_SE3_TRANS_VAR,
) -> float:
    """Exact ``Δ log K_rev`` = churn + translation (Haar cancels)."""
    require_exact_path_latents(old_path, label="old_path")
    require_exact_path_latents(new_path, label="new_path")
    if not old_path.has_step_augmentation or not new_path.has_step_augmentation:
        raise ValueError(
            "exact K_rev requires the SE(3) augmentation on both paths "
            "(Haar cancels, but it must be known)",
        )
    return delta_log_churn_from_paths(old_path, new_path, shoot_index) + (
        delta_log_translation_from_paths(
            old_path,
            new_path,
            shoot_index,
            variance=trans_variance,
        )
    )


def log_ve_forward_path(
    trajectory: torch.Tensor,
    sigmas: torch.Tensor,
) -> float:
    """Isotropic variance-exploding forward path density (auxiliary R).

    Models ``x_i | x_{i-1} ~ N(x_{i-1}, |σ_i² - σ_{i-1}²| I)`` along the
    stored ladder. Valid normalized auxiliary for exact endpoint ``π_U``.
    """
    if trajectory.shape[0] != sigmas.shape[0]:
        raise ValueError("trajectory and sigmas length mismatch")
    total = 0.0
    for i in range(1, int(sigmas.shape[0])):
        s0 = float(sigmas[i - 1].item())
        s1 = float(sigmas[i].item())
        var = abs(s1 * s1 - s0 * s0)
        if var <= 1e-30:
            continue
        total += isotropic_gaussian_log_density(
            trajectory[i],
            trajectory[i - 1],
            var,
        )
    return total


def toy_diffusion_log_q_fwd(
    path: Sequence[float],
    *,
    step_var: float = 1.0,
) -> float:
    """1-D toy forward density ``x_i | x_{i-1} ~ N(x_{i-1}, step_var)``."""
    if len(path) < 2:
        return 0.0
    total = 0.0
    for i in range(1, len(path)):
        total += isotropic_gaussian_log_density(
            torch.tensor([path[i]], dtype=torch.float64),
            torch.tensor([path[i - 1]], dtype=torch.float64),
            step_var,
        )
    return total


def toy_diffusion_log_k_rev(
    path: Sequence[float],
    means: Sequence[float],
    *,
    step_var: float = 1.0,
) -> float:
    """1-D toy reverse density ``x_{i-1} | x_i ~ N(means[i], step_var)``."""
    if len(path) < 2:
        return 0.0
    if len(means) != len(path) - 1:
        raise ValueError("means length must be len(path)-1")
    total = 0.0
    for i in range(1, len(path)):
        total += isotropic_gaussian_log_density(
            torch.tensor([path[i - 1]], dtype=torch.float64),
            torch.tensor([means[i - 1]], dtype=torch.float64),
            step_var,
        )
    return total


def make_exact_pathwise_log_ratio_fn(
    *,
    trans_variance: float = DEFAULT_SE3_TRANS_VAR,
) -> Callable[[TPSPath, TPSPath, int], float]:
    """Factory: LaTeX ``Δlog q_fwd + Δlog K_rev`` with full Boltz latents."""

    def _fn(old_path: TPSPath, new_path: TPSPath, shoot_index: int) -> float:
        d_k = delta_log_k_rev_exact(
            old_path,
            new_path,
            shoot_index,
            trans_variance=trans_variance,
        )
        d_q = log_ve_forward_path(new_path.trajectory, new_path.sigmas) - log_ve_forward_path(
            old_path.trajectory,
            old_path.sigmas,
        )
        return d_q + d_k

    return _fn


def make_pathwise_log_ratio_fn_from_churn() -> Callable[
    [TPSPath, TPSPath, int],
    float,
]:
    """Deprecated alias: use :func:`make_exact_pathwise_log_ratio_fn`."""
    return make_exact_pathwise_log_ratio_fn()

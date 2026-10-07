"""Adjoint noise schedules, bridge-to-EDM conversion, and SDE time grids.

Provides the noise schedule abstraction that maps continuous adjoint time
t in [0, 1] to bridge coefficients and EDM-compatible sigma values for
querying the Boltz-2 denoiser.  Also implements the conversion from
endpoint predictions to AM-SDE control vectors, paper RAM inner-loop loss
``reciprocal_adjoint_matching_loss_precond_head_fast``), and Euler-Maruyama grids.

The AM-SDE is:

    dX_t = g(t) u_theta(t, X_t) dt + g(t) dW_t,   X_0 = x_dirac.

At t=1, X_1 should be distributed according to the Boltzmann measure.
Inner training uses reciprocal (RAM) sampling: ``X_1`` from the outer
rollout buffer, ``t ~ U(0, 1)``, ``X_t`` from the bridge posterior
(Havens et al. Algorithm 1).  Score-space mRAM for MoE lives in
:mod:`tps_cofolding.training.adjoint_matching_loss`.

See :doc:`adjoint_nomenclature` (``docs/adjoint_nomenclature.md``).
"""

from __future__ import annotations

import contextlib
import logging
import math
import random
import warnings
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Callable, Literal, Protocol

import torch

if TYPE_CHECKING:
    from tps_cofolding.core.rollout_support.adjoint_symmetry import AdjointSymmetryConfig

    class IpDampingSnapshot(Protocol):
        """Structural type for optional IPF damping snapshot (training module)."""

        has_snapshot: bool

        def swapped_in(self) -> Any: ...


logger = logging.getLogger(__name__)

# Legacy precond-residual ASBS bridge-matching schedule (geometric, sigma_max=2560).
# Incompatible with bridge_endpoint (k_t ~ 1e7 → loss blow-up). Prefer ASBS-paper
# geometric bounds: schedule_type=geometric, schedule_sigma_min=0.032, sigma_max=32.
PRECOND_ASBS_SCHEDULE_TYPE = "geometric"
PRECOND_ASBS_SIGMA_MAX = 2560.0
SIG160_LINEAR_SIGMA_MAX = 32.0

SUPPORTED_SCHEDULE_TYPES = frozenset({"geometric"})


def normalize_schedule_type(schedule_type: str) -> str:
    """Return canonical schedule type string (``geometric`` only)."""
    st = str(schedule_type).strip().lower()
    if st in ("linear", "constant"):
        raise ValueError(
            "schedule_type 'linear'/'constant' is no longer supported; use "
            "'geometric' with schedule_sigma_min and sigma_max."
        )
    if st not in SUPPORTED_SCHEDULE_TYPES:
        raise ValueError(
            f"schedule_type must be one of {sorted(SUPPORTED_SCHEDULE_TYPES)}, "
            f"got {schedule_type!r}"
        )
    return st


def resolve_schedule_sigma_bounds(
    *,
    schedule_type: str,
    sigma_max: float,
    sigma_min: float | None = None,
    beta_min: float | None = None,
    beta_max: float | None = None,
) -> tuple[float, float | None]:
    """Resolve ``sigma_min`` / ``sigma_max`` with ASBS paper ``beta_*`` aliases."""
    st = normalize_schedule_type(schedule_type)
    smax = float(beta_max if beta_max is not None else sigma_max)
    smin = sigma_min if sigma_min is not None else beta_min
    if st == "geometric" and smin is None:
        raise ValueError(
            "geometric schedule requires schedule_sigma_min or beta_min"
        )
    return smax, (float(smin) if smin is not None else None)


# ---------------------------------------------------------------------------
# Noise schedule abstraction
# ---------------------------------------------------------------------------


class AdjointNoiseSchedule(ABC):
    """Base class for adjoint SDE noise schedules (ASBS paper notation).

    Paper base SDE: ``dX_t = σ_t u_t dt + σ_t dW_t`` with zero-drift bridge.

    Canonical names (see ``docs/asbs_notation.md``):

    - ``sigma_t(t)`` ≡ legacy ``g(t)`` — SDE diffusion coefficient σ_t
    - ``cumulative_std(t)`` ≡ ``h(t)`` — √(κ_{t|0})
    - ``remaining_std(t)`` ≡ ``alpha(t)`` — √(κ_{1|t})
    - ``kappa_1_given_t(t)`` — κ_{1|t} = h(1)² - h(t)²
    - ``bridge_interp_coeff(t)`` ≡ ``a_t(t)`` — κ_{t|0}/κ_{1|0}
    """

    @abstractmethod
    def g(self, t: torch.Tensor) -> torch.Tensor:
        """Diffusion coefficient g(t).  Returns tensor of same shape as *t*."""

    @abstractmethod
    def h(self, t: torch.Tensor) -> torch.Tensor:
        r"""h(t) = \sqrt{\int_0^t g(s)^2 ds}.  Cumulative std up to *t*."""

    @abstractmethod
    def alpha(self, t: torch.Tensor) -> torch.Tensor:
        r"""alpha(t) = \sqrt{\int_t^1 g(s)^2 ds}.  Remaining std from *t* to 1."""

    def sigma_t(self, t: torch.Tensor) -> torch.Tensor:
        """ASBS paper σ_t (SDE diffusion coefficient).  Alias: ``g(t)``."""
        return self.g(t)

    def cumulative_std(self, t: torch.Tensor) -> torch.Tensor:
        """√(κ_{t|0}).  Alias: ``h(t)``."""
        return self.h(t)

    def remaining_std(self, t: torch.Tensor) -> torch.Tensor:
        """√(κ_{1|t}).  Alias: ``alpha(t)``."""
        return self.alpha(t)

    def kappa(self, t: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        """κ_{t|s} = ∫_s^t σ_τ² dτ = h(t)² - h(s)²."""
        return self.h(t).pow(2) - self.h(s).pow(2)

    def kappa_t_given_0(self, t: torch.Tensor) -> torch.Tensor:
        """κ_{t|0} = h(t)²."""
        return self.h(t).pow(2)

    def kappa_1_given_0(self, t: torch.Tensor | None = None) -> torch.Tensor:
        """κ_{1|0} = h(1)².  Pass *t* for device/dtype alignment."""
        if t is not None:
            ones = torch.ones_like(t)
        else:
            ones = torch.ones(())
        return self.h(ones).pow(2)

    def kappa_1_given_t(self, t: torch.Tensor) -> torch.Tensor:
        """κ_{1|t} = h(1)² - h(t)².  Override on subclasses for stable closed forms."""
        t_fp = t.float()
        kappa_10 = self.kappa_1_given_0(t_fp)
        return (kappa_10 - self.kappa_t_given_0(t_fp)).clamp(min=1e-8)

    def bridge_interp_coeff(self, t: torch.Tensor) -> torch.Tensor:
        """κ_{t|0}/κ_{1|0} = h(t)² / h(1)².

        For the bridge posterior ``X_t | X_1 ~ N(a_t X_1, r_t^2 I)``
        with ``r_t = sigma_max * sqrt(a_t (1 - a_t))``.
        """
        h_t = self.h(t)
        return (h_t / self.sigma_max) ** 2

    @property
    @abstractmethod
    def sigma_max(self) -> float:
        """Config sigma_max of the base process.

        For linear schedules this equals h(1).  For geometric schedules
        h(1) = sigma_max * sqrt(1 - (sigma_min/sigma_max)^2) < sigma_max.
        Use ``h(torch.tensor([1.0]))`` when the exact terminal std is needed
        (e.g. in the prior term of adjoint_score_target, matching Meta
        ``soc.adjoint_score_target`` which uses ``noise_schedule.h(1)``).
        """

    def a_t(self, t: torch.Tensor) -> torch.Tensor:
        """Deprecated alias for :meth:`bridge_interp_coeff`."""
        return self.bridge_interp_coeff(t)

    @abstractmethod
    def sample_posterior(
        self,
        t: torch.Tensor,
        x1: torch.Tensor,
        *,
        x0: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample a Brownian-bridge posterior at time *t*.

        Parameters
        ----------
        t : (B,) adjoint times in [0, 1].
        x1 : (B, N, 3) terminal structures.
        x0 : optional (B, N, 3) source structures.  When omitted, keeps the
            legacy AS posterior with Dirac source ``X_0=0``.
        generator : optional RNG for reproducible tests.

        Returns
        -------
        (B, N, 3) bridge samples (COM not subtracted; caller handles that).
        """

    def cond_score_terminal(self, x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        """Return ``∇_{x1} log p_base(X_1=x1 | X_0=x0)``.

        The base process has zero drift, so ``p(X_1|X_0)`` is an isotropic
        Gaussian with variance ``h(1)^2`` per coordinate.
        """
        t1 = torch.ones((), device=x1.device, dtype=x1.dtype)
        h1_sq = self.h(t1).to(x1.dtype).pow(2).clamp(min=1e-12)
        return (x0 - x1) / h1_sq


class LinearAdjointSchedule(AdjointNoiseSchedule):
    """Constant diffusion coefficient: g(t) = sigma.

    This gives a_t = t (linear bridge), h(t) = sigma * sqrt(t),
    and alpha(t) = sigma * sqrt(1-t).
    """

    def __init__(self, sigma: float) -> None:
        self._sigma = sigma

    def g(self, t: torch.Tensor) -> torch.Tensor:
        return torch.full_like(t, self._sigma)

    def h(self, t: torch.Tensor) -> torch.Tensor:
        return self._sigma * t.clamp(min=0.0).sqrt()

    def alpha(self, t: torch.Tensor) -> torch.Tensor:
        return self._sigma * (1.0 - t).clamp(min=0.0).sqrt()

    @property
    def sigma_max(self) -> float:
        return self._sigma

    def bridge_interp_coeff(self, t: torch.Tensor) -> torch.Tensor:
        return t.clamp(min=0.0, max=1.0)

    def sample_posterior(
        self,
        t: torch.Tensor,
        x1: torch.Tensor,
        *,
        x0: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Linear bridge: mean = (1-t) X_0 + t X_1, var = sigma^2 t(1-t) I."""
        t_3d = t.view(-1, 1, 1).to(x1.dtype)
        if x0 is None:
            x0 = torch.zeros_like(x1)
        var = (self._sigma ** 2) * (1.0 - t_3d) * t_3d
        eps = torch.randn(
            x1.shape, generator=generator, dtype=x1.dtype, device=x1.device,
        )
        mean = (1.0 - t_3d) * x0 + t_3d * x1
        return mean + eps * var.clamp(min=0.0).sqrt()


class GeometricAdjointSchedule(AdjointNoiseSchedule):
    """Geometric (log-linear) noise schedule.

    g(t) = sigma_min * rho^(1-t) * sqrt(2 ln rho), where rho = sigma_max/sigma_min.
    Concentrates resolution at medium noise levels.
    """

    def __init__(self, sigma_min: float, sigma_max: float) -> None:
        if sigma_min <= 0 or sigma_max <= sigma_min:
            raise ValueError(
                f"Need 0 < sigma_min < sigma_max, got {sigma_min}, {sigma_max}"
            )
        self._sigma_min = sigma_min
        self._sigma_max = sigma_max
        self._rho = sigma_max / sigma_min
        self._log_rho = math.log(self._rho)

    def g(self, t: torch.Tensor) -> torch.Tensor:
        return (
            self._sigma_min
            * (self._rho ** (1.0 - t))
            * math.sqrt(2.0 * self._log_rho)
        )

    def h(self, t: torch.Tensor) -> torch.Tensor:
        return self._sigma_max * (1.0 - self._rho ** (-2.0 * t)).clamp(min=0.0).sqrt()

    def alpha(self, t: torch.Tensor) -> torch.Tensor:
        return self._sigma_max * (
            self._rho ** (-2.0 * t) - self._rho ** (-2.0)
        ).clamp(min=0.0).sqrt()

    @property
    def sigma_max(self) -> float:
        return self._sigma_max

    def bridge_interp_coeff(self, t: torch.Tensor) -> torch.Tensor:
        c_s = self._rho ** (-2.0 * t)
        c_1 = self._rho ** (-2.0)
        return ((1.0 - c_s) / (1.0 - c_1)).clamp(min=0.0, max=1.0)

    def kappa_1_given_t(self, t: torch.Tensor) -> torch.Tensor:
        """Closed-form κ_{1|t} avoiding cancellation in h(1)² - h(t)² at high t."""
        t_fp = t.float()
        return (
            (self._sigma_max ** 2) * (self._rho ** (-2.0 * t_fp) - self._rho ** (-2.0))
        ).clamp(min=1e-8)

    def sample_posterior(
        self,
        t: torch.Tensor,
        x1: torch.Tensor,
        *,
        x0: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Geometric bridge posterior (Meta ``GeometricNoiseSchedule``)."""
        t_3d = t.view(-1, 1, 1).to(x1.dtype)
        c_s = self._rho ** (-2.0 * t_3d)
        c_1 = self._rho ** (-2.0)
        gamma_t = (c_s - 1.0) / (c_1 - 1.0)
        if x0 is None:
            x0 = torch.zeros_like(x1)
        mean = (1.0 - gamma_t) * x0 + gamma_t * x1
        var = (
            self._sigma_max ** 2
            * (c_s - 1.0)
            * (c_s - c_1)
            / (c_1 - 1.0)
        )
        eps = torch.randn(
            x1.shape, generator=generator, dtype=x1.dtype, device=x1.device,
        )
        return mean + eps * var.clamp(min=0.0).sqrt()


class FDTCoupledSchedule(AdjointNoiseSchedule):
    """FDT-coupled diffusion paired with terminal score ``∇E/τ``, ``τ = 1/β``.

    .. deprecated::
        FDT schedule coupling is deprecated; use a plain geometric schedule
        via :func:`make_schedule` with ``fdt_couple=False`` (the default).

    Reference (overdamped, ``γ = 1``): ``g(t) = √(2τ) · ĝ(t) = √(2/β) · ĝ(t)`` for a
    dimensionless shape ``ĝ``.  YAML ``sigma_max`` is the **effective** diffusion at
    the configured ``beta_phys``; internally the base schedule is built at
    ``sigma_max · √β`` and returned ``g`` is scaled by ``1/√β`` so bridge geometry
    (``a_t``, effective ``sigma_max``, ``sample_posterior`` variance) is unchanged
    while ``g`` is explicitly tied to inverse temperature.
    """

    def __init__(
        self,
        base: AdjointNoiseSchedule,
        beta_phys: float,
        *,
        sigma_max_effective: float,
    ) -> None:
        if beta_phys <= 0.0:
            raise ValueError(f"beta_phys must be > 0 for FDT coupling, got {beta_phys}")
        self._base = base
        self._beta_phys = float(beta_phys)
        self._inv_sqrt_beta = 1.0 / math.sqrt(self._beta_phys)
        self._sigma_max_effective = float(sigma_max_effective)

    @property
    def beta_phys(self) -> float:
        return self._beta_phys

    @property
    def tau(self) -> float:
        return 1.0 / self._beta_phys

    def g(self, t: torch.Tensor) -> torch.Tensor:
        return self._base.g(t) * self._inv_sqrt_beta

    def h(self, t: torch.Tensor) -> torch.Tensor:
        return self._base.h(t) * self._inv_sqrt_beta

    def alpha(self, t: torch.Tensor) -> torch.Tensor:
        return self._base.alpha(t) * self._inv_sqrt_beta

    @property
    def sigma_max(self) -> float:
        return self._sigma_max_effective

    def bridge_interp_coeff(self, t: torch.Tensor) -> torch.Tensor:
        return self._base.bridge_interp_coeff(t)

    def kappa_1_given_t(self, t: torch.Tensor) -> torch.Tensor:
        # κ_{1|t} = ∫_t^1 g(s)² ds scales with 1/β when g is FDT-scaled by 1/√β.
        return self._base.kappa_1_given_t(t) / self._beta_phys

    def sample_posterior(
        self,
        t: torch.Tensor,
        x1: torch.Tensor,
        *,
        x0: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        if isinstance(self._base, LinearAdjointSchedule):
            t_3d = t.view(-1, 1, 1).to(x1.dtype)
            if x0 is None:
                x0 = torch.zeros_like(x1)
            var = (self._sigma_max_effective ** 2) * (1.0 - t_3d) * t_3d
            eps = torch.randn(
                x1.shape, generator=generator, dtype=x1.dtype, device=x1.device,
            )
            mean = (1.0 - t_3d) * x0 + t_3d * x1
            return mean + eps * var.clamp(min=0.0).sqrt()
        if isinstance(self._base, GeometricAdjointSchedule):
            t_3d = t.view(-1, 1, 1).to(x1.dtype)
            rho = self._base._rho
            c_s = rho ** (-2.0 * t_3d)
            c_1 = rho ** (-2.0)
            gamma_t = (c_s - 1.0) / (c_1 - 1.0)
            if x0 is None:
                x0 = torch.zeros_like(x1)
            mean = (1.0 - gamma_t) * x0 + gamma_t * x1
            var = (
                self._sigma_max_effective ** 2
                * (c_s - 1.0)
                * (c_s - c_1)
                / (c_1 - 1.0)
            )
            eps = torch.randn(
                x1.shape, generator=generator, dtype=x1.dtype, device=x1.device,
            )
            return mean + eps * var.clamp(min=0.0).sqrt()
        return self._base.sample_posterior(
            t, x1, x0=x0, generator=generator,
        )


def fdt_schedule_kwargs_from_mapping(
    cfg: dict[str, Any],
    *,
    beta_key: str = "beta_phys",
    couple_key: str = "fdt_couple_noise",
) -> dict[str, Any]:
    """Extract FDT schedule kwargs from a bridge_matching / adjoint_sde mapping."""
    beta_raw = cfg.get(beta_key)
    beta_phys = float(beta_raw) if beta_raw is not None else None
    fdt_couple = bool(cfg.get(couple_key, False))
    return {"beta_phys": beta_phys, "fdt_couple": fdt_couple}


# Kabsch-aligned RMSD
# ---------------------------------------------------------------------------


def _expand_atom_mask_for_coords(
    atom_mask: torch.Tensor | None,
    coords: torch.Tensor,
) -> torch.Tensor | None:
    """Broadcast ``(N,)`` / ``(1, N)`` masks to ``coords.shape[0]``."""
    if atom_mask is None:
        return None
    from tps_cofolding.core.rollout_support.atom_mask import expand_atom_mask

    return expand_atom_mask(atom_mask, coords.shape[0])


def _mask_weighted_centroid(
    coords: torch.Tensor,
    mask: torch.Tensor | None,
) -> torch.Tensor:
    """Per-batch centroid ``(B, 1, 3)`` using only real atoms when *mask* is set."""
    if mask is None:
        return coords.mean(dim=1, keepdim=True)
    m_bn = _expand_atom_mask_for_coords(mask, coords)
    m = m_bn.unsqueeze(-1).to(coords.dtype)
    n_valid = m.sum(dim=1, keepdim=True).clamp(min=1.0)
    return (coords * m).sum(dim=1, keepdim=True) / n_valid


def _apply_atom_mask_3d(
    coords: torch.Tensor,
    mask: torch.Tensor | None,
) -> torch.Tensor:
    if mask is None:
        return coords
    m_bn = _expand_atom_mask_for_coords(mask, coords)
    m = m_bn.unsqueeze(-1).to(coords.dtype)
    return coords * m


def kabsch_rotation_torch(
    mobile: torch.Tensor,
    reference: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Optimal rotation (B, 3, 3) aligning ``mobile`` onto ``reference``."""
    if mobile.shape != reference.shape or mobile.ndim != 3 or mobile.shape[-1] != 3:
        raise ValueError(
            f"mobile and reference must be (B, N, 3); got {mobile.shape}, {reference.shape}"
        )
    if mask is not None:
        mobile = _apply_atom_mask_3d(mobile, mask)
        reference = _apply_atom_mask_3d(reference, mask)
    mobile_c = mobile - _mask_weighted_centroid(mobile, mask)
    ref_c = reference - _mask_weighted_centroid(reference, mask)
    if mask is not None:
        mobile_c = _apply_atom_mask_3d(mobile_c, mask)
        ref_c = _apply_atom_mask_3d(ref_c, mask)
    h_mat = torch.einsum("bni,bnj->bij", mobile_c, ref_c)
    u_mat, _, v_h = torch.linalg.svd(h_mat)
    d_sign = torch.sign(torch.linalg.det(v_h.transpose(-1, -2) @ u_mat.transpose(-1, -2)))
    correction = torch.diag_embed(
        torch.stack(
            [torch.ones_like(d_sign), torch.ones_like(d_sign), d_sign],
            dim=-1,
        )
    )
    return v_h.transpose(-1, -2) @ correction @ u_mat.transpose(-1, -2)


def kabsch_rmsd_aligned_torch(
    mobile: torch.Tensor,
    reference: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Kabsch-superposed per-batch RMSD, shape ``(B,)``."""
    rot = kabsch_rotation_torch(mobile, reference, mask=mask)
    if mask is not None:
        mobile = _apply_atom_mask_3d(mobile, mask)
        reference = _apply_atom_mask_3d(reference, mask)
    mobile_c = mobile - _mask_weighted_centroid(mobile, mask)
    ref_c = reference - _mask_weighted_centroid(reference, mask)
    if mask is not None:
        mobile_c = _apply_atom_mask_3d(mobile_c, mask)
        ref_c = _apply_atom_mask_3d(ref_c, mask)
    aligned = torch.einsum("bij,bnj->bni", rot, mobile_c)
    diff_sq = (aligned - ref_c).pow(2).sum(dim=-1)
    if mask is not None:
        m2 = mask.float()
        if m2.dim() == 3:
            m2 = m2.squeeze(-1)
        denom = m2.sum(dim=-1).clamp(min=1.0)
        return (diff_sq * m2).sum(dim=-1).div(denom).sqrt()
    return diff_sq.mean(dim=-1).sqrt()


def kabsch_rmsd_align_measure_torch(
    mobile: torch.Tensor,
    reference: torch.Tensor,
    *,
    align_mask: torch.Tensor,
    measure_mask: torch.Tensor,
) -> torch.Tensor:
    """RMSD over ``measure_mask`` after superposing on ``align_mask``, shape ``(B,)``.

    A conformational-state CV superposes on the part of the protein that
    does not move and measures the part that does; one mask for both would
    let the moving part pull the fit and dilute the reading over atoms that
    never move. With equal masks this is :func:`kabsch_rmsd_aligned_torch`.
    """
    rot = kabsch_rotation_torch(mobile, reference, mask=align_mask)
    centre_m = _mask_weighted_centroid(mobile, align_mask)
    centre_r = _mask_weighted_centroid(reference, align_mask)
    aligned = torch.einsum("bij,bnj->bni", rot, mobile - centre_m) + centre_r
    diff_sq = (aligned - reference).pow(2).sum(dim=-1)
    m2 = measure_mask.to(diff_sq.dtype)
    if m2.dim() == 3:
        m2 = m2.squeeze(-1)
    denom = m2.sum(dim=-1).clamp(min=1.0)
    return (diff_sq * m2).sum(dim=-1).div(denom).sqrt()


def kabsch_rmsd_aligned_numpy(
    coords_a: "Any",
    coords_b: "Any",
    *,
    mask: "Any | None" = None,
) -> float:
    """NumPy Kabsch RMSD wrapper around :func:`cv_geometric.kabsch_rmsd_aligned`."""
    import numpy as np

    from tps_cofolding.backends.boltz.cv_geometric import kabsch_rmsd_aligned

    a = np.asarray(coords_a, dtype=np.float64)
    b = np.asarray(coords_b, dtype=np.float64)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.size == 0 or not m.any():
            raise ValueError("atom mask must select at least one atom")
        return kabsch_rmsd_aligned(a[m], b[m])
    return kabsch_rmsd_aligned(a, b)


def masked_rmsd_numpy(
    mobile: "Any",
    reference: "Any",
    mask: "Any",
) -> float:
    """Unaligned RMSD between coordinate sets (sqrt of mean squared displacement)."""
    import numpy as np

    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return float("nan")
    diff = np.asarray(mobile, dtype=np.float64)[m] - np.asarray(reference, dtype=np.float64)[m]
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=-1))))


def masked_rmsd_torch(
    mobile: torch.Tensor,
    reference: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Unaligned per-batch RMSD, shape ``(B,)``."""
    diff = mobile - reference
    diff_sq = diff.pow(2).sum(dim=-1)
    if mask is not None:
        m = mask.float()
        if m.dim() == 3:
            m = m.squeeze(-1)
        denom = m.sum(dim=-1).clamp(min=1.0)
        return ((diff_sq * m).sum(dim=-1) / denom).sqrt()
    return diff_sq.mean(dim=-1).sqrt()


# ---------------------------------------------------------------------------
# Control vector conversion
# ---------------------------------------------------------------------------


def endpoint_to_bridge_control(
    x1_hat: torch.Tensor,
    x_t: torch.Tensor,
    t: torch.Tensor,
    schedule: AdjointNoiseSchedule,
) -> torch.Tensor:
    """Convert endpoint prediction to ASBS control vector.

    Paper (ASBS appendix warm-start):

        u*_t = [σ_t / κ_{1|t}] (X_1 - X_t)

    Here σ_t = g(t), κ_{1|t} = h(1)² - h(t)².  Control u is not SDE drift;
    drift is σ_t u.

    For a linear schedule this reduces to ``(x1_hat - x) / (sigma * (1 - t))``.
    At ``t -> 1`` κ_{1|t} is clamped to prevent blow-up.

    Parameters
    ----------
    x1_hat : (B, N, 3) predicted endpoint structure.
    x_t : (B, N, 3) current noisy state X_t.
    t : (B,) adjoint time in [0, 1].
    schedule : noise schedule.

    Returns
    -------
    u_control : (B, N, 3) ASBS control (not σ_t u).
    """
    from tps_cofolding.core.rollout_support.asbs_notation import sigma_over_kappa_1t

    bridge_gain_t = sigma_over_kappa_1t(t, schedule).to(x_t.dtype)
    return bridge_gain_t * (x1_hat - x_t)


def endpoint_to_bridge_control_from_sigma(
    x1_hat: torch.Tensor,
    x_t: torch.Tensor,
    sigma: torch.Tensor,
    schedule: AdjointNoiseSchedule,
    h1: float,
) -> torch.Tensor:
    """Convert endpoint prediction to ASBS control at noise level ``sigma``."""
    from tps_cofolding.core.bridge_schedule_state import bridge_state_from_sigma

    state = bridge_state_from_sigma(sigma, schedule, h1)
    return endpoint_to_bridge_control(
        x1_hat, x_t, state.t.to(device=x_t.device, dtype=x_t.dtype), schedule,
    )


def endpoint_to_am_control(
    x1_hat: torch.Tensor,
    x_t: torch.Tensor,
    t: torch.Tensor,
    schedule: AdjointNoiseSchedule,
) -> torch.Tensor:
    """Deprecated alias for :func:`endpoint_to_bridge_control`."""
    return endpoint_to_bridge_control(x1_hat, x_t, t, schedule)


def bridge_control_gain(
    t: torch.Tensor,
    schedule: AdjointNoiseSchedule,
) -> torch.Tensor:
    """Deprecated alias for :func:`sigma_over_kappa_1t`.

    Paper bridge gain σ_t / κ_{1|t} with σ_t = g(t), κ_{1|t} = h(1)² - h(t)².
    Returns shape ``(B, 1, 1)`` for broadcasting over ``(B, N, 3)``.
    """
    from tps_cofolding.core.rollout_support.asbs_notation import sigma_over_kappa_1t

    return sigma_over_kappa_1t(t, schedule)


def adjoint_score_target(
    x1: torch.Tensor,
    nabla_energy: torch.Tensor,
    schedule: AdjointNoiseSchedule,
    tau: float,
    max_force_norm: float = 0.0,
    corrector: torch.Tensor | None = None,
    x0: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute the terminal cost gradient nabla_g(X_1) stored in the replay buffer.

    nabla_g = -X_1 / sigma_1^2 + nabla_E(X_1) / tau

    where ``sigma_1 = schedule.h(1)`` — the true terminal standard deviation
    of the base process (matches Meta ``soc.adjoint_score_target`` which
    computes ``sigma_1 = noise_schedule.h(torch.Tensor([1.0]))``).

    The ``x0`` branch is retained for tests and diagnostics that need the
    analytic coupled-bridge prior ``cond_score_terminal(x0, x1)``; production AM
    collection must pass ``corrector=h_phi`` instead of ``x0``.

    At RAM optimum, ``u_theta / g(t) + nabla_g -> 0``.

    Parameters
    ----------
    x1 : (B, N, 3) terminal structures.
    nabla_energy : (B, N, 3) energy gradient (NOT forces; pass -forces).
    schedule : noise schedule whose ``h(1)`` gives the terminal std.
    tau : temperature.
    max_force_norm : per-atom L2 clip on nabla_energy before tau division (0=off).

    Returns
    -------
    (B, N, 3) terminal cost gradient nabla_g.
    """
    from tps_cofolding.training.adjoint_matching_loss import terminal_cost_gradient

    if x0 is not None:
        from tps_cofolding.training.adjoint_matching_loss import clamp_terminal_gradient_vectors

        energy_term = nabla_energy
        if max_force_norm > 0.0:
            energy_term = clamp_terminal_gradient_vectors(energy_term, max_force_norm)
        prior = schedule.cond_score_terminal(x0, x1)
        return energy_term / tau + prior.to(dtype=energy_term.dtype, device=energy_term.device)

    if corrector is not None:
        from tps_cofolding.training.adjoint_matching_loss import clamp_terminal_gradient_vectors

        energy_term = nabla_energy
        if max_force_norm > 0.0:
            energy_term = clamp_terminal_gradient_vectors(energy_term, max_force_norm)
        return energy_term / tau + corrector.to(dtype=energy_term.dtype, device=energy_term.device)

    sigma_1 = float(schedule.h(torch.tensor([1.0])).item())
    return terminal_cost_gradient(
        x1, nabla_energy, sigma_max_ram=sigma_1, tau=tau,
        max_force_norm=max_force_norm,
    )


def prior_terminal_score(
    schedule: AdjointNoiseSchedule,
    x1: torch.Tensor,
) -> torch.Tensor:
    """Gaussian prior terminal score base ``h_base = -X_1 / h(1)^2``.

    Diagnostic / legacy helper for ``corrector_param=prior_residual``.  Production
    endpoint correctors derive ``h_phi`` from ``x0_hat`` instead.
    """
    t1 = torch.ones((), device=x1.device, dtype=x1.dtype)
    h1_sq = schedule.h(t1).to(x1.dtype).pow(2).clamp(min=1e-12)
    return -x1 / h1_sq


def corrector_matching_loss(
    corrector: torch.nn.Module,
    x0: torch.Tensor,
    x1: torch.Tensor,
    schedule: AdjointNoiseSchedule,
    *,
    graph: Any,
    s_atom: torch.Tensor,
    atom_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """ASBS Corrector Matching: ``h_phi(X_1) -> ∇log p_base(X_1|X_0)``."""
    pred = corrector(x1, graph, s_atom, atom_mask=atom_mask)
    target = schedule.cond_score_terminal(x0, x1).detach()
    err = pred - target.to(device=pred.device, dtype=pred.dtype)
    if atom_mask is not None:
        mask = atom_mask.to(device=pred.device, dtype=pred.dtype)
        err = err * mask.unsqueeze(-1)
        denom = mask.sum().clamp(min=1.0)
    else:
        denom = torch.tensor(float(err.shape[0] * err.shape[1]), device=err.device, dtype=err.dtype)
    loss = 0.5 * (err.pow(2).sum(dim=-1)).sum() / denom
    return loss, {
        "corrector_loss": loss.detach(),
        "corrector_err_rms": err.detach().norm(dim=-1).mean(),
        "corrector_target_rms": target.detach().norm(dim=-1).mean(),
    }


def build_physrepr_corrector_graph(
    x1: torch.Tensor,
    force_terms_fn: Any,
    *,
    term_order: tuple[str, ...] | list[str],
    r_safe_ij: torch.Tensor | None,
    pair_topk: int,
    vdw_envelope_fraction: float = 0.4,
) -> Any:
    """Build Amber physics graph for physrepr corrector (mirrors control forward)."""
    from tps_cofolding.core.amber_physics_graph import build_amber_physics_graph

    force_terms = force_terms_fn(x1)
    static_params = None
    aa_topo = None
    if hasattr(force_terms_fn, "static_params"):
        try:
            static_params = force_terms_fn.static_params()
        except Exception:  # noqa: BLE001
            static_params = None
    aa_topo = getattr(force_terms_fn, "aa_topo", None)
    return build_amber_physics_graph(
        x1,
        force_terms,
        term_order=tuple(term_order),
        static_params=static_params,
        aa_topo=aa_topo,
        r_safe_ij=(r_safe_ij if r_safe_ij is not None and r_safe_ij.numel() > 0 else None),
        pair_topk=pair_topk,
        vdw_envelope_fraction=vdw_envelope_fraction,
    )


def _reduce_corrector_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    atom_mask: torch.Tensor | None,
    sample_weights: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reduce a corrector ``(pred, target)`` pair to a scalar loss and masked err.

    When ``sample_weights`` is provided the per-structure errors are combined
    with normalized importance weights (mirroring the AM RAM reduction in
    :func:`reciprocal_adjoint_matching_loss_precond_head_fast`); otherwise they are
    averaged uniformly. The two paths coincide at uniform weights, and for a
    single-topology batch (equal real-atom counts per sample, as produced by
    single-target and per-key pool collection) the uniform path equals the
    previous global ``0.5 * sum(se) / sum(mask)`` normalization.
    """
    err = pred - target.to(device=pred.device, dtype=pred.dtype)
    se = err.pow(2).sum(dim=-1)  # (B, N) per-atom squared error
    if atom_mask is not None:
        mask = atom_mask.to(device=pred.device, dtype=pred.dtype)
        if mask.dim() == 1:
            mask = mask.unsqueeze(0).expand(se.shape[0], -1)
        err = err * mask.unsqueeze(-1)
        se = se * mask
        per_sample_denom = mask.sum(dim=1).clamp(min=1.0)  # (B,)
    else:
        per_sample_denom = torch.full(
            (se.shape[0],), float(se.shape[1]), device=se.device, dtype=se.dtype,
        )
    per_sample = se.sum(dim=1) / per_sample_denom  # (B,)
    if sample_weights is not None:
        w = sample_weights.to(
            device=per_sample.device, dtype=per_sample.dtype,
        ).reshape(-1)
        w = w / w.sum().clamp(min=1e-12)
        loss = 0.5 * (per_sample * w).sum()
    else:
        loss = 0.5 * per_sample.mean()
    return loss, err


def corrector_terminal_field(
    adapter: Any,
    nabla_energy: torch.Tensor,
    x1: torch.Tensor,
    s_atom: torch.Tensor,
    *,
    force_terms_fn: Any | None = None,
    atom_mask: torch.Tensor | None = None,
    max_force_norm: float = 0.0,
    r_safe_ij: torch.Tensor | None = None,
    schedule: AdjointNoiseSchedule | None = None,
    controller: Any | None = None,
    network_condition_kwargs: dict[str, Any] | None = None,
) -> torch.Tensor:
    """Evaluate ASBS ``h_phi(X_1)`` for AM terminal-cost correction.

    This is the collection-time analogue of Meta's ``CorrectorGradTermCost``:
    AM uses ``nabla_E/tau + h_phi`` after the initial ASBS warm-start stage.

    Requires ``controller.boltz_corrector`` (``boltz_endpoint_shared``): the
    Boltz denoiser head architecture is queried at terminal ``X_1`` with noise
    level ``corrector_sigma_min``.
    """
    del adapter, nabla_energy, s_atom, force_terms_fn, max_force_norm, r_safe_ij, schedule
    if controller is not None and getattr(controller, "boltz_corrector", None) is not None:
        from tps_cofolding.core.corrector_dispatch import corrector_h_phi

        with torch.no_grad():
            h_phi, _head_residual = corrector_h_phi(
                controller,
                x1,
                network_condition_kwargs=network_condition_kwargs,
                atom_mask=atom_mask,
            )
            return h_phi
    raise RuntimeError(
        "corrector_terminal_field requires controller.boltz_corrector "
        "(corrector.architecture=boltz_endpoint_shared or flash_ipa_bare)."
    )


def sample_bridge_corrector_batch(
    x1_star: torch.Tensor,
    source: Any,
    batch_size: int,
    *,
    atom_mask: torch.Tensor | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build ``(x0, x1)`` corrector-matching pairs from native ``X_1*``.

    Used by the bridge-native corrector warm-up: instead of running the
    (initially unstable) marginal SDE rollout to obtain terminal structures,
    the corrector head ``h_phi`` is trained on the native structure ``X_1*``
    paired with source draws ``X_0 ~ source``.  The corrector matching target
    is the analytic terminal score ``cond_score_terminal(x0, x1)``; the SDE is
    never integrated here.

    Parameters
    ----------
    x1_star : (N, 3) or (1, N, 3) or (B, N, 3) native terminal structure.
    source : adjoint source distribution exposing ``sample(...)``.
    batch_size : number of pairs to return.
    atom_mask : (1, N) or (N,) real-atom mask.
    device, dtype, generator : tensor construction options.

    Returns
    -------
    (x0, x1) : both ``(batch_size, N, 3)``, COM-subtracted on real atoms.
    """
    if device is None:
        device = x1_star.device
    x1 = x1_star.detach().to(device=device, dtype=dtype)
    if x1.dim() == 2:
        x1 = x1.unsqueeze(0)
    if x1.shape[0] != batch_size:
        x1 = x1[:1].expand(batch_size, -1, -1).contiguous()
    n_atoms = x1.shape[1]
    x1 = subtract_com(x1, atom_mask)
    if atom_mask is not None:
        m_bn = _expand_atom_mask_for_coords(atom_mask, x1)
        x1 = x1 * m_bn.unsqueeze(-1).to(x1.dtype)
    x0 = source.sample(
        batch_size=batch_size,
        n_atoms=n_atoms,
        atom_mask=atom_mask,
        device=device,
        dtype=dtype,
        generator=generator,
    )
    x0 = subtract_com(x0, atom_mask)
    if atom_mask is not None:
        m_bn = _expand_atom_mask_for_coords(atom_mask, x0)
        x0 = x0 * m_bn.unsqueeze(-1).to(x0.dtype)
    return x0, x1


# ---------------------------------------------------------------------------
# COM subtraction utility
# ---------------------------------------------------------------------------


def make_x_dirac(
    atom_mask: torch.Tensor,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Create the Dirac initial state X_0 = 0 for adjoint transport.

    Per the adjoint sampling formulation, the process starts from a point
    mass at the origin (all zeros).  Padded atom slots are explicitly zeroed
    via ``atom_mask``.
    """
    if device is None:
        device = atom_mask.device
    mask = atom_mask.to(device=device, dtype=dtype)
    if mask.dim() == 1:
        mask = mask.unsqueeze(0)
    x0 = torch.zeros(*mask.shape, 3, device=device, dtype=dtype)
    return x0 * mask.unsqueeze(-1)


def subtract_com(
    positions: torch.Tensor,
    atom_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Subtract per-sample center of mass from atom positions.

    Parameters
    ----------
    positions : (B, N, 3) atom coordinates.
    atom_mask : (B, N) boolean/float mask with 1 for real atoms, 0 for padding.
        If None, all atoms are real.

    Returns
    -------
    (B, N, 3) COM-subtracted positions.
    """
    if atom_mask is None:
        com = positions.mean(dim=1, keepdim=True)
    else:
        mask_bn = _expand_atom_mask_for_coords(atom_mask, positions)
        mask = mask_bn.unsqueeze(-1).to(positions.dtype)  # (B, N, 1)
        n_real = mask.sum(dim=1, keepdim=True).clamp(min=1.0)  # (B, 1, 1)
        com = (positions * mask).sum(dim=1, keepdim=True) / n_real
    return positions - com


# ---------------------------------------------------------------------------
# Schedule factory + Euler-Maruyama SDE integration
# ---------------------------------------------------------------------------

OracleControlMode = Literal["none", "true_x1", "model_endpoint"]


def bridge_stochastic_ladder_scale(
    step: int,
    n_steps: int,
    *,
    min_scale: float = 0.0,
    max_scale: float = 1.0,
    ramp_fraction: float = 0.5,
) -> float:
    """Gradual diffusion scale for deterministic-first rollout deployment."""
    if n_steps <= 0:
        return float(max_scale)
    ramp_end = max(int(n_steps * float(ramp_fraction)), 1)
    step_eff = max(int(step), 0)
    if step_eff >= ramp_end:
        return float(max_scale)
    frac = float(step_eff) / float(ramp_end)
    lo = float(min_scale)
    hi = float(max_scale)
    return lo + (hi - lo) * frac


def _h1_from_controller(
    controller: "torch.nn.Module",
    schedule: AdjointNoiseSchedule,
    device: torch.device,
) -> float:
    """Return EDM ``h1`` from ``controller`` or the schedule at ``t=1``."""
    raw = getattr(controller, "module", controller)
    return float(
        getattr(
            raw,
            "h1",
            schedule.h(torch.tensor([1.0], device=device)).item(),
        )
    )


def _sigma_edm_for_controller(
    t: torch.Tensor,
    schedule: AdjointNoiseSchedule,
    controller: "torch.nn.Module",
) -> torch.Tensor:
    """Map adjoint time ``t`` to EDM noise level for ``controller(x_t, sigma)``."""
    from tps_cofolding.core.inference.edm_sampler import sigma_edm_at_t

    h1 = _h1_from_controller(controller, schedule, t.device)
    return sigma_edm_at_t(t, schedule, h1)


def resolve_coupled_bridge_x0(
    x1: torch.Tensor,
    *,
    x0: torch.Tensor | None = None,
    source: Any | None = None,
    atom_mask: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor | None:
    """Resolve bridge endpoint ``X_0`` for coupled RAM/BM training.

    Priority: explicit ``x0`` (replay buffer) → fresh ``source.sample()``
    → ``None`` (memoryless ``X_0=0`` fallback in ``sample_posterior``).
    """
    if x0 is not None:
        x0_use = x0.to(device=x1.device, dtype=x1.dtype)
        if x0_use.shape[0] != x1.shape[0]:
            if x0_use.shape[0] == 1:
                x0_use = x0_use.expand(x1.shape[0], -1, -1)
            else:
                raise ValueError(
                    f"x0 batch {x0_use.shape[0]} != x1 batch {x1.shape[0]}",
                )
        x0_use = subtract_com(x0_use, atom_mask)
        if atom_mask is not None:
            m_bn = _expand_atom_mask_for_coords(atom_mask, x0_use)
            x0_use = x0_use * m_bn.unsqueeze(-1).to(x0_use.dtype)
        return x0_use
    if source is not None:
        x0 = source.sample(
            batch_size=x1.shape[0],
            n_atoms=x1.shape[1],
            atom_mask=atom_mask,
            device=x1.device,
            dtype=x1.dtype,
            generator=generator,
            x1=x1,
        )
        x0 = subtract_com(x0, atom_mask)
        if atom_mask is not None:
            m_bn = _expand_atom_mask_for_coords(atom_mask, x0)
            x0 = x0 * m_bn.unsqueeze(-1).to(x0.dtype)
        return x0
    return None


def resolve_independent_coupling_x0(
    x1: torch.Tensor,
    *,
    source: Any,
    atom_mask: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Draw ``X_0 ~ p_prior`` independently of rollout terminal ``X_1`` (BMS coupling).

    Always samples a fresh prior draw from ``source``, ignoring any joint rollout
    ``x0`` stored in the replay buffer.
    """
    if source is None:
        raise ValueError("BMS independent coupling requires a configured source")
    x0 = source.sample(
        batch_size=x1.shape[0],
        n_atoms=x1.shape[1],
        atom_mask=atom_mask,
        device=x1.device,
        dtype=x1.dtype,
        generator=generator,
    )
    x0 = subtract_com(x0, atom_mask)
    if atom_mask is not None:
        m_bn = _expand_atom_mask_for_coords(atom_mask, x0)
        x0 = x0 * m_bn.unsqueeze(-1).to(x0.dtype)
    return x0


def bms_source_noise_weight(
    sigma: torch.Tensor,
    *,
    schedule: AdjointNoiseSchedule,
    h1: float,
) -> torch.Tensor:
    """BMS noise-prediction weight ``omega(sigma) = kappa(t) / beta_sigma^2``.

    Paper appendix ``Loss weighting and numerical stability``; stabilizes the
    source end of the sigma ladder when using the standard-``xi`` target.

    Parameters
    ----------
    sigma:
        EDM noise levels, shape ``(B,)``.
    schedule:
        Adjoint noise schedule.
    h1:
        Source scale ``sqrt(kappa_{1|0})``.

    Returns
    -------
    omega:
        Positive per-sample weights, shape ``(B,)``.
    """
    from tps_cofolding.core.bridge_schedule_state import (  # noqa: PLC0415
        a_from_sigma,
        sigma_sde_from_sigma,
    )

    sigma_fp = sigma.reshape(-1).to(dtype=torch.float32)
    a = a_from_sigma(sigma_fp, h1)
    kappa_t = (a * float(h1) ** 2).clamp(min=0.0)
    beta = sigma_sde_from_sigma(sigma_fp, schedule, h1).clamp(min=1e-12)
    return (kappa_t / beta.pow(2)).to(dtype=sigma.dtype)


def recover_nabla_energy_memoryless(
    nabla_g: torch.Tensor,
    x1: torch.Tensor,
    schedule: AdjointNoiseSchedule,
    tau: float,
) -> torch.Tensor:
    """Recover raw ``nabla E(X_1)`` from memoryless replay-buffer ``nabla_g``.

    Inverts :func:`~tps_cofolding.training.adjoint_matching_loss.terminal_cost_gradient`
    when ``nabla_g = -X_1 / h(1)^2 + nabla_E / tau`` (no corrector).

    Parameters
    ----------
    nabla_g:
        Terminal adjoint stored in the replay buffer, shape ``(B, N, 3)``.
    x1:
        Terminal structures, shape ``(B, N, 3)``.
    schedule:
        Adjoint noise schedule (uses ``h(1)`` as ``sigma_max_ram``).
    tau:
        Temperature used when ``nabla_g`` was built.

    Returns
    -------
    nabla_e:
        Raw energy gradient ``nabla E(X_1)``, shape ``(B, N, 3)``.
    """
    if tau is None or not (float(tau) > 0):
        raise ValueError(f"tau must be a positive float, got {tau!r}")
    t1 = torch.ones((), device=x1.device, dtype=x1.dtype)
    h1_sq = schedule.h(t1).to(x1.dtype).pow(2).clamp(min=1e-12)
    base_term = -x1 / h1_sq
    return (nabla_g - base_term) * float(tau)


def bms_effective_adjoint(
    x0: torch.Tensor,
    x1: torch.Tensor,
    x_t: torch.Tensor,
    nabla_e: torch.Tensor,
    *,
    sigma: torch.Tensor,
    schedule: AdjointNoiseSchedule,
    h1: float,
    tau: float,
    variant: Literal["standard", "alt"] = "alt",
    control_variate_nn: torch.Tensor | None = None,
) -> torch.Tensor:
    """Closed-form BMS terminal adjoint ``a_1`` for Option-B head training.

    Computes the effective endpoint adjoint that replaces the ASBS corrector
    ``h_phi`` under independent coupling (arXiv:2603.00530).  The RAM/BMS head
    uses ``X_1^* = X_t - kappa_{1|t} a_1``.

    Parameters
    ----------
    x0, x1, x_t:
        Source, data, and bridge states, shape ``(B, N, 3)``.
    nabla_e:
        Energy gradient ``nabla E(X_1)``, shape ``(B, N, 3)``.
    sigma:
        EDM noise levels ``(B,)``.
    schedule:
        Adjoint noise schedule (for consistency with sigma helpers).
    h1:
        Source scale ``sqrt(kappa_{1|0})``.
    tau:
        Temperature scaling energy gradients.
    variant:
        ``"standard"`` uses the TSI forward-score target; ``"alt"`` uses the
        bounded alternative-``xi`` characterization (recommended default).
    control_variate_nn:
        Optional learned ``NN_phi(t)`` per batch element, shape ``(B,)``.  When
        set, uses the boundary-safe ``xi^phi`` coefficients from the BMS paper.

    Returns
    -------
    a1:
        Terminal adjoint, shape ``(B, N, 3)``.
    """
    from tps_cofolding.core.bridge_schedule_state import a_from_sigma  # noqa: PLC0415
    from tps_cofolding.training.bms_control_variate import (  # noqa: PLC0415
        control_variate_coefficients,
    )

    h1_sq = float(h1) ** 2
    tau_eff = max(float(tau), 1e-30)
    a = a_from_sigma(sigma, h1).view(-1, 1, 1).to(x_t.dtype)
    energy_term = nabla_e / tau_eff

    if control_variate_nn is not None and variant == "alt":
        raise ValueError(
            "bms_effective_adjoint: learned control variate requires "
            "variant='standard', not 'alt'",
        )

    if control_variate_nn is not None:
        gamma = a.reshape(x0.shape[0]).to(dtype=x_t.dtype)
        nn = control_variate_nn.reshape(-1).to(dtype=x_t.dtype)
        prior_coef, target_coef = control_variate_coefficients(gamma, nn)
        prior_coef = prior_coef.view(-1, 1, 1)
        target_coef = target_coef.view(-1, 1, 1)
        prior_part = prior_coef * x0 / h1_sq
        energy_part = target_coef * energy_term
    else:
        prior_part = x0 / h1_sq
        energy_part = energy_term

    if variant == "standard":
        forward_part = (x0 - x_t) / (a.clamp(min=1e-12) * h1_sq)
        a1 = energy_part + prior_part + forward_part
    elif variant == "alt":
        terminal_part = (x0 - x1) / h1_sq
        if control_variate_nn is not None:
            a1 = prior_part + energy_part + terminal_part
        else:
            a1 = a * prior_part + a * energy_term + terminal_part
    else:
        raise ValueError(f"bms_effective_adjoint: unknown variant {variant!r}")

    return a1


def bms_xi_drift(
    x0: torch.Tensor,
    x1: torch.Tensor,
    x_t: torch.Tensor,
    nabla_e: torch.Tensor,
    *,
    sigma: torch.Tensor,
    schedule: AdjointNoiseSchedule,
    h1: float,
    tau: float,
    variant: Literal["standard", "alt"] = "alt",
    control_variate_nn: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return ``beta_sigma^{-1} xi`` (path-dependent drift divided by diffusion).

    Consistent with :func:`bms_effective_adjoint` via
    ``beta^{-1} xi = -a_1``.
    """
    a1 = bms_effective_adjoint(
        x0,
        x1,
        x_t,
        nabla_e,
        sigma=sigma,
        schedule=schedule,
        h1=h1,
        tau=tau,
        variant=variant,
        control_variate_nn=control_variate_nn,
    )
    return -a1


def _resolve_ram_bridge_state(
    B: int,
    x1: torch.Tensor,
    schedule: AdjointNoiseSchedule,
    controller: "torch.nn.Module",
    *,
    sigma_override: torch.Tensor | None = None,
    x0: torch.Tensor | None = None,
    x_t_override: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Return ``(sigma, t, x_t, h1)`` for RAM loss at bridge state ``sigma``."""
    from tps_cofolding.core.bridge_schedule_state import bridge_state_from_sigma
    from tps_cofolding.core.inference.edm_sampler import sigma_edm_at_t

    device = x1.device
    h1 = _h1_from_controller(controller, schedule, device)
    if sigma_override is not None:
        sigma = sigma_override.to(device=device, dtype=torch.float32).reshape(-1)
        if sigma.shape[0] != B:
            raise ValueError(
                f"sigma_override batch {sigma.shape[0]} != x1 batch {B}",
            )
    else:
        t_sample = torch.rand(B, device=device, generator=generator)
        sigma = sigma_edm_at_t(t_sample, schedule, h1)
    state = bridge_state_from_sigma(sigma, schedule, h1)
    t = state.t.to(device=device, dtype=torch.float32)
    if x_t_override is not None:
        x_t = x_t_override.to(device=device, dtype=x1.dtype)
        if x_t.shape[0] != B:
            raise ValueError(
                f"x_t_override batch {x_t.shape[0]} != x1 batch {B}",
            )
    else:
        x_t = schedule.sample_posterior(
            t.to(device=x1.device, dtype=x1.dtype),
            x1,
            x0=x0,
            generator=generator,
        )
    return sigma, t, x_t, h1


def _rectified_flow_bridge_std(
    schedule: AdjointNoiseSchedule,
    t: float | torch.Tensor,
    sigma_max: float,
    *,
    terminal_diffusion_anneal: bool = True,
) -> float:
    """Bridge-noise std at time ``t`` derived from the schedule's interpolation.

    Uses the documented bridge-posterior std ``r_t = sigma_max * sqrt(a_t (1 - a_t))``
    where ``a_t = schedule.bridge_interp_coeff(t)`` (see
    :meth:`AdjointNoiseSchedule.bridge_interp_coeff`).  This generalizes the
    previous ``sqrt(t (1 - t))`` form, which is only correct for a *linear*
    schedule (``a_t = t``) and biases the injected noise for any non-linear
    (e.g. geometric) schedule.  The optional terminal anneal factor
    ``sqrt(1 - a_t)`` drives the diffusion to zero as ``t -> 1``.
    """
    t_tensor = torch.as_tensor(t, dtype=torch.float64).reshape(1)
    a_t = float(schedule.bridge_interp_coeff(t_tensor).clamp(min=0.0, max=1.0).item())
    std = float(sigma_max) * math.sqrt(max(a_t * (1.0 - a_t), 0.0))
    if terminal_diffusion_anneal:
        std *= math.sqrt(max(1.0 - a_t, 0.0))
    return std


def rectified_flow_rollout(
    controller: "torch.nn.Module",
    x0: torch.Tensor,
    n_steps: int,
    *,
    atom_mask: torch.Tensor | None = None,
    network_condition_kwargs: dict | None = None,
    device: torch.device | None = None,
    sigma_max: float = 32.0,
    stochastic: bool = True,
    terminal_diffusion_anneal: bool = True,
) -> torch.Tensor:
    """Integrate rectified-flow ODE/SDE from Gaussian ``x0`` at ``t=0`` to ``t=1``.

    ODE: ``dx = v_theta(x_t, t) dt``.
    SDE: adds bridge-variance noise ``sigma_max * sqrt(t(1-t)*dt)`` with terminal anneal.
    """
    if device is None:
        device = x0.device
    times = torch.linspace(0.0, 1.0, n_steps + 1, device=device, dtype=x0.dtype)
    x_t = x0.clone()
    mask_3d = atom_mask.unsqueeze(-1).to(x_t.dtype) if atom_mask is not None else None

    with torch.no_grad():
        for i in range(len(times) - 1):
            t_i = times[i]
            dt = float((times[i + 1] - times[i]).item())
            t_batch = t_i.expand(x_t.shape[0])
            raw_ctrl = getattr(controller, "module", controller)
            schedule_rf = getattr(raw_ctrl, "schedule", None)
            if schedule_rf is None:
                raise ValueError(
                    "rectified_flow_rollout requires controller with .schedule",
                )
            sigma_batch = _sigma_edm_for_controller(t_batch, schedule_rf, controller)
            v = controller(
                x_t,
                sigma_batch,
                atom_mask=atom_mask,
                network_condition_kwargs=network_condition_kwargs,
            )
            if stochastic:
                bridge_std = _rectified_flow_bridge_std(
                    schedule_rf,
                    float(t_i.item()),
                    sigma_max,
                    terminal_diffusion_anneal=terminal_diffusion_anneal,
                )
                noise = torch.randn_like(x_t)
                if mask_3d is not None:
                    noise = noise * mask_3d
                x_t = x_t + v * dt + bridge_std * math.sqrt(dt) * noise
            else:
                x_t = x_t + v * dt
            x_t = subtract_com(x_t, atom_mask)
            if mask_3d is not None:
                x_t = x_t * mask_3d
    return x_t


# Paper RAM loss (control field, reciprocal bridge sampling)
# ---------------------------------------------------------------------------


def _attach_sample_weight_diag(
    diag: dict[str, float | bool | torch.Tensor],
    sample_weights: torch.Tensor,
    *,
    log_diagnostics: bool = True,
) -> None:
    """Attach OPES/IS weight summary stats, guarding empty tensors."""
    if not log_diagnostics:
        return
    w = sample_weights.detach().float().reshape(-1)
    if w.numel() == 0:
        diag["weights_empty"] = True
        return
    diag["weight_mean"] = float(w.mean().item())
    diag["weight_min"] = float(w.min().item())
    diag["weight_max"] = float(w.max().item())


def _reduce_per_sample_ram_loss(
    per_sample: torch.Tensor,
    sample_weights: torch.Tensor | None,
) -> torch.Tensor:
    """Importance-weighted RAM loss; empty weights fall back to uniform mean."""
    if sample_weights is None:
        return 0.5 * per_sample.mean()
    w = sample_weights.to(per_sample.device, non_blocking=True).float().reshape(-1)
    if w.numel() == 0:
        return 0.5 * per_sample.mean()
    w = w / w.sum().clamp(min=1e-12)
    return 0.5 * (per_sample * w).sum()


def reciprocal_adjoint_matching_loss_endpoint_mse(
    controller: "torch.nn.Module",
    x1: torch.Tensor,
    nabla_g: torch.Tensor,
    schedule: AdjointNoiseSchedule,
    *,
    max_score_norm: float = 0.0,
    max_score_global_norm: float = 0.0,
    atom_mask: torch.Tensor | None = None,
    network_condition_kwargs: dict | None = None,
    generator: torch.Generator | None = None,
    symmetry: "AdjointSymmetryConfig | None" = None,
    sample_weights: torch.Tensor | None = None,
    sigma_override: torch.Tensor | None = None,
    x0: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """RAM loss as endpoint MSE with bridge prefactor ``p_t = σ_t/κ_{1|t}``.

    With ``u_θ = p_t (x_θ - X_t)``, the control-form RAM objective
    ``||u_θ + σ_t a_1||²`` with ``λ_t = 1/p_t²`` collapses to plain endpoint MSE:

        L = (1/2) E[ || x_θ(X_t, t) - (X_t - κ_{1|t} a_1) ||² ]

    where ``a_1 = ∇E(X_1) + h_φ(X_1)`` is passed as ``nabla_g``.
    """
    from tps_cofolding.training.bm_denoiser import denoiser_x_hat_for_bm as _denoiser_x_hat_for_bm
    from tps_cofolding.training.adjoint_matching_loss import clamp_terminal_gradient_vectors

    B = x1.shape[0]
    x1_sg = x1.detach()
    target = nabla_g.detach()

    if max_score_norm > 0:
        target = clamp_terminal_gradient_vectors(
            target, max_score_norm, atom_mask=atom_mask,
        )
    if max_score_global_norm > 0:
        flat = target.view(B, -1)
        global_norms = flat.norm(dim=-1, keepdim=True).clamp(min=1e-30)
        scale = torch.where(
            global_norms > max_score_global_norm,
            max_score_global_norm / global_norms,
            torch.ones_like(global_norms),
        )
        target = (flat * scale).view_as(target)
    target = subtract_com(target, atom_mask)
    if atom_mask is not None:
        target = target * atom_mask.unsqueeze(-1).to(target.dtype)

    sigma, t, x_t, _h1 = _resolve_ram_bridge_state(
        B,
        x1_sg,
        schedule,
        controller,
        sigma_override=sigma_override,
        x0=x0,
        generator=generator,
    )
    x_t = subtract_com(x_t, atom_mask)
    if atom_mask is not None:
        x_t = x_t * atom_mask.unsqueeze(-1).to(x_t.dtype)

    fp32_ctx = (
        torch.amp.autocast("cuda", enabled=False)
        if x1.is_cuda
        else contextlib.nullcontext()
    )
    with fp32_ctx:
        _, x_theta_raw = controller(
            x_t,
            sigma,
            atom_mask=atom_mask,
            network_condition_kwargs=network_condition_kwargs,
            return_x1_hat=True,
        )
        x_theta = _denoiser_x_hat_for_bm(controller, x_theta_raw)

        kappa_1t = schedule.kappa_1_given_t(t).view(-1, 1, 1).to(x_theta.dtype)
        x_target = x_t - kappa_1t * target
        if atom_mask is not None:
            x_target = x_target * atom_mask.unsqueeze(-1).to(x_target.dtype)

        residual = x_theta - x_target
        if atom_mask is not None:
            mask_3d = atom_mask.unsqueeze(-1).to(residual.dtype)
            residual = residual * mask_3d
            n_atoms = atom_mask.sum(dim=1).clamp(min=1).float()
            per_sample = (residual ** 2).sum(dim=(1, 2)) / (n_atoms * 3.0)
        else:
            per_sample = (residual ** 2).mean(dim=(1, 2))

        if sample_weights is not None:
            loss = _reduce_per_sample_ram_loss(per_sample, sample_weights)
        else:
            loss = 0.5 * per_sample.mean()

        diag: dict[str, float | torch.Tensor] = {
            "ram_loss": loss.detach(),
            "x_theta_rms": x_theta.detach().norm(dim=-1).mean(),
            "x_target_rms": x_target.detach().norm(dim=-1).mean(),
            "endpoint_err_rms": residual.detach().norm(dim=-1).mean(),
            "target_rms": target.norm(dim=-1).mean(),
            "t_mean": t.mean(),
            "is_t_values": t.detach(),
            "is_per_sample_loss": per_sample.detach(),
        }
        with torch.no_grad():
            diag["ram_loss_raw"] = 0.5 * per_sample.mean().detach()
            if sample_weights is not None:
                diag["ram_loss_unbiased"] = loss.detach()
            else:
                diag["ram_loss_unbiased"] = diag["ram_loss"]

    if sample_weights is not None:
        _attach_sample_weight_diag(diag, sample_weights)
    return loss, diag


def _apply_bms_precond_training_context(
    controller: "torch.nn.Module",
    *,
    x1: torch.Tensor,
    nabla_e: torch.Tensor,
    x_t: torch.Tensor,
    a1: torch.Tensor,
    sigma: torch.Tensor,
    y_t: torch.Tensor,
    kappa_1t: torch.Tensor,
    h1: float,
    sigma_data: float,
    atom_mask: torch.Tensor | None,
    tau: float,
    tracker: Any | None,
    config: Any | None,
    loss_mode: str = "bms",
) -> dict[str, float]:
    """Update BMS preconditioning EMAs and set controller forward kwargs (Mode B)."""
    from tps_cofolding.core.preconditioning import (
        bms_target_residual_rms_sq,
        estimate_c_xg_batch,
        karras_coeffs_bms,
    )

    raw_ctrl = getattr(controller, "module", controller)
    diag: dict[str, float] = {}
    if tracker is None or config is None:
        raw_ctrl._bms_precond_forward_kwargs = {}
        return diag

    if bool(getattr(config, "estimate_stats", False)):
        c_xg_batch = estimate_c_xg_batch(x1, nabla_e / max(float(tau), 1e-30), atom_mask)
        tracker.update_c_xg(c_xg_batch, alpha=float(config.c_xg_ema_alpha))
        diag["bms_c_xg_batch"] = float(c_xg_batch)

    c_xg = tracker.c_xg_used() if config.uses_covariance() else 0.0
    c_out_mode = str(config.c_out_mode)
    empirical_c_out = (
        tracker.c_out_for_sigma(sigma) if config.uses_empirical_c_out() else None
    )
    raw_ctrl._bms_precond_forward_kwargs = {
        "c_xg": float(c_xg),
        "c_out_mode": c_out_mode,
        "empirical_c_out": empirical_c_out,
    }
    diag["bms_c_xg_ema"] = float(c_xg)

    if config.uses_empirical_c_out() and bool(getattr(config, "estimate_stats", False)):
        batch_size = x_t.shape[0]
        co = karras_coeffs_bms(
            sigma.reshape(-1),
            h1=float(h1),
            sigma_data=float(sigma_data),
            c_xg=float(c_xg),
            c_out_mode="min",
        )
        c_skip = co.c_skip.view(batch_size, 1, 1).to(x_t.dtype)
        if str(loss_mode).lower() == "bm":
            endpoint = x1
        else:
            endpoint = x_t - kappa_1t.reshape(batch_size, 1, 1).to(x_t.dtype) * a1
        residual = endpoint - c_skip * y_t
        rms_sq = bms_target_residual_rms_sq(residual, atom_mask)
        tracker.update_c_out(sigma, rms_sq, alpha=float(config.c_out_ema_alpha))

    if bool(getattr(config, "log_stats", False)):
        if config.uses_empirical_c_out() and empirical_c_out is not None:
            diag["bms_c_out_empirical_mean"] = float(empirical_c_out.mean().item())
    return diag


def _resolve_bms_control_precond_config(raw: Any | None) -> Any:
    from tps_cofolding.training.bms_precond_stats import BmsControlPrecondConfig

    return BmsControlPrecondConfig.resolve_for_head_mode(
        raw if isinstance(raw, (dict, BmsControlPrecondConfig)) else None,
        karras_head_mode="bms_control",
    )


def _bms_control_precond_head_loss(
    controller: "torch.nn.Module",
    x1_sg: torch.Tensor,
    nabla_e: torch.Tensor,
    schedule: AdjointNoiseSchedule,
    *,
    x_t: torch.Tensor,
    sigma: torch.Tensor,
    h1: float,
    bridge_state: Any,
    atom_mask: torch.Tensor | None,
    network_condition_kwargs: dict | None,
    sample_weights: torch.Tensor | None,
    x0: torch.Tensor | None,
    self_conditioning_enabled: bool,
    self_conditioning_dropout: float,
    damping_eta: float,
    ipf_damping_snapshot: "IpDampingSnapshot | None",
    bms_control_precond_tracker: Any | None,
    bms_control_precond_config: Any | None,
    bms_xi_variant: str,
    control_variate_nn: torch.Tensor | None,
    tau_for_precond: float,
    u_prev: torch.Tensor | None = None,
    is_offpolicy_row: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float | torch.Tensor]]:
    """Scaled-control head loss for ``karras_head_mode='bms_control'``."""
    from tps_cofolding.core.bms_scaled_control_loss import bms_scaled_control_training_step

    precond_cfg = _resolve_bms_control_precond_config(bms_control_precond_config)
    return bms_scaled_control_training_step(
        controller,
        x1_sg,
        nabla_e,
        schedule,
        x_t=x_t,
        sigma=sigma,
        h1=float(h1),
        bridge_state=bridge_state,
        atom_mask=atom_mask,
        network_condition_kwargs=network_condition_kwargs,
        sample_weights=sample_weights,
        x0=x0,
        precond_cfg=precond_cfg,
        tracker=bms_control_precond_tracker,
        bms_xi_variant=bms_xi_variant,
        tau=float(tau_for_precond),
        control_variate_nn=control_variate_nn,
        damping_eta=float(damping_eta),
        u_prev=u_prev,
        self_conditioning_enabled=self_conditioning_enabled,
        self_conditioning_dropout=self_conditioning_dropout,
        ipf_damping_snapshot=ipf_damping_snapshot,
        is_offpolicy_row=is_offpolicy_row,
    )


def _bms_control_precond_head_ram_loss(
    controller: "torch.nn.Module",
    x1_sg: torch.Tensor,
    nabla_e: torch.Tensor,
    schedule: AdjointNoiseSchedule,
    *,
    x_t: torch.Tensor,
    sigma: torch.Tensor,
    h1: float,
    bridge_state: Any,
    atom_mask: torch.Tensor | None,
    network_condition_kwargs: dict | None,
    sample_weights: torch.Tensor | None,
    x0: torch.Tensor | None,
    self_conditioning_enabled: bool,
    self_conditioning_dropout: float,
    damping_eta: float,
    ipf_damping_snapshot: "IpDampingSnapshot | None",
    bms_control_precond_tracker: Any | None,
    bms_control_precond_config: Any | None,
    bms_xi_variant: str,
    control_variate_nn: torch.Tensor | None,
    tau_for_precond: float,
    u_prev: torch.Tensor | None = None,
    is_offpolicy_row: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float | torch.Tensor]]:
    """Deprecated alias for :func:`_bms_control_precond_head_loss`."""
    return _bms_control_precond_head_loss(
        controller,
        x1_sg,
        nabla_e,
        schedule,
        x_t=x_t,
        sigma=sigma,
        h1=h1,
        bridge_state=bridge_state,
        atom_mask=atom_mask,
        network_condition_kwargs=network_condition_kwargs,
        sample_weights=sample_weights,
        x0=x0,
        self_conditioning_enabled=self_conditioning_enabled,
        self_conditioning_dropout=self_conditioning_dropout,
        damping_eta=damping_eta,
        ipf_damping_snapshot=ipf_damping_snapshot,
        bms_control_precond_tracker=bms_control_precond_tracker,
        bms_control_precond_config=bms_control_precond_config,
        bms_xi_variant=bms_xi_variant,
        control_variate_nn=control_variate_nn,
        tau_for_precond=tau_for_precond,
        u_prev=u_prev,
        is_offpolicy_row=is_offpolicy_row,
    )


def reciprocal_adjoint_matching_loss_precond_head_fast(
    controller: "torch.nn.Module",
    x1: torch.Tensor,
    nabla_g: torch.Tensor,
    schedule: AdjointNoiseSchedule,
    *,
    max_score_norm: float = 0.0,
    max_score_global_norm: float = 0.0,
    atom_mask: torch.Tensor | None = None,
    network_condition_kwargs: dict | None = None,
    generator: torch.Generator | None = None,
    symmetry: "AdjointSymmetryConfig | None" = None,
    sample_weights: torch.Tensor | None = None,
    sigma_override: torch.Tensor | None = None,
    sigma_data: float = 16.0,
    x0: torch.Tensor | None = None,
    x_t_override: torch.Tensor | None = None,
    self_conditioning_enabled: bool = False,
    self_conditioning_dropout: float = 0.5,
    damping_eta: float = 0.0,
    ipf_damping_snapshot: "IpDampingSnapshot | None" = None,
    karras_head_mode: str = "boltz_y",
    ram_loss_weighting: str = "none",
    enable_band_diagnostics: bool = False,
    use_compiled_head_loss: bool = True,
    adjoint_builder: "Callable[..., torch.Tensor] | None" = None,
    bms_precond_tracker: Any | None = None,
    bms_precond_config: Any | None = None,
    bms_control_precond_tracker: Any | None = None,
    bms_control_precond_config: Any | None = None,
    bms_xi_variant: str = "alt",
    control_variate_nn: torch.Tensor | None = None,
    nabla_e_for_precond: torch.Tensor | None = None,
    tau_for_precond: float = 1.0,
    is_offpolicy_row: torch.Tensor | None = None,
    offpolicy_endpoint_boltzmann: bool = False,
    x1_star_max_displacement_ang: float | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Preconditioned-head fast RAM loss (``L_RAM,fast``).

    Supervises the implied head output ``F = (x_hat - c_skip x_t) / c_out`` against
    the bridge-aware RAM target ``Y_RAM = (Z_RAM - c_skip x_t) / c_out`` where
    ``Z_RAM = x_t - kappa_{1|t} * a_1``.

    The "fast weight" choice (lambda = 1/(G^2 c_out^2)) cancels the c_out^2 prefactor
    from the control-space RAM loss, leaving only the per-sample importance weight
    (supplied via ``sample_weights`` from the caller).  When ``sample_weights`` is a
    uniform-t importance weight from :func:`~tps_cofolding.training.edm_training_weights.\
uniform_t_importance_weight_sigma`, this loss is equivalent to the full
    ``L_RAM`` under uniform-t training.

    Parameters
    ----------
    controller:
        BoltzAdjointController (or compatible Module).
    x1:
        (B, N, 3) terminal structures (detached from graph).
    nabla_g:
        (B, N, 3) pre-computed terminal adjoint ``a_1 = nabla E(x_1)/tau + h_phi(x_1)``.
    schedule:
        ASBS noise schedule.
    max_score_norm, max_score_global_norm:
        Per-atom and global clamping of ``nabla_g``.
    atom_mask:
        (B, N) real-atom mask.
    network_condition_kwargs:
        Boltz-2 conditioning dict.
    generator:
        For reproducible bridge sampling.
    sample_weights:
        (B,) per-sample weights (importance-corrected). Caller normalizes to sum=1
        via :func:`~tps_cofolding.core.bridge._reduce_per_sample_ram_loss`.
    sigma_override:
        (B,) pre-sampled EDM noise levels; required when using EDM log-normal sampling with
        importance correction (the caller performs sampling via
        :func:`~tps_cofolding.training.bridge_sigma_sampling.sample_bridge_sigmas_with_meta`).
    sigma_data:
        Characteristic data scale for bridge-aware EDM coefficients (default 16.0).

    Returns
    -------
    loss:
        Scalar tensor with gradient.
    diagnostics:
        Dict with keys ``"ram_loss"``, ``"f_rms"``, ``"y_ram_rms"``,
        ``"head_err_rms"``, ``"t_mean"``.
    """
    from tps_cofolding.training.bm_denoiser import denoiser_x_hat_for_bm as _denoiser_x_hat_for_bm  # noqa: PLC0415
    from tps_cofolding.training.adjoint_matching_loss import (  # noqa: PLC0415
        clamp_terminal_gradient_vectors,
    )
    from tps_cofolding.core.bridge_schedule_state import (  # noqa: PLC0415
        bridge_state_from_sigma,
    )
    from tps_cofolding.core.rollout_support.compiled_loss import head_matching_loss_fast  # noqa: PLC0415

    B = x1.shape[0]
    x1_sg = x1.detach()
    a1 = nabla_g.detach()
    _adjoint_builder = adjoint_builder

    if _adjoint_builder is None:
        if max_score_norm > 0:
            a1 = clamp_terminal_gradient_vectors(a1, max_score_norm, atom_mask=atom_mask)
        if max_score_global_norm > 0:
            flat = a1.view(B, -1)
            global_norms = flat.norm(dim=-1, keepdim=True).clamp(min=1e-30)
            scale = torch.where(
                global_norms > max_score_global_norm,
                max_score_global_norm / global_norms,
                torch.ones_like(global_norms),
            )
            a1 = (flat * scale).view_as(a1)
        a1 = subtract_com(a1, atom_mask)
        if atom_mask is not None:
            a1 = a1 * atom_mask.unsqueeze(-1).to(a1.dtype)

    sigma, t, x_t, h1 = _resolve_ram_bridge_state(
        B,
        x1_sg,
        schedule,
        controller,
        sigma_override=sigma_override,
        x0=x0,
        x_t_override=x_t_override,
        generator=generator,
    )
    x_t = subtract_com(x_t, atom_mask)
    if atom_mask is not None:
        x_t = x_t * atom_mask.unsqueeze(-1).to(x_t.dtype)

    if _adjoint_builder is not None:
        x0_for_a1 = x0 if x0 is not None else torch.zeros_like(x_t)
        a1 = _adjoint_builder(x0_for_a1, x1_sg, x_t, sigma, schedule, h1).detach()
        if max_score_norm > 0:
            a1 = clamp_terminal_gradient_vectors(a1, max_score_norm, atom_mask=atom_mask)
        if max_score_global_norm > 0:
            flat = a1.view(B, -1)
            global_norms = flat.norm(dim=-1, keepdim=True).clamp(min=1e-30)
            scale = torch.where(
                global_norms > max_score_global_norm,
                max_score_global_norm / global_norms,
                torch.ones_like(global_norms),
            )
            a1 = (flat * scale).view_as(a1)
        a1 = subtract_com(a1, atom_mask)
        if atom_mask is not None:
            a1 = a1 * atom_mask.unsqueeze(-1).to(a1.dtype)

    bridge_state = bridge_state_from_sigma(sigma, schedule, h1)
    kappa_1t = bridge_state.kappa_1t().view(-1, 1, 1).to(x_t.dtype)
    if x1_star_max_displacement_ang is not None and _adjoint_builder is not None:
        from tps_cofolding.training.bms_loss_mode import clamp_a1_endpoint_displacement

        a1 = clamp_a1_endpoint_displacement(
            a1,
            kappa_1t,
            x1_star_max_displacement_ang,
            atom_mask=atom_mask,
        )
    head_mode = str(karras_head_mode).lower()
    if head_mode == "bms_control":
        nabla_e_src = nabla_e_for_precond if nabla_e_for_precond is not None else nabla_g
        return _bms_control_precond_head_loss(
            controller,
            x1_sg,
            nabla_e_src,
            schedule,
            x_t=x_t,
            sigma=sigma,
            h1=float(h1),
            bridge_state=bridge_state,
            atom_mask=atom_mask,
            network_condition_kwargs=network_condition_kwargs,
            sample_weights=sample_weights,
            x0=x0,
            self_conditioning_enabled=self_conditioning_enabled,
            self_conditioning_dropout=self_conditioning_dropout,
            damping_eta=float(damping_eta),
            ipf_damping_snapshot=ipf_damping_snapshot,
            bms_control_precond_tracker=bms_control_precond_tracker,
            bms_control_precond_config=bms_control_precond_config,
            bms_xi_variant=bms_xi_variant,
            control_variate_nn=control_variate_nn,
            tau_for_precond=float(tau_for_precond),
            is_offpolicy_row=is_offpolicy_row,
        )
    if head_mode not in ("boltz_y", "boltz_y_bms", "eta_bridge", "displacement"):
        raise ValueError(
            f"karras_head_mode must be 'boltz_y', 'boltz_y_bms', 'eta_bridge', or "
            f"'displacement', got {karras_head_mode!r}",
        )
    if head_mode == "eta_bridge" or head_mode == "displacement":
        y_t_for_loss = x_t
    else:
        a_coef = bridge_state.a.view(-1, 1, 1).to(x_t.dtype)
        x0_used = x0 if x0 is not None else torch.zeros_like(x_t)
        y_t_for_loss = (x_t - (1.0 - a_coef) * x0_used) / a_coef.clamp(min=1e-8)

    bms_precond_kw: dict[str, Any] = {}
    precond_diag: dict[str, float] = {}
    if head_mode == "boltz_y_bms" and (
        bms_precond_tracker is not None or bms_precond_config is not None
    ):
        nabla_e_src = (
            nabla_e_for_precond if nabla_e_for_precond is not None else nabla_g
        )
        precond_diag = _apply_bms_precond_training_context(
            controller,
            x1=x1_sg,
            nabla_e=nabla_e_src,
            x_t=x_t,
            a1=a1,
            sigma=sigma,
            y_t=y_t_for_loss,
            kappa_1t=kappa_1t,
            h1=float(h1),
            sigma_data=float(sigma_data),
            atom_mask=atom_mask,
            tau=float(tau_for_precond),
            tracker=bms_precond_tracker,
            config=bms_precond_config,
        )
        bms_precond_kw = dict(
            getattr(getattr(controller, "module", controller), "_bms_precond_forward_kwargs", {})
            or {},
        )

    fp32_ctx = (
        torch.amp.autocast("cuda", enabled=False)
        if x1.is_cuda
        else contextlib.nullcontext()
    )
    with fp32_ctx:
        # Option B: set x0 on controller for recentred y_t = (X_t - (1-a)X_0)/a.
        raw_ctrl = getattr(controller, "module", controller)
        raw_ctrl._x0_for_recentring = x0 if x0 is not None else None

        r_self_cond: torch.Tensor | None = None
        sc_mode = "none"
        if self_conditioning_enabled and self_conditioning_dropout < 1.0:
            use_self_cond = random.random() >= float(self_conditioning_dropout)
            if use_self_cond:
                with torch.no_grad():
                    _, x_hat_first = controller(
                        x_t,
                        sigma,
                        atom_mask=atom_mask,
                        network_condition_kwargs=network_condition_kwargs,
                        return_x1_hat=True,
                        self_cond_mode="none",
                    )
                r_self_cond = x_hat_first.detach()
                sc_mode = "provided"

        _, x_hat_raw = controller(
            x_t,
            sigma,
            atom_mask=atom_mask,
            network_condition_kwargs=network_condition_kwargs,
            return_x1_hat=True,
            r_self_cond=r_self_cond,
            self_cond_mode=sc_mode,
        )
        raw_ctrl._x0_for_recentring = None  # clear after forward
        x_hat = _denoiser_x_hat_for_bm(controller, x_hat_raw)

        loss, head_diag = head_matching_loss_fast(
            x_hat,
            y_t_for_loss,
            sigma,
            mode="ram",
            karras_head_mode=head_mode,  # type: ignore[arg-type]
            h1=float(h1) if head_mode == "boltz_y_bms" else None,
            x1=x1_sg,
            x_t=x_t,
            kappa_1t=kappa_1t,
            a1=a1,
            atom_mask=atom_mask,
            sample_weights=sample_weights,
            sigma_data=float(sigma_data),
            ram_loss_weighting=ram_loss_weighting,  # type: ignore[arg-type]
            use_compile=use_compiled_head_loss,
            enable_band_diagnostics=enable_band_diagnostics,
            c_xg=float(bms_precond_kw.get("c_xg", 0.0)),
            c_out_mode=bms_precond_kw.get("c_out_mode", "min"),
            empirical_c_out=bms_precond_kw.get("empirical_c_out"),
            is_offpolicy_row=is_offpolicy_row,
            offpolicy_endpoint_boltzmann=offpolicy_endpoint_boltzmann,
        )

        # Compute per_sample for diagnostics (needed by _attach_sample_weight_diag)
        with torch.no_grad():
            endpoint_err = x_hat - (x_t - kappa_1t * a1)
            if atom_mask is not None:
                mask_3d = atom_mask.unsqueeze(-1).to(endpoint_err.dtype)
                endpoint_err_masked = endpoint_err * mask_3d
                n_atoms_per_sample = atom_mask.float().sum(dim=1).clamp(min=1.0)
                per_sample = (endpoint_err_masked ** 2).sum(dim=(1, 2)) / (n_atoms_per_sample * 3.0)
            else:
                per_sample = (endpoint_err ** 2).mean(dim=(1, 2))

        head_err_rms = head_diag["head_err_rms"]
        f_target_rms = head_diag["f_target_rms"]
        diag: dict[str, float | torch.Tensor] = {
            "ram_loss": loss.detach(),
            "f_rms": head_diag["f_theta_rms"],
            "f_theta_rms": head_diag["f_theta_rms"],
            "f_target_rms": f_target_rms,
            "y_ram_rms": f_target_rms,
            "head_err_rms": head_err_rms,
            "coord_err_rms": head_diag["endpoint_err_rms"],
            "c_out_mean": head_diag["c_out_mean"],
            "sigma_mean": head_diag["sigma_mean"],
            "t_mean": bridge_state.t.mean().detach(),
            "asbs_stage": "am",
            # ASBS trainer / wandb expect control-field RMS keys; map head-space
            # errors for precond_head_fast (analogous to BM control_err_rms).
            "u_rms": head_err_rms,
            "normalized_u_rms": head_err_rms,
            "target_rms": f_target_rms,
            "sigma_values": sigma.detach(),
            "is_t_values": sigma.detach(),  # backward-compat alias (consumers expect is_t_values)
            "is_per_sample_loss": per_sample.detach(),
            "x_t": x_t.detach(),
        }
        diag.update(precond_diag)
        if "f_target_bm_rms" in head_diag:
            diag["f_target_bm_rms"] = head_diag["f_target_bm_rms"]
            diag["f_target_ram_vs_bm_rms"] = head_diag["f_target_ram_vs_bm_rms"]
        if "ram_sigma_scale_mean" in head_diag:
            diag["ram_sigma_scale_mean"] = head_diag["ram_sigma_scale_mean"]
        for key, value in head_diag.items():
            if key.startswith(("head_err_rms_band_", "ram_sigma_scale_band_")):
                diag[key] = value
        diag["x_hat"] = x_hat.detach()

        if (
            float(damping_eta) > 0.0
            and ipf_damping_snapshot is not None
            and ipf_damping_snapshot.has_snapshot
        ):
            from tps_cofolding.training.asbs_ipf_damping import ipf_damping_ram_loss  # noqa: PLC0415

            with ipf_damping_snapshot.swapped_in():
                _, x_hat_ref_raw = controller(
                    x_t,
                    sigma,
                    atom_mask=atom_mask,
                    network_condition_kwargs=network_condition_kwargs,
                    return_x1_hat=True,
                    r_self_cond=r_self_cond,
                    self_cond_mode=sc_mode,
                )
                x_hat_ref = _denoiser_x_hat_for_bm(controller, x_hat_ref_raw)
            damp_loss, damp_diag = ipf_damping_ram_loss(
                x_hat,
                x_hat_ref,
                eta=float(damping_eta),
                atom_mask=atom_mask,
                sample_weights=sample_weights,
            )
            loss = loss + damp_loss
            diag.update(damp_diag)

        with torch.no_grad():
            diag["ram_loss_raw"] = 0.5 * per_sample.mean().detach()
            diag["ram_loss_unbiased"] = loss.detach()

            from tps_cofolding.training.asbs_target_diagnostics import (  # noqa: PLC0415
                attach_ram_endpoint_target_diagnostics,
            )

            attach_ram_endpoint_target_diagnostics(
                diag,
                x_t=x_t,
                x1=x1_sg,
                a1=a1,
                kappa_1t=kappa_1t,
                atom_mask=atom_mask,
                sigma=sigma,
                enable_band_diagnostics=enable_band_diagnostics,
            )

            if enable_band_diagnostics:
                # Per-sigma-band loss binning on GPU (avoids full tensor .cpu() sync).
                band_edges = sigma.new_tensor([0.03, 0.3, 1.0, 5.0, 20.0, 1.0e30])
                band_idx = torch.bucketize(sigma.detach().float(), band_edges) - 1
                for band_id in range(5):
                    band_mask = band_idx == band_id
                    if band_mask.any():
                        diag[f"ram_loss_band_{band_id}"] = float(
                            0.5 * per_sample[band_mask].mean().item()
                        )
                        diag[f"ram_sigma_band_{band_id}_count"] = int(
                            band_mask.sum().item()
                        )

    if sample_weights is not None:
        _attach_sample_weight_diag(diag, sample_weights, log_diagnostics=enable_band_diagnostics)
    return loss, diag


def bridge_matching_sampler_loss(
    controller: "torch.nn.Module",
    x1: torch.Tensor,
    nabla_e: torch.Tensor,
    schedule: AdjointNoiseSchedule,
    *,
    max_score_norm: float = 0.0,
    max_score_global_norm: float = 0.0,
    atom_mask: torch.Tensor | None = None,
    network_condition_kwargs: dict | None = None,
    generator: torch.Generator | None = None,
    sample_weights: torch.Tensor | None = None,
    sigma_override: torch.Tensor | None = None,
    sigma_data: float = 16.0,
    x0: torch.Tensor | None = None,
    x_t_override: torch.Tensor | None = None,
    self_conditioning_enabled: bool = False,
    self_conditioning_dropout: float = 0.5,
    damping_eta: float = 0.0,
    ipf_damping_snapshot: "IpDampingSnapshot | None" = None,
    karras_head_mode: str = "boltz_y",
    ram_loss_weighting: str = "none",
    enable_band_diagnostics: bool = False,
    use_compiled_head_loss: bool = True,
    tau: float = 1.0,
    bms_xi_variant: str = "alt",
    bms_source_weight: bool = False,
    control_variate_nn: torch.Tensor | None = None,
    bms_precond_tracker: Any | None = None,
    bms_precond_config: Any | None = None,
    bms_control_precond_tracker: Any | None = None,
    bms_control_precond_config: Any | None = None,
    is_offpolicy_row: torch.Tensor | None = None,
    offpolicy_endpoint_boltzmann: bool = False,
    x1_star_max_displacement_ang: float | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """BMS precond-head loss with closed-form independent-coupling adjoint.

    Mirrors :func:`reciprocal_adjoint_matching_loss_precond_head_fast` but builds
    ``a_1`` from :func:`bms_effective_adjoint` instead of a learned corrector.
    """
    variant = str(bms_xi_variant).lower()
    if variant not in ("standard", "alt"):
        raise ValueError(f"bms_xi_variant must be 'standard' or 'alt', got {bms_xi_variant!r}")

    tau_eff = max(float(tau), 1e-30)
    cv_nn = control_variate_nn

    def _bms_adjoint_builder(
        x0_b: torch.Tensor,
        x1_b: torch.Tensor,
        x_t_b: torch.Tensor,
        sigma_b: torch.Tensor,
        sched: AdjointNoiseSchedule,
        h1_b: float,
    ) -> torch.Tensor:
        return bms_effective_adjoint(
            x0_b,
            x1_b,
            x_t_b,
            nabla_e,
            sigma=sigma_b,
            schedule=sched,
            h1=h1_b,
            tau=tau_eff,
            variant=variant,  # type: ignore[arg-type]
            control_variate_nn=cv_nn,
        )

    combined_weights = sample_weights
    if bms_source_weight:
        if sigma_override is None:
            logger.warning(
                "bms_source_weight=True but sigma_override is None; "
                "noise-prediction weights are not applied",
            )
        else:
            omega = bms_source_noise_weight(
                sigma_override,
                schedule=schedule,
                h1=_h1_from_controller(controller, schedule, x1.device),
            )
            omega = omega / omega.mean().clamp(min=1e-12)
            if combined_weights is not None:
                combined_weights = combined_weights.to(omega.device) * omega
            else:
                combined_weights = omega

    loss, diag = reciprocal_adjoint_matching_loss_precond_head_fast(
        controller,
        x1,
        nabla_e,
        schedule,
        max_score_norm=max_score_norm,
        max_score_global_norm=max_score_global_norm,
        atom_mask=atom_mask,
        network_condition_kwargs=network_condition_kwargs,
        generator=generator,
        sample_weights=combined_weights,
        sigma_override=sigma_override,
        sigma_data=sigma_data,
        x0=x0,
        x_t_override=x_t_override,
        self_conditioning_enabled=self_conditioning_enabled,
        self_conditioning_dropout=self_conditioning_dropout,
        damping_eta=damping_eta,
        ipf_damping_snapshot=ipf_damping_snapshot,
        karras_head_mode=karras_head_mode,
        ram_loss_weighting=ram_loss_weighting,
        enable_band_diagnostics=enable_band_diagnostics,
        use_compiled_head_loss=use_compiled_head_loss,
        adjoint_builder=_bms_adjoint_builder,
        bms_precond_tracker=bms_precond_tracker,
        bms_precond_config=bms_precond_config,
        bms_control_precond_tracker=bms_control_precond_tracker,
        bms_control_precond_config=bms_control_precond_config,
        nabla_e_for_precond=nabla_e,
        tau_for_precond=tau_eff,
        bms_xi_variant=variant,
        control_variate_nn=cv_nn,
        is_offpolicy_row=is_offpolicy_row,
        offpolicy_endpoint_boltzmann=offpolicy_endpoint_boltzmann,
        x1_star_max_displacement_ang=x1_star_max_displacement_ang,
    )
    diag = dict(diag)
    diag["asbs_stage"] = "bms"
    diag["bms_stage"] = "bms"
    diag["bms_loss"] = diag.get("bms_head_loss", diag.get("ram_loss", loss.detach()))
    _ps = diag.get("is_per_sample_loss")
    if _ps is not None:
        _raw = (0.5 * _ps.mean()).detach()
        diag["bms_loss_raw"] = _raw
        diag["bms_loss_unbiased"] = (
            _raw if sample_weights is not None else loss.detach()
        )
    else:
        diag["bms_loss_raw"] = diag.get("ram_loss_raw", loss.detach())
        diag["bms_loss_unbiased"] = diag.get("ram_loss_unbiased", loss.detach())
    diag["bms_f_target_rms"] = diag.get("f_target_rms", torch.tensor(0.0))
    for key, val in list(diag.items()):
        if key.startswith("f_target_rms_band_"):
            suffix = key.removeprefix("f_target_rms_band_")
            diag[f"bms_f_target_rms_band_{suffix}"] = val
    return loss, diag


def t_from_kappa_t0(
    kappa: torch.Tensor,
    schedule: AdjointNoiseSchedule,
) -> torch.Tensor:
    """Invert ``kappa_{t|0} = h(t)^2`` to bridge time ``t``.

    Closed forms for linear and geometric schedules; monotonic bisection otherwise.
    """
    kappa_fp = kappa.reshape(-1).to(dtype=torch.float64)
    kappa_10 = float(schedule.kappa_1_given_0().item())
    kappa_clamped = kappa_fp.clamp(min=0.0, max=max(kappa_10, 1e-12))
    at_terminal = kappa_clamped >= kappa_10 * (1.0 - 1e-12)

    if isinstance(schedule, LinearAdjointSchedule):
        sigma_sq = float(schedule._sigma ** 2)
        t = kappa_clamped / sigma_sq
        t = torch.where(at_terminal, torch.ones_like(t), t)
        return t.clamp(min=0.0, max=1.0).to(dtype=torch.float32)

    if isinstance(schedule, GeometricAdjointSchedule):
        beta_max_sq = float(schedule._sigma_max ** 2)
        ratio = (kappa_clamped / beta_max_sq).clamp(max=1.0 - 1e-12)
        inner = (1.0 - ratio).clamp(min=1e-12)
        log_ratio = math.log(schedule._sigma_min / schedule._sigma_max)
        t = torch.log(inner) / (2.0 * log_ratio)
        t = torch.where(at_terminal, torch.ones_like(t), t)
        return t.clamp(min=0.0, max=1.0).to(dtype=torch.float32)

    # Generic fallback: bisection on kappa_{t|0}(t) = kappa.
    t_lo = torch.zeros_like(kappa_clamped)
    t_hi = torch.ones_like(kappa_clamped)
    for _ in range(48):
        t_mid = 0.5 * (t_lo + t_hi)
        k_mid = schedule.kappa_t_given_0(t_mid.to(dtype=torch.float32)).double()
        go_right = k_mid < kappa_clamped
        t_lo = torch.where(go_right, t_mid, t_lo)
        t_hi = torch.where(go_right, t_hi, t_mid)
    t_out = 0.5 * (t_lo + t_hi)
    t_out = torch.where(at_terminal, torch.ones_like(t_out), t_out)
    return t_out.clamp(min=0.0, max=1.0).to(dtype=torch.float32)


def _schedule_for_time_inversion(
    schedule: AdjointNoiseSchedule,
) -> AdjointNoiseSchedule:
    """Return the schedule whose ``a_t`` geometry matches ``sigma -> t`` inversion."""
    if isinstance(schedule, FDTCoupledSchedule):
        return schedule._base
    return schedule


def _a_t_to_t_approx(
    a_t: torch.Tensor,
    schedule: AdjointNoiseSchedule,
) -> torch.Tensor:
    """Invert a_t -> t for the given schedule.

    For LinearAdjointSchedule, a_t = t exactly.
    For GeometricAdjointSchedule, uses the analytic inverse.
    """
    schedule = _schedule_for_time_inversion(schedule)
    if isinstance(schedule, LinearAdjointSchedule):
        return a_t.clamp(min=1e-6, max=1.0 - 1e-6)

    if isinstance(schedule, GeometricAdjointSchedule):
        c_1 = schedule._rho ** (-2.0)
        c_s = 1.0 - a_t * (1.0 - c_1)
        t = -torch.log(c_s.clamp(min=1e-12)) / (2.0 * math.log(schedule._rho))
        return t.clamp(min=1e-6, max=1.0 - 1e-6)

    # Fallback: for linear a_t ≈ t
    return a_t.clamp(min=1e-6, max=1.0 - 1e-6)


def is_precond_asbs_schedule(schedule_type: str, sigma_max: float) -> bool:
    """True for the legacy tuned-ASBS geometric schedule (sigma_max=2560)."""
    return (
        str(schedule_type).strip().lower() == PRECOND_ASBS_SCHEDULE_TYPE
        and float(sigma_max) >= PRECOND_ASBS_SIGMA_MAX * 0.99
    )


def validate_bridge_matching_schedule(
    schedule_type: str,
    sigma_max: float,
    *,
    control_param: str | None = None,
) -> None:
    """Warn on deprecated precond ASBS schedule; hard-error with bridge_endpoint."""
    if not is_precond_asbs_schedule(schedule_type, sigma_max):
        return
    msg = (
        "Precond ASBS schedule (geometric, sigma_max=2560) is deprecated. "
        "Use ASBS-paper geometric bounds for bridge matching: schedule_type=geometric, "
        f"schedule_sigma_min=0.032, sigma_max={SIG160_LINEAR_SIGMA_MAX}."
    )
    warnings.warn(msg, DeprecationWarning, stacklevel=3)
    logger.warning(msg)
    if str(control_param or "").strip().lower() == "bridge_endpoint":
        raise ValueError(
            "control_param='bridge_endpoint' is incompatible with precond ASBS schedule "
            f"(geometric sigma_max={sigma_max}): k_t explodes and control loss diverges. "
            f"Use ASBS-paper geometric schedule (sigma_max={SIG160_LINEAR_SIGMA_MAX}, "
            "schedule_sigma_min=0.032) instead."
        )


def make_schedule(
    schedule_type: str,
    sigma_max: float = 1.0,
    sigma_min: float | None = None,
    *,
    beta_min: float | None = None,
    beta_max: float | None = None,
    control_param: str | None = None,
    beta_phys: float | None = None,
    fdt_couple: bool = False,
) -> AdjointNoiseSchedule:
    """Construct a noise schedule from config strings.

    Parameters
    ----------
    schedule_type : ``"geometric"`` (only supported value).
    sigma_max : effective diffusion at ``beta_phys`` when FDT coupling is on;
        for geometric schedules, terminal :math:`\\beta_\\max` (paper notation).
    sigma_min : lower bound for geometric schedule (:math:`\\beta_\\min`).
    beta_min, beta_max : ASBS paper aliases for ``sigma_min`` / ``sigma_max``.
    control_param : optional adapter control_param; triggers schedule validation.
    beta_phys : inverse thermal energy ``β = 1/(k_B T)`` in eV⁻¹.  When set with
        ``fdt_couple=True``, wraps the schedule so ``g(t) = ĝ(t)/√β`` while
        preserving effective ``sigma_max`` and bridge ``a_t``.
    fdt_couple : enable FDT coupling when ``beta_phys`` is provided (deprecated).
    """
    st = normalize_schedule_type(schedule_type)
    sigma_max_resolved, sigma_min_resolved = resolve_schedule_sigma_bounds(
        schedule_type=st,
        sigma_max=sigma_max,
        sigma_min=sigma_min,
        beta_min=beta_min,
        beta_max=beta_max,
    )
    validate_bridge_matching_schedule(
        st,
        sigma_max_resolved,
        control_param=control_param,
    )
    apply_fdt = bool(fdt_couple) and beta_phys is not None and float(beta_phys) > 0.0
    if apply_fdt:
        msg = (
            "FDTCoupledSchedule is deprecated; use a plain geometric schedule "
            "(make_schedule with fdt_couple=False). FDT wrapping only scales g(t) "
            "by 1/sqrt(beta_phys) while preserving bridge a_t geometry."
        )
        warnings.warn(msg, DeprecationWarning, stacklevel=2)
        logger.warning(msg)
    sigma_max_base = float(sigma_max_resolved)
    sigma_min_base = sigma_min_resolved
    if apply_fdt:
        scale_up = math.sqrt(float(beta_phys))
        sigma_max_base = float(sigma_max_resolved) * scale_up
        if sigma_min_base is not None:
            sigma_min_base = float(sigma_min_base) * scale_up

    if st == "geometric":
        base = GeometricAdjointSchedule(float(sigma_min_base), sigma_max_base)
    else:
        raise ValueError(f"Unknown schedule_type: {schedule_type!r}")

    if apply_fdt:
        return FDTCoupledSchedule(
            base,
            float(beta_phys),
            sigma_max_effective=float(sigma_max),
        )
    return base


def make_boltz_edm_schedule(
    *,
    schedule_type: str = "geometric",
    boltz_sigma_min: float = 1e-4,
    boltz_sigma_max: float = 160.0,
    sigma_data: float = 16.0,
) -> AdjointNoiseSchedule:
    """Construct an adjoint schedule in Boltz EDM coordinate units.

    Boltz's sampling ladder multiplies the dimensionless EDM endpoints by
    ``sigma_data`` before adding coordinate noise.  ASBS uses the same endpoint
    scale so ``sigma_edm(a_t)`` sweeps the original Boltz denoising range.
    """
    if sigma_data <= 0:
        raise ValueError(f"sigma_data must be positive, got {sigma_data}")
    return make_schedule(
        schedule_type,
        sigma_max=float(boltz_sigma_max) * float(sigma_data),
        sigma_min=float(boltz_sigma_min) * float(sigma_data),
    )


# --- merged from control_assembly.py ---

ControlParam = Literal["endpoint"]

CANONICAL_CONTROL_PARAMS: frozenset[str] = frozenset({"endpoint"})


def is_potential_control_param(control_param: str) -> bool:
    """Deprecated — endpoint parameterization does not use a phi head."""
    return False


def control_head_output_mode(
    control_param: str,
    *,
    readout_mode: str = "direct_field",
    direct_readout: str = "phi",
) -> Literal["vector"]:
    """Endpoint parameterization always returns ``"vector"``."""
    _ = control_param, readout_mode, direct_readout
    return "vector"


def assemble_endpoint_control(
    d_precond: torch.Tensor,
    x_t: torch.Tensor,
    t: torch.Tensor,
    schedule: AdjointNoiseSchedule,
    *,
    atom_mask: torch.Tensor | None,
    sigma_data: float = 16.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Endpoint parameterization: ``x̂₁ = x_t + c_out·D``, ``u = endpoint_to_bridge_control``.

    Head outputs preconditioned displacement ``D``; bridge-aware EDM ``c_out`` maps
    to physical endpoint ``x1_hat``.  BM minimizes endpoint MSE on ``x1_hat``; ``u``
    is derived via ``endpoint_to_bridge_control`` for adjoint rollouts only.
    """
    from tps_cofolding.training.adapter_preconditioning import bridge_edm_coeffs

    coeffs = bridge_edm_coeffs(t, schedule, sigma_data=sigma_data)
    c_skip = coeffs.c_skip.view(-1, 1, 1).to(d_precond.dtype)
    c_out = coeffs.c_out.view(-1, 1, 1).to(d_precond.dtype)
    d_out = d_precond
    disp = c_out * d_out
    x1_hat = subtract_com(c_skip * x_t + disp, atom_mask)
    u_control = endpoint_to_bridge_control(x1_hat, x_t, t, schedule)
    return u_control, x1_hat, d_out, disp, coeffs.c_out, coeffs.c_in


def normalize_control_param(control_param: str) -> tuple[str, bool]:
    """Validate that control_param is ``"endpoint"``. No alias resolution."""
    param = str(control_param or "endpoint").lower()
    if param not in CANONICAL_CONTROL_PARAMS:
        raise ValueError(
            f"control_param must be one of {sorted(CANONICAL_CONTROL_PARAMS)}, "
            f"got {control_param!r}"
        )
    return param, True


def resolve_control_param(control_param: str) -> tuple[str, bool]:
    """Deprecated — only ``"endpoint"`` is supported; use ``normalize_control_param``."""
    return normalize_control_param(control_param)


def adapter_needs_position_grad(
    control_param: str,
    *,
    readout_mode: str = "direct_field",
    direct_readout: str = "phi",
) -> bool:
    """Deprecated — no adapter arm requires position gradients in endpoint-only mode."""
    _ = control_param, readout_mode, direct_readout
    return False


def schedule_tensors(
    t: torch.Tensor,
    schedule: AdjointNoiseSchedule,
    *,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(sigma_sde_t, kappa_1t, bridge_gain_t)`` broadcastable to ``(B, N, 3)``."""
    from tps_cofolding.core.rollout_support.asbs_notation import sigma_over_kappa_1t

    sigma_sde_t = schedule.sigma_t(t).view(-1, 1, 1).to(dtype)
    kappa_1t = schedule.kappa_1_given_t(t).view(-1, 1, 1).to(dtype)
    bridge_gain_t = sigma_over_kappa_1t(t, schedule).to(dtype)
    return sigma_sde_t, kappa_1t, bridge_gain_t


__all__ = [
    "CANONICAL_CONTROL_PARAMS",
    "ControlParam",
    "adapter_needs_position_grad",
    "assemble_endpoint_control",
    "control_head_output_mode",
    "is_potential_control_param",
    "normalize_control_param",
    "resolve_control_param",
    "schedule_tensors",
    "resolve_coupled_bridge_x0",
    "resolve_independent_coupling_x0",
    "bms_effective_adjoint",
    "bms_source_noise_weight",
    "bms_xi_drift",
    "recover_nabla_energy_memoryless",
    "bridge_matching_sampler_loss",
    "reciprocal_adjoint_matching_loss_precond_head_fast",
]
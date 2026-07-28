"""Energy force safety stack for Physics-MoE v2 adjoint control.

Three layers (crash guard → vdW inner envelope → SiLU temporal gate) ensure
finite AMOEBA forces near Dirac-like geometries at early SDE times.

Literature
----------
- DimeNet / SchNet / EquiformerV3 smooth cutoff envelopes (Gasteiger et al., 2020).
- Adjoint Sampling (Havens et al., 2025, arXiv:2504.11713).
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tps_cofolding.core.time_embed import _sinusoidal_time_embedding

logger = logging.getLogger(__name__)

# Cap for scalar oracle energies (eV) to prevent fp32 overflow in ALM terms.
_SCALAR_ORACLE_ENERGY_CAP_EV = 1e6


def sanitize_scalar_oracle_energy(energies: torch.Tensor) -> torch.Tensor:
    """Return finite, capped scalar oracle energies in float64."""
    out = energies.to(dtype=torch.float64)
    cap = float(_SCALAR_ORACLE_ENERGY_CAP_EV)
    out = torch.nan_to_num(out, nan=0.0, posinf=cap, neginf=-cap)
    return torch.clamp(out, min=-cap, max=cap)


# Reject MLIP scoring before PDB export when coords are non-physical.
_MAX_COORD_ANGSTROM_FOR_MLIP = 500.0


def is_unscoreable_mlip_error(exc: BaseException) -> bool:
    """True when terminal MLIP scoring should skip a structure, not abort the job."""
    msg = str(exc).lower()
    if (
        "coordinates exceed pdb export range" in msg
        or "non-finite" in msg
        or "modeller geometry check failed" in msg
    ):
        return True
    if (
        "minimization starting point" in msg
        or "infinite or nan" in msg
    ):
        return True
    exc_name = type(exc).__name__
    if exc_name == "OpenMMException":
        return (
            "energy" in msg
            or "force" in msg
            or "nan" in msg
            or "non-finite" in msg
        )
    return False

# Bondi vdW radii (Å) keyed by element symbol.
VDW_RADII: dict[str, float] = {
    "H": 1.20,
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "F": 1.47,
    "P": 1.80,
    "S": 1.80,
    "CL": 1.75,
    "BR": 1.85,
    "I": 1.98,
    "SE": 1.90,
}

# Same radii keyed by atomic number (common protein elements).
VDW_RADIUS_BY_Z: dict[int, float] = {
    1: 1.20,
    6: 1.70,
    7: 1.55,
    8: 1.52,
    9: 1.47,
    15: 1.80,
    16: 1.80,
    17: 1.75,
    35: 1.85,
    53: 1.98,
    34: 1.90,
}

DEFAULT_VDW_RADIUS_ANGSTROM: float = 1.70


def vdw_radius_from_atomic_numbers(
    atomic_numbers: torch.Tensor | np.ndarray,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Map nuclear charges to vdW radii (Å), shape matching input."""
    z = torch.as_tensor(atomic_numbers, device=device, dtype=torch.long)
    radii = torch.full(z.shape, DEFAULT_VDW_RADIUS_ANGSTROM, device=z.device, dtype=dtype)
    for atomic_num, radius in VDW_RADIUS_BY_Z.items():
        radii = torch.where(z == atomic_num, torch.full_like(radii, radius), radii)
    return radii


def build_r_safe_matrix(
    atomic_numbers: torch.Tensor | np.ndarray,
    *,
    fraction: float = 0.4,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build pair-wise inner-envelope scale matrix ``r_safe_ij = f·(r_i + r_j)``.

    Parameters
    ----------
    atomic_numbers
        Shape ``(N,)`` nuclear charges for real atoms (padding excluded).
    fraction
        Fraction of vdW contact distance below which forces are suppressed.
    """
    r_vdw = vdw_radius_from_atomic_numbers(atomic_numbers, device=device, dtype=dtype)
    return fraction * (r_vdw.unsqueeze(-1) + r_vdw.unsqueeze(-2))


def bessel_envelope_polynomial(x: torch.Tensor, p: int = 2) -> torch.Tensor:
    """DimeNet Bessel envelope ``e_p(x)`` with ``e_p(0)=1``, ``e_p(1)=0``.

    ``e_p(x) = 1 - (p+1)(p+2)/2 x^p + p(p+2) x^{p+1} - p(p+1)/2 x^{p+2}``
    """
    if p < 1:
        raise ValueError(f"Bessel envelope order p must be >= 1, got {p}")
    c0 = (p + 1) * (p + 2) / 2.0
    c1 = float(p * (p + 2))
    c2 = float(p * (p + 1) / 2.0)
    return 1.0 - c0 * x**p + c1 * x ** (p + 1) - c2 * x ** (p + 2)


def bessel_inner_envelope(
    d_norm_min: torch.Tensor,
    *,
    p: int = 2,
) -> torch.Tensor:
    """Inner boundary envelope on vdW-normalized distances.

    ``φ(d) = e_p(clamp(1 - d, 0, 1))`` — exactly 0 at overlap (d=0), 1 at d≥1.
    """
    x = (1.0 - d_norm_min).clamp(0.0, 1.0)
    phi = bessel_envelope_polynomial(x, p=p)
    if d_norm_min.dim() == 2:
        return phi.unsqueeze(-1)
    return phi


def vdw_normalized_min_distance(
    x: torch.Tensor,
    r_safe_ij: torch.Tensor,
    *,
    atom_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-atom minimum vdW-normalized neighbor distance, shape ``(B, N)``."""
    if x.dim() != 3:
        raise ValueError(f"x must be (B, N, 3), got {tuple(x.shape)}")
    if r_safe_ij.dim() != 2:
        raise ValueError(f"r_safe_ij must be (N, N), got {tuple(r_safe_ij.shape)}")

    dists = torch.cdist(x, x)
    batch_size, n_atoms, _ = x.shape
    eye = torch.eye(n_atoms, device=x.device, dtype=torch.bool).unsqueeze(0)
    dists = dists.masked_fill(eye, float("inf"))

    if atom_mask is not None:
        mask_2d = atom_mask.unsqueeze(1) * atom_mask.unsqueeze(2)
        dists = dists.masked_fill(mask_2d <= 0, float("inf"))

    r_safe = r_safe_ij.to(device=x.device, dtype=x.dtype)
    if r_safe.shape[0] != n_atoms:
        raise ValueError(
            f"r_safe_ij N={r_safe.shape[0]} != x N={n_atoms}"
        )
    d_norm = dists / r_safe.unsqueeze(0).clamp(min=1e-12)
    return d_norm.amin(dim=-1)


def _min_pairwise_distance(x: torch.Tensor, atom_mask: torch.Tensor | None) -> torch.Tensor:
    """Minimum pairwise distance per batch sample, shape ``(B,)``."""
    dists = torch.cdist(x, x)
    n_atoms = x.shape[1]
    eye = torch.eye(n_atoms, device=x.device, dtype=torch.bool).unsqueeze(0)
    dists = dists.masked_fill(eye, float("inf"))
    if atom_mask is not None:
        mask_2d = atom_mask.unsqueeze(1) * atom_mask.unsqueeze(2)
        dists = dists.masked_fill(mask_2d <= 0, float("inf"))
    return dists.amin(dim=(-2, -1))


def _coords_safe_for_mlip(
    x1_hat: torch.Tensor,
    *,
    atom_mask: torch.Tensor | None,
    max_coord_angstrom: float = _MAX_COORD_ANGSTROM_FOR_MLIP,
) -> torch.Tensor:
    """Per-batch mask: True when coordinates are finite and within MLIP bounds."""
    finite = torch.isfinite(x1_hat).all(dim=(1, 2))
    per_atom = x1_hat.abs().amax(dim=-1)
    if atom_mask is not None:
        m = atom_mask
        if m.dim() == 1:
            m = m.unsqueeze(0).expand(x1_hat.shape[0], -1)
        per_atom = per_atom.masked_fill(m <= 0, 0.0)
    max_abs = per_atom.amax(dim=-1)
    return finite & (max_abs <= max_coord_angstrom)


def _energy_fn_or_zeros(
    energy_fn: Callable[[torch.Tensor], torch.Tensor],
    x_batch: torch.Tensor,
) -> torch.Tensor:
    try:
        return energy_fn(x_batch.detach())
    except ValueError as exc:
        logger.warning("MLIP energy_fn skipped unsafe coordinates: %s", exc)
        return torch.zeros_like(x_batch)


OracleGradMode = Literal["label", "differentiable_coords", "auto"]

_torch_native_fallback_logged = False


def is_torch_native_energy_fn(
    energy_fn: Callable[[torch.Tensor], torch.Tensor] | None,
    *,
    adapter: Any | None = None,
) -> bool:
    """True when ``energy_fn`` can score through a torch-native teacher path."""
    if adapter is not None and bool(getattr(adapter, "_use_torch_native", False)):
        return True
    if energy_fn is not None:
        fn_adapter = getattr(energy_fn, "_mlip_adapter", None)
        if fn_adapter is not None and bool(getattr(fn_adapter, "_use_torch_native", False)):
            return True
    if energy_fn is None:
        return False
    bound = getattr(energy_fn, "__self__", None)
    if bound is not None:
        teacher = getattr(bound, "_teacher", None)
        if callable(getattr(teacher, "compute_force_only_torch", None)):
            return True
    return False


def resolve_oracle_grad_mode(
    mode: OracleGradMode,
    energy_fn: Callable[[torch.Tensor], torch.Tensor] | None,
    *,
    adapter: Any | None = None,
) -> Literal["label", "differentiable_coords"]:
    """Resolve ``auto`` to label or coordinate-differentiable scoring."""
    if mode == "label":
        return "label"
    if mode == "differentiable_coords":
        return "differentiable_coords"
    if is_torch_native_energy_fn(energy_fn, adapter=adapter):
        return "differentiable_coords"
    return "label"


def _evaluate_oracle_nabla_e(
    x_eval: torch.Tensor,
    energy_fn: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    out = energy_fn(x_eval)
    if out.shape != x_eval.shape:
        raise ValueError(
            f"energy_fn returned shape {tuple(out.shape)} for input {tuple(x_eval.shape)}",
        )
    return out


def oracle_nabla_e(
    x1_hat: torch.Tensor,
    energy_fn: Callable[[torch.Tensor], torch.Tensor] | None,
    *,
    mode: OracleGradMode = "label",
    crash_dist: float = 0.01,
    atom_mask: torch.Tensor | None = None,
    adapter: Any | None = None,
) -> torch.Tensor:
    """Evaluate MLIP ``nabla_E`` with explicit gradient policy.

    ``label``
        Detach coordinates and oracle output (targets / regularization).
    ``differentiable_coords``
        Keep autograd w.r.t. input coordinates when torch-native; FF params
        must remain non-differentiable buffers on the teacher side.
    ``auto``
        Differentiable when torch-native, otherwise label.
    """
    global _torch_native_fallback_logged  # noqa: PLW0603

    if energy_fn is None:
        return torch.zeros_like(x1_hat)

    resolved = resolve_oracle_grad_mode(mode, energy_fn, adapter=adapter)
    if resolved == "differentiable_coords" and not is_torch_native_energy_fn(
        energy_fn,
        adapter=adapter,
    ):
        if not _torch_native_fallback_logged:
            logger.warning(
                "oracle_grad_mode='differentiable_coords' requested but energy_fn is "
                "not torch-native; falling back to label mode.",
            )
            _torch_native_fallback_logged = True
        resolved = "label"

    x_guard = x1_hat.detach()
    safe = _coords_safe_for_mlip(x_guard, atom_mask=atom_mask)
    if not safe.any():
        return torch.zeros_like(x1_hat)

    def _scatter_safe_result(result: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(x1_hat)
        if safe.all():
            return result
        out[safe] = result
        return out

    if resolved == "label":
        x_eval = x_guard[safe] if not safe.all() else x_guard
        try:
            if is_torch_native_energy_fn(energy_fn, adapter=adapter):
                # Torch-native teachers (TorchMD-Amber, MACE) evaluate forces via
                # internal autograd.grad on coordinates.  Callers such as CM often
                # wrap oracle evaluation in torch.no_grad(); re-enable grad locally
                # for the force forward only, then detach the label output.
                x_eval = x_eval.detach().requires_grad_(True)
                with torch.enable_grad():
                    out = _evaluate_oracle_nabla_e(x_eval, energy_fn)
                return _scatter_safe_result(out.detach())
            with torch.no_grad():
                return _scatter_safe_result(_evaluate_oracle_nabla_e(x_eval, energy_fn).detach())
        except ValueError as exc:
            if not is_unscoreable_mlip_error(exc):
                raise
            logger.warning("MLIP energy_fn skipped unsafe coordinates: %s", exc)
            return torch.zeros_like(x1_hat)
        except Exception as exc:
            if not is_unscoreable_mlip_error(exc):
                raise
            logger.warning("MLIP energy_fn skipped unsafe coordinates: %s", exc)
            return torch.zeros_like(x1_hat)

    if x1_hat.requires_grad:
        x_eval = x1_hat[safe] if not safe.all() else x1_hat
    else:
        x_eval = x1_hat.detach()[safe].requires_grad_(True) if not safe.all() else x1_hat.detach().requires_grad_(True)

    nabla_fn = getattr(adapter, "compute_nabla_e_only", None) if adapter is not None else None
    if callable(nabla_fn):
        try:
            return _scatter_safe_result(nabla_fn(x_eval))
        except ValueError as exc:
            if not is_unscoreable_mlip_error(exc):
                raise
            logger.warning("MLIP energy_fn skipped unsafe coordinates: %s", exc)
            return torch.zeros_like(x1_hat)
        except Exception as exc:
            if not is_unscoreable_mlip_error(exc):
                raise
            logger.warning("MLIP energy_fn skipped unsafe coordinates: %s", exc)
            return torch.zeros_like(x1_hat)

    try:
        return _scatter_safe_result(_evaluate_oracle_nabla_e(x_eval, energy_fn))
    except ValueError as exc:
        if not is_unscoreable_mlip_error(exc):
            raise
        logger.warning("MLIP energy_fn skipped unsafe coordinates: %s", exc)
        return torch.zeros_like(x1_hat)
    except Exception as exc:
        if not is_unscoreable_mlip_error(exc):
            raise
        logger.warning("MLIP energy_fn skipped unsafe coordinates: %s", exc)
        return torch.zeros_like(x1_hat)


def safe_amoeba_call(
    x1_hat: torch.Tensor,
    energy_fn: Callable[[torch.Tensor], torch.Tensor] | None,
    *,
    crash_dist: float = 0.01,
    atom_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Evaluate MLIP forces in label mode (detached oracle output).

    Returns ``nabla_E_raw`` with shape ``(B, N, 3)``.  When ``energy_fn`` is
    ``None`` or geometry is unsafe, returns zeros.
    """
    return oracle_nabla_e(
        x1_hat,
        energy_fn,
        mode="label",
        crash_dist=crash_dist,
        atom_mask=atom_mask,
    )


class SiLUEnergyGate(nn.Module):
    """Learnable SiLU gate for temporal activation of energy forces.

    ``gate(t) = SiLU(scale * t + bias + shift_net(t_emb) + shift_atom(s_atom))``
    """

    def __init__(
        self,
        *,
        init_scale: float = 20.0,
        init_bias: float = -18.0,
        timestep_dim: int = 32,
        atom_dim: int = 128,
        use_shift_net: bool = True,
        use_shift_atom: bool = True,
    ) -> None:
        super().__init__()
        self.timestep_dim = timestep_dim
        self.use_shift_atom = use_shift_atom
        self.scale = nn.Parameter(torch.tensor(float(init_scale)))
        self.bias = nn.Parameter(torch.tensor(float(init_bias)))
        self.use_shift_net = use_shift_net
        if use_shift_net:
            self.shift_net = nn.Linear(timestep_dim, 1)
            nn.init.zeros_(self.shift_net.weight)
            nn.init.zeros_(self.shift_net.bias)
        else:
            self.shift_net = None
        if use_shift_atom:
            self.shift_atom = nn.Linear(atom_dim, 1)
            nn.init.zeros_(self.shift_atom.weight)
            nn.init.zeros_(self.shift_atom.bias)
        else:
            self.shift_atom = None

    def forward(
        self,
        t: torch.Tensor,
        t_emb: torch.Tensor | None = None,
        s_atom: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return gate values ``(B, 1, 1)`` or ``(B, N, 1)`` when ``s_atom`` is set."""
        if t.dim() == 0:
            t = t.unsqueeze(0)
        logit = self.scale * t + self.bias
        if self.shift_net is not None:
            if t_emb is None:
                t_emb = _sinusoidal_time_embedding(t, self.timestep_dim)
            logit = logit + self.shift_net(t_emb).squeeze(-1)
        if self.shift_atom is not None and s_atom is not None:
            atom_logit = self.shift_atom(s_atom)
            base = logit.view(-1, 1, 1)
            return F.silu(base + atom_logit)
        return F.silu(logit).view(-1, 1, 1)


def apply_energy_safety(
    x1_hat: torch.Tensor,
    energy_fn: Callable[[torch.Tensor], torch.Tensor] | None,
    gate: SiLUEnergyGate,
    t: torch.Tensor,
    *,
    r_safe_ij: torch.Tensor | None,
    crash_dist: float = 0.01,
    envelope_p: int = 2,
    max_force_norm: float = 0.0,
    atom_mask: torch.Tensor | None = None,
    t_emb: torch.Tensor | None = None,
    s_atom: torch.Tensor | None = None,
    oracle_grad_mode: OracleGradMode = "label",
    adapter: Any | None = None,
) -> torch.Tensor:
    """Run crash guard → vdW inner envelope → force clamp → SiLU gate.

    Returns ``gated_nabla_E`` with shape ``(B, N, 3)``.
    """
    nabla_e_raw = oracle_nabla_e(
        x1_hat,
        energy_fn,
        mode=oracle_grad_mode,
        crash_dist=crash_dist,
        atom_mask=atom_mask,
        adapter=adapter,
    )

    if r_safe_ij is not None:
        d_norm_min = vdw_normalized_min_distance(
            x1_hat.detach(),
            r_safe_ij,
            atom_mask=atom_mask,
        )
        inner_env = bessel_inner_envelope(d_norm_min, p=envelope_p)
        nabla_e_safe = inner_env * nabla_e_raw
    else:
        nabla_e_safe = nabla_e_raw

    if max_force_norm > 0:
        norms = nabla_e_safe.norm(dim=-1, keepdim=True)
        scale = torch.where(
            norms > max_force_norm,
            max_force_norm / norms.clamp(min=1e-30),
            torch.ones_like(norms),
        )
        nabla_e_safe = nabla_e_safe * scale

    silu_gate = gate(t, t_emb=t_emb, s_atom=s_atom)
    return silu_gate * nabla_e_safe


def endpoint_trust_gate(
    x_hat: torch.Tensor,
    x_t: torch.Tensor,
    *,
    r_safe_ij: torch.Tensor | None = None,
    atom_mask: torch.Tensor | None = None,
    max_displacement: float = 8.0,
) -> torch.Tensor:
    """Deterministic trust gate from endpoint displacement and vdW envelope."""
    delta = (x_hat - x_t).norm(dim=-1)
    if atom_mask is not None:
        delta = delta.masked_fill(atom_mask <= 0, 0.0)
        denom = atom_mask.sum(dim=1).clamp(min=1.0)
    else:
        denom = torch.tensor(delta.shape[1], device=delta.device, dtype=delta.dtype)
    mean_delta = delta.sum(dim=1) / denom
    trust = (max_displacement - mean_delta).clamp(0.0, 1.0)
    if r_safe_ij is not None and r_safe_ij.numel() > 0:
        d_norm_min = vdw_normalized_min_distance(
            x_hat.detach(),
            r_safe_ij,
            atom_mask=atom_mask,
        )
        env = bessel_inner_envelope(d_norm_min).squeeze(-1).clamp(0.0, 1.0)
        trust = (trust.unsqueeze(-1) * env).amin(dim=-1)
    return trust.view(-1, 1, 1)


__all__ = [
    "DEFAULT_VDW_RADIUS_ANGSTROM",
    "OracleGradMode",
    "SiLUEnergyGate",
    "VDW_RADII",
    "VDW_RADIUS_BY_Z",
    "apply_energy_safety",
    "bessel_envelope_polynomial",
    "bessel_inner_envelope",
    "build_r_safe_matrix",
    "endpoint_trust_gate",
    "is_torch_native_energy_fn",
    "is_unscoreable_mlip_error",
    "oracle_nabla_e",
    "resolve_oracle_grad_mode",
    "safe_amoeba_call",
    "vdw_normalized_min_distance",
    "vdw_radius_from_atomic_numbers",
]

"""BoltzAdjointController — AM-SDE control field via analytical EDM-to-adjoint mapping.

Wraps a (trainable) Boltz-2 structure module to produce the AM-SDE control
via the bridge-to-control identity:

    sigma_edm_t = h(1) * sqrt((1 - a_t) / a_t)       (Boltz query only)
    Y_t = X_t / a_t                                   (rescale to EDM frame)
    x_hat_t = preconditioned_network_forward(Y_t, sigma_edm_t)
    u_control = endpoint_to_bridge_control(x_hat_t, X_t, t, schedule)

With DualHeadControlAdapter (shared Equiformer trunk + control/corrector heads):

    score = (x_hat_t - x_t) / sigma_edm^2
    graph = TypedInteractionGraph(nabla_E, pair geometry from x_t)
    u = -sigma_t * [ gradE(coords) + r_theta ]   (coords = x_t or x_hat per config)
    r_theta = adapter.control(..., x_hat, x_t, ...)  # x_theta enters only here

Trunk conditioning is supplied via ``network_condition_kwargs``.  For frozen-trunk
runs these are the session-prep tensors; when ``train_boltz_trunk`` is enabled the
bridge-matching and adjoint loops recompute them each step with gradients via
:func:`boltz2_trunk_to_network_kwargs_train` so the Boltz trunk receives a learning
signal.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable
from typing import Any, Literal

import torch
import torch.nn as nn

from tps_cofolding.core.bridge import (
    AdjointNoiseSchedule,
    endpoint_to_am_control,
    endpoint_to_bridge_control,
    endpoint_to_bridge_control_from_sigma,
    subtract_com,
)
from tps_cofolding.core.bridge_schedule_state import (
    bridge_state_from_sigma,
    schedule_tensors_from_sigma,
)
from tps_cofolding.core.preconditioning import preconditioned_score_forward
from tps_cofolding.training.asbs_notation import sigma_over_kappa_1t
from tps_cofolding.core.bridge import (
    assemble_endpoint_control,
    schedule_tensors,
)
from tps_cofolding.training.adjoint_symmetry import AdjointSymmetryConfig
from tps_cofolding.training.energy_safety import OracleGradMode, oracle_nabla_e, safe_amoeba_call

logger = logging.getLogger(__name__)


def unwrap_controller(controller: nn.Module) -> nn.Module:
    """Return the inner module when ``controller`` is wrapped (e.g. DDP)."""
    return getattr(controller, "module", controller)


@contextlib.contextmanager
def _eval_module_if_frozen(module: nn.Module | None):
    """Run ``module`` in eval mode when it has no trainable parameters."""
    if module is None:
        yield
        return
    trainable = any(p.requires_grad for p in module.parameters())
    if trainable:
        yield
        return
    was_training = module.training
    module.eval()
    try:
        yield
    finally:
        module.train(was_training)


@contextlib.contextmanager
def x0_for_recentring(
    controller: nn.Module,
    x0: torch.Tensor | None,
):
    """Set Option B source ``X_0`` on ``controller`` for rollout / eval blocks."""
    raw = unwrap_controller(controller)
    raw._x0_for_recentring = x0
    try:
        yield
    finally:
        raw._x0_for_recentring = None


def _energy_coords_for_grad(
    mode: str,
    x_hat_t: torch.Tensor,
    x_t: torch.Tensor,
    atom_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Return coordinates used for ``grad E`` in physics-residual control."""
    which = str(mode).lower()
    if which == "x_t":
        return subtract_com(x_t, atom_mask)
    if which == "x_hat":
        return x_hat_t
    raise ValueError(
        f"energy_grad_coords must be 'x_hat' or 'x_t', got {mode!r}",
    )


def _is_edm_bare_mode(controller: "BoltzAdjointController") -> bool:
    """True when control uses denoiser endpoint only (no learned control adapter)."""
    adapter = getattr(controller, "control_adapter", None)
    if adapter is None:
        return False
    cfg = getattr(adapter, "config", None)
    if cfg is None:
        return False
    return str(getattr(cfg, "control_param", "")).lower() == "edm_bare"


def _atom_mask_3d(
    atom_mask: torch.Tensor | None,
    coords: torch.Tensor,
) -> torch.Tensor | None:
    """Broadcast ``(N,)`` / ``(1, N)`` masks to ``(B, N, 1)`` for ``coords``."""
    if atom_mask is None:
        return None
    from tps_cofolding.training.shared.atom_mask import expand_atom_mask

    mask_bn = expand_atom_mask(atom_mask, coords.shape[0])
    return mask_bn.unsqueeze(-1).to(coords.dtype)


def _tensor_rms(u: torch.Tensor, atom_mask: torch.Tensor | None) -> torch.Tensor:
    """Root-mean-square norm of a vector field, optionally masked."""
    field = u
    mask_3d = _atom_mask_3d(atom_mask, u)
    if mask_3d is not None:
        field = field * mask_3d
    return field.pow(2).mean(dim=(1, 2)).sqrt().mean()


def _com_fraction(u: torch.Tensor, atom_mask: torch.Tensor | None) -> torch.Tensor:
    """Fraction of control RMS in the center-of-mass subspace."""
    total = _tensor_rms(u, atom_mask).clamp(min=1e-12)
    com = subtract_com(u, atom_mask)
    return _tensor_rms(com, atom_mask) / total


def _noncom_fraction(u: torch.Tensor, atom_mask: torch.Tensor | None) -> torch.Tensor:
    return 1.0 - _com_fraction(u, atom_mask)


import os as _os

_ASBS_NAN_DEBUG = bool(_os.environ.get("ASBS_NAN_DEBUG"))


def _nan_report(name: str, x: torch.Tensor, t: torch.Tensor | None = None) -> None:
    """Log when ``x`` contains non-finite values (gated by ASBS_NAN_DEBUG)."""
    if not _ASBS_NAN_DEBUG:
        return
    with torch.no_grad():
        finite = torch.isfinite(x)
        if bool(finite.all()):
            mx = x.abs().amax().item()
            logger.warning("[NAN_DBG] %-16s finite max|.|=%.3e", name, mx)
            return
        n_bad = int((~finite).sum().item())
        # Which batch rows are bad (first dim).
        flat = (~finite).reshape(x.shape[0], -1).any(dim=-1)
        bad_rows = torch.nonzero(flat).flatten().tolist()
        t_bad = None
        if t is not None:
            t_bad = [round(float(t.reshape(-1)[i]), 5) for i in bad_rows[:8]]
        logger.warning(
            "[NAN_DBG] %-16s NON-FINITE n_bad=%d rows=%s t=%s",
            name, n_bad, bad_rows[:8], t_bad,
        )


from tps_cofolding.backends.boltz.network_kwargs import boltz_network_kwargs as _boltz_network_kwargs
from tps_cofolding.models.self_cond_encoder import SelfConditioningConfig
from tps_cofolding.utils.nvtx_util import nvtx_range

SelfCondMode = Literal["auto", "none", "provided"]


def network_kwargs_for_preconditioned_forward(
    network_condition_kwargs: dict[str, Any] | None,
    *,
    score_model: nn.Module,
) -> dict[str, Any]:
    """Build kwargs for ``preconditioned_network_forward`` / ``score_model``."""
    return _boltz_network_kwargs(network_condition_kwargs)


class BoltzAdjointController(nn.Module):
    """AM-SDE controller via analytical EDM-to-adjoint bridge mapping.

    Computes ``sigma_edm(t)`` and ``a_t`` from the unified noise schedule,
    then queries the Boltz-2 denoiser at that sigma to get an endpoint
    prediction ``x_hat_t`` (clean-structure estimate at bridge time t),
    which is converted to a control vector ``u`` via the bridge-to-control
    identity.
    """

    def __init__(
        self,
        boltz_diffusion: nn.Module,
        schedule: AdjointNoiseSchedule,
        *,
        a_min: float = 1e-2,
        a_max: float = 1.0 - 1e-4,
        symmetry_config: AdjointSymmetryConfig | None = None,
        control_adapter: nn.Module | None = None,
        tau: float = 1.0,
        energy_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        energy_scalar_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        force_terms_fn: Callable[[torch.Tensor], dict[str, torch.Tensor]] | None = None,
        r_safe_ij: torch.Tensor | None = None,
        crash_guard_dist: float = 0.01,
        envelope_p: int = 2,
        max_force_norm: float = 0.0,
        sigma_edm_max: float | None = 160.0,
        physics_clean_cap: float = 1.0e3,
        oracle_grad_mode: OracleGradMode = "auto",
        mlip_adapter: Any | None = None,
        energy_grad_module: nn.Module | None = None,
        boltz_inference_dtype: torch.dtype | None = None,
        train_amp_dtype: torch.dtype | None = None,
        self_conditioning: SelfConditioningConfig | None = None,
        karras_head_mode: str = "boltz_y",
        sigma_data: float = 16.0,
    ) -> None:
        super().__init__()
        self.boltz = boltz_diffusion
        self.schedule = schedule
        self.a_min = a_min
        self.a_max = a_max
        self.sigma_edm_max = sigma_edm_max
        self.physics_clean_cap = float(physics_clean_cap)
        self.symmetry_config = symmetry_config or AdjointSymmetryConfig()
        self.control_adapter = control_adapter
        self.tau = float(tau)
        self.energy_fn = energy_fn
        self.energy_scalar_fn = energy_scalar_fn
        # Optional per-term Amber+GB physics oracle (used only by the
        # PhysicsReprControlAdapter / physics_repr_dual path). Returns a
        # PhysicsTermsBundle (per-term forces + per-atom bonded energies) or, for
        # legacy callers, a dict mapping coarse term name -> (B, N, 3) force.
        self.force_terms_fn = force_terms_fn
        self.crash_guard_dist = float(crash_guard_dist)
        self.envelope_p = int(envelope_p)
        self.max_force_norm = float(max_force_norm)
        self._oracle_grad_mode: OracleGradMode = oracle_grad_mode
        self._mlip_adapter = mlip_adapter
        self.energy_grad_module = energy_grad_module
        self.boltz_inference_dtype = boltz_inference_dtype
        self.train_amp_dtype = train_amp_dtype
        self.control_probe_enabled = False
        self._preconditioned_pfn_uncompiled: Any | None = None
        self._preconditioned_pfn_compiled: Any | None = None
        self._denoiser_compiled = False
        self._warned_missing_s_atom = False
        self.register_buffer(
            "r_safe_ij",
            r_safe_ij if r_safe_ij is not None else torch.zeros(0),
            persistent=False,
        )
        self._h1: float | None = None
        sc_cfg = self_conditioning or SelfConditioningConfig()
        self.self_conditioning = sc_cfg
        self.self_conditioning_enabled = bool(sc_cfg.enabled)
        self.self_conditioning_dropout = float(sc_cfg.dropout)
        self._self_cond_prev_x_hat: torch.Tensor | None = None
        self.karras_head_mode = str(karras_head_mode).lower()
        self.sigma_data = float(sigma_data)
        self._last_r_update: torch.Tensor | None = None
        self.bms_precond_tracker: Any | None = None
        self.bms_control_precond_tracker: Any | None = None
        self._bms_precond_forward_kwargs: dict[str, Any] = {}

    def uses_bms_forward_precond(self) -> bool:
        """True when forward assembly uses BMS-optimal ``c_skip`` / ``c_out``."""
        return self.karras_head_mode == "boltz_y_bms"

    def uses_scaled_control_mode(self) -> bool:
        """True when forward predicts affine-preconditioned scaled control ``z``."""
        return self.karras_head_mode in ("bms_control", "bm_control")

    def uses_bms_control_mode(self) -> bool:
        """True when forward predicts scaled control ``z`` (bridge-native BMS/BM)."""
        return self.uses_scaled_control_mode()

    def _resolve_sigma_data(self) -> float:
        boltz_sd = getattr(self.boltz, "sigma_data", None)
        if boltz_sd is not None:
            return float(boltz_sd)
        return float(self.sigma_data)

    def reset_rollout_self_conditioning(self) -> None:
        """Clear carried x-hat state at the start of a rollout trajectory."""
        self._self_cond_prev_x_hat = None

    @property
    def h1(self) -> float:
        """Terminal std h(1), cached after first call."""
        if self._h1 is None:
            self._h1 = float(
                self.schedule.h(torch.tensor([1.0])).item()
            )
        return self._h1

    def set_energy_fn(
        self,
        energy_fn: Callable[[torch.Tensor], torch.Tensor] | None,
    ) -> None:
        """Update the per-target AMOEBA energy oracle (pool mode target switch)."""
        self.energy_fn = energy_fn

    def set_energy_scalar_fn(
        self,
        energy_scalar_fn: Callable[[torch.Tensor], torch.Tensor] | None,
    ) -> None:
        """Update the per-target scalar-energy oracle (pool mode target switch)."""
        self.energy_scalar_fn = energy_scalar_fn

    def set_force_terms_fn(
        self,
        force_terms_fn: Callable[[torch.Tensor], dict[str, torch.Tensor]] | None,
    ) -> None:
        """Update the per-target Amber+GB per-term force oracle (physics_repr path)."""
        self.force_terms_fn = force_terms_fn

    def set_mlip_adapter(self, mlip_adapter: Any | None) -> None:
        """Update the torch-native MLIP adapter used for oracle grad-mode detection."""
        self._mlip_adapter = mlip_adapter

    def set_oracle_grad_mode(self, mode: OracleGradMode) -> None:
        """Set label vs coordinate-differentiable oracle scoring for control."""
        self._oracle_grad_mode = mode

    def set_r_safe_matrix(self, r_safe_ij: torch.Tensor | None) -> None:
        """Update vdW inner-envelope pair matrix for the active target."""
        if r_safe_ij is None:
            self.r_safe_ij = torch.zeros(0, device=self.r_safe_ij.device)
        else:
            self.r_safe_ij = r_safe_ij

    def _sigma_edm(self, a_t: torch.Tensor) -> torch.Tensor:
        """Compute EDM-compatible noise level from bridge coefficient a_t.

        sigma_edm = h(1) * sqrt((1 - a_t) / a_t)

        EDM ``c_in = 1/sqrt(sigma^2 + sigma_data^2)`` normalizes the
        *consistent* input ``y_t = x_t / a_t`` to unit variance at **any**
        sigma, so the frozen denoiser does not blow up at large sigma (Boltz
        itself feeds sigma up to ``sigma_max * sigma_data`` at sampling step 0).
        ``sigma_edm_max`` is therefore optional: leave it ``None`` (ASBS) to
        preserve the consistent (y_t, sigma) pair.  Clamping while leaving
        ``y_t`` intact breaks that consistency (the network sees an input far
        larger than the claimed sigma) and is what produced NaN endpoints, so
        only set a finite cap when you specifically need to bound ``c_noise``.
        """
        sigma_edm = self.h1 * ((1.0 - a_t) / a_t).sqrt()
        if self.sigma_edm_max is not None:
            sigma_edm = sigma_edm.clamp(max=self.sigma_edm_max)
        return sigma_edm

    def _physics_fusion_control(
        self,
        u_base: torch.Tensor,
        x_hat_t: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor,
        s_atom: torch.Tensor,
        *,
        atom_mask: torch.Tensor | None,
        r_update: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Deprecated — PhysicsFusionAdapter was removed."""
        raise RuntimeError(
            "PhysicsFusionAdapter is removed; use shared_trunk_dual "
            "(DualHeadControlAdapter)."
        )

    # --- Deprecated PhysicsFusionAdapter implementation (kept for reference) ---
    # def _physics_fusion_control(...):
    #     ...

    def _assemble_adapter_control(
        self,
        adapter_out: torch.Tensor,
        x_hat_t: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor,
        *,
        atom_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map adapter head output to AM-SDE control ``u`` and endpoint ``x1_hat``."""
        cfg = getattr(getattr(self, "control_adapter", None), "config", None)
        sigma_data = float(getattr(cfg, "edm_sigma_data", 16.0)) if cfg else 16.0
        dtype = adapter_out.dtype
        sigma_sde_t, kappa_1t, bridge_gain_t = schedule_tensors(
            t, self.schedule, dtype=dtype,
        )
        u_control, x_hat_control, d_out, disp, c_out, c_in = assemble_endpoint_control(
            adapter_out,
            x_t,
            t,
            self.schedule,
            atom_mask=atom_mask,
            sigma_data=sigma_data,
        )
        self._last_D_displacement = d_out
        self._last_u_base = None
        self._last_d_score = None
        self._last_u_residual = None
        self._last_sigma_sde_t = sigma_sde_t
        bm_stats = {
            "D_rms": d_out.detach(),
            "disp_rms": disp.detach(),
            "u_control_rms": u_control.detach(),
            "bridge_gain_mean": bridge_gain_t.detach(),
            "c_out_mean": c_out.detach(),
            "c_in_mean": c_in.detach(),
        }
        self._last_bm_control_stats = bm_stats
        return u_control, x_hat_control

    def _forward_bms_control(
        self,
        x_t: torch.Tensor,
        sigma: torch.Tensor,
        *,
        atom_mask: torch.Tensor | None,
        network_condition_kwargs: dict[str, Any] | None,
        return_z_hat: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Bridge-native scaled-control forward for scaled-control head modes."""
        from tps_cofolding.core.bms_control_rollout import bms_control_forward
        from tps_cofolding.core.bridge import subtract_com

        u, z_hat, coeffs = bms_control_forward(
            self,
            x_t,
            sigma,
            atom_mask=atom_mask,
            network_condition_kwargs=network_condition_kwargs,
        )
        self._last_z_hat = z_hat.detach()
        self._last_bms_control_coeffs = {
            key: val.detach() if torch.is_tensor(val) else val
            for key, val in coeffs.items()
        }
        self._last_y_t = x_t.detach()
        self._last_sigma_edm = sigma.reshape(-1).detach()
        self._last_x_hat_denoiser = None
        self._last_bm_control_stats = {
            "z_hat_rms": z_hat.detach(),
            "u_control_rms": u.detach(),
        }

        u = subtract_com(u, atom_mask)
        mask_3d = _atom_mask_3d(atom_mask, u)
        if mask_3d is not None:
            u = u * mask_3d
            z_hat = z_hat * mask_3d

        if return_z_hat:
            return u, z_hat
        return u

    def _unified_control(
        self,
        x_hat_t: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor,
        s_atom: torch.Tensor,
        sigma_edm: torch.Tensor,
        *,
        atom_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Endpoint control via dual-head adapter displacement field."""
        from tps_cofolding.core.graph_builder import build_adapter_graph
        from tps_cofolding.core.adapter import DualHeadControlAdapter

        adapter = self.control_adapter
        assert isinstance(adapter, DualHeadControlAdapter)
        cfg = adapter.config
        amber_mode = str(getattr(cfg, "trunk_amber_mode", "total")).lower()
        energy_coords = _energy_coords_for_grad(
            str(getattr(cfg, "energy_grad_coords", "x_hat")),
            x_hat_t,
            x_t,
            atom_mask,
        )

        energy_mod = getattr(self, "energy_grad_module", None)
        if energy_mod is not None:
            nabla_E = energy_mod(energy_coords, atom_mask=atom_mask)
        elif amber_mode == "none":
            nabla_E = torch.zeros_like(x_t)
        else:
            nabla_E = oracle_nabla_e(
                energy_coords,
                self.energy_fn,
                mode=self._oracle_grad_mode,
                crash_dist=self.crash_guard_dist,
                atom_mask=atom_mask,
                adapter=self._mlip_adapter,
            )

        graph = build_adapter_graph(
            x_t,
            nabla_E,
            trunk_amber_mode=amber_mode,  # type: ignore[arg-type]
            term_groups=list(cfg.term_groups),
            pair_topk=cfg.pair_topk,
            pair_scalar_dim=cfg.pair_scalar_dim,
            atom_dim=cfg.atom_dim,
            r_safe_ij=(self.r_safe_ij if self.r_safe_ij.numel() > 0 else None),
            force_terms_fn=self.force_terms_fn if amber_mode == "per_term" else None,
            vdw_envelope_fraction=float(getattr(cfg, "vdw_envelope_fraction", 0.4)),
        )
        b, n, _ = x_t.shape
        nck = getattr(self, "_last_network_condition_kwargs", None)
        if bool(getattr(cfg, "use_boltz_pair_bias", True)):
            from tps_cofolding.training.adapter_boltz_conditioning import (
                attach_boltz_pair_edge_to_graph,
            )

            graph = attach_boltz_pair_edge_to_graph(
                graph,
                nck if isinstance(nck, dict) else None,
                batch_size=b,
                n_atoms=n,
            )
        x_hat_com = subtract_com(x_hat_t, atom_mask)
        x_t_com = subtract_com(x_t, atom_mask)
        score = (x_hat_t - x_t) / sigma_edm.view(-1, 1, 1).to(x_t.dtype).pow(2).clamp(
            min=1e-8,
        )
        if bool(getattr(self, "_detach_denoiser_features_for_adapter", False)):
            score = score.detach()
        _adapter_fp32: contextlib.AbstractContextManager[Any] = contextlib.nullcontext()
        if x_t.device.type == "cuda":
            _adapter_fp32 = torch.amp.autocast("cuda", enabled=False)
        adapter_kw: dict[str, Any] = {}
        nck_roll = getattr(self, "_last_network_condition_kwargs", None)
        if isinstance(nck_roll, dict) and "x1_hat_prev" in nck_roll:
            adapter_kw["x1_hat_prev"] = nck_roll["x1_hat_prev"]
        with _adapter_fp32:
            d_precond = adapter.control(
                graph,
                s_atom.float(),
                score.float(),
                sigma_edm.float(),
                t.float(),
                atom_mask=atom_mask,
                x_hat=x_hat_com.float(),
                x_t=x_t_com.float(),
                schedule=self.schedule,
                **adapter_kw,
            )
        d_precond = d_precond.to(x_t.dtype)
        u_control, x_hat_control = self._assemble_adapter_control(
            d_precond,
            x_hat_t,
            x_t,
            t,
            atom_mask=atom_mask,
        )
        self._last_x_hat_denoiser = x_hat_t
        return u_control, x_hat_control

    def forward(
        self,
        x_t: torch.Tensor,
        sigma: torch.Tensor,
        *,
        atom_mask: torch.Tensor | None = None,
        network_condition_kwargs: dict[str, Any] | None = None,
        return_x1_hat: bool = False,
        r_self_cond: torch.Tensor | None = None,
        self_cond_mode: SelfCondMode = "auto",
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Compute AM-SDE control u_theta(sigma, X_t) via denoiser endpoint prediction.

        If ``return_x1_hat`` is True, returns ``(u, x_hat_t)`` where ``x_hat_t``
        is the denoiser's clean-structure estimate at noise level ``sigma``.
        For scaled-control head modes (``bms_control`` / ``bm_control``), the second
        return value is the scaled control ``z_hat``, not a denoised endpoint.
        """
        if self.uses_scaled_control_mode():
            return self._forward_bms_control(
                x_t,
                sigma,
                atom_mask=atom_mask,
                network_condition_kwargs=network_condition_kwargs,
                return_z_hat=return_x1_hat,
            )

        batch_size = x_t.shape[0]
        if sigma.dim() == 0:
            sigma = sigma.expand(batch_size)
        sigma = sigma.reshape(-1)[:batch_size].to(dtype=torch.float32)

        state = bridge_state_from_sigma(sigma, self.schedule, self.h1)
        t = state.t.to(device=x_t.device, dtype=x_t.dtype)
        a_t = state.a.clamp(min=self.a_min, max=self.a_max)
        sigma_edm = sigma.to(device=x_t.device, dtype=x_t.dtype)
        if self.sigma_edm_max is not None:
            sigma_edm = sigma_edm.clamp(max=self.sigma_edm_max)

        a_3d = a_t.float().view(-1, 1, 1)
        # Option B (EDM-consistent): recentred y_t = (X_t - (1-a) X_0) / a.
        # Caller sets _x0_for_recentring on the raw (unwrapped) controller before
        # the forward call so the denoiser input is unbiased toward X_1 under
        # the coupled Gaussian-source bridge.  Falls back to legacy X_t/a when
        # x0 is absent (Dirac source X_0=0 case, e.g. rollout without paired x0).
        _x0 = getattr(self, "_x0_for_recentring", None)
        if _x0 is not None:
            y_t = (x_t - (1.0 - a_3d) * _x0.to(dtype=x_t.dtype, device=x_t.device)) / a_3d.clamp(min=1e-8)
        else:
            y_t = x_t / a_3d.clamp(min=1e-8)
        if _ASBS_NAN_DEBUG:
            _nan_report("in:x_t", x_t, t)
            _nan_report("in:a_t", a_t, t)
            _nan_report("in:sigma_edm", sigma_edm, t)
            _nan_report("in:y_t", y_t, t)

        nck = network_kwargs_for_preconditioned_forward(
            network_condition_kwargs,
            score_model=self.boltz.score_model,
        )
        r_sc = self._resolve_r_self_cond(
            r_self_cond,
            self_cond_mode=self_cond_mode,
            batch_size=batch_size,
            num_atoms=x_t.shape[1],
            device=x_t.device,
            dtype=x_t.dtype,
        )
        if r_sc is not None:
            nck["r_self_cond"] = r_sc
        self._last_network_condition_kwargs = network_condition_kwargs
        if "multiplicity" in nck:
            s_trunk = nck.get("s_trunk")
            if s_trunk is not None and torch.is_tensor(s_trunk):
                trunk_batch = max(int(s_trunk.shape[0]), 1)
                nck["multiplicity"] = batch_size // trunk_batch
            else:
                nck["multiplicity"] = batch_size

        if "multiplicity" in nck and "s_trunk" in nck:
            s_trunk = nck["s_trunk"]
            if torch.is_tensor(s_trunk):
                expected_expanded = int(s_trunk.shape[0]) * int(nck["multiplicity"])
                if expected_expanded != batch_size:
                    raise RuntimeError(
                        f"BoltzAdjointController: multiplicity={nck['multiplicity']} x "
                        f"s_trunk batch={s_trunk.shape[0]} = {expected_expanded} "
                        f"!= x_t batch={batch_size}. Check DataParallel scatter or "
                        f"network_condition_kwargs_for_batch."
                    )

        dev = x_t.device
        score_model = getattr(self.boltz, "score_model", None)
        with _eval_module_if_frozen(score_model):
            with self._boltz_inference_autocast(dev):
                with nvtx_range("bm_boltz_forward"):
                    x_hat_t, r_update = self._call_preconditioned_network_forward(
                        y_t, sigma_edm, network_condition_kwargs=nck,
                    )
        # Raw Boltz endpoint (before adapter assembly). Used for denoiser-endpoint
        # auxiliary supervision when the adapter owns the primary x1_hat path.
        self._last_x_hat_denoiser = x_hat_t
        self._last_r_update = r_update.detach() if r_update is not None else None
        if self.self_conditioning_enabled and self_cond_mode == "auto":
            self._self_cond_prev_x_hat = x_hat_t.detach()
        # Option B diagnostics/targets: store y_t, sigma for loss fns.
        self._last_y_t = y_t.detach()
        self._last_sigma_edm = sigma_edm.detach()

        if _ASBS_NAN_DEBUG:
            _nan_report("denoiser:x_hat_t", x_hat_t, t)
        u = endpoint_to_bridge_control_from_sigma(
            x_hat_t, x_t, sigma_edm, self.schedule, self.h1,
        )

        if self.control_adapter is None:
            self._last_u_base = u
            self._last_d_score = None
            self._last_u_residual = None
            self._last_bm_control_stats = {
                "u_base_rms": u.detach(),
                "u_control_base_rms": u.detach(),
                "u_control_rms": u.detach(),
                "u_control_resid_rms": u.new_zeros(()),
                "u_residual_rms": u.new_zeros(()),
            }

        if self.control_adapter is not None and not _is_edm_bare_mode(self):
            s_atom = (network_condition_kwargs or {}).get("s_atom")
            if s_atom is None:
                s_atom = nck.get("s_atom")
            if s_atom is not None and s_atom.shape[0] == 1 and batch_size > 1:
                s_atom = s_atom.expand(batch_size, -1, -1)

            from tps_cofolding.core.adapter import DualHeadControlAdapter

            if isinstance(self.control_adapter, DualHeadControlAdapter):
                if s_atom is None:
                    if not self._warned_missing_s_atom:
                        logger.warning(
                            "DualHeadControlAdapter requires s_atom; skipping.",
                        )
                        self._warned_missing_s_atom = True
                elif (
                    str(getattr(self.control_adapter.config, "trunk_amber_mode", "total")).lower()
                    == "per_term"
                    and self.force_terms_fn is None
                ):
                    if not self._warned_missing_s_atom:
                        logger.warning(
                            "trunk_amber_mode=per_term requires force_terms_fn; skipping.",
                        )
                        self._warned_missing_s_atom = True
                else:
                    u, x_hat_t = self._unified_control(
                        x_hat_t,
                        x_t,
                        t,
                        s_atom,
                        sigma_edm,
                        atom_mask=atom_mask,
                    )
            else:
                raise RuntimeError(
                    "Unsupported control adapter; use DualHeadControlAdapter "
                    "(endpoint control)."
                )

            # --- Deprecated: PhysicsFusionAdapter and LatentControlAdapter ---
            # elif isinstance(self.control_adapter, PhysicsFusionAdapter): ...
            # elif s_atom is not None:
            #     u = self.control_adapter(u, t, s_atom, atom_mask=atom_mask)

        mask_3d = _atom_mask_3d(atom_mask, u)
        if mask_3d is not None:
            u = u * mask_3d
        u_raw = u
        u = subtract_com(u, atom_mask)
        if mask_3d is not None:
            u = u * mask_3d

        adapter = getattr(self, "control_adapter", None)
        probe: dict[str, torch.Tensor] = {}
        if adapter is not None:
            adapter_probe = getattr(adapter, "_last_probe_tensors", None)
            if isinstance(adapter_probe, dict):
                probe.update(adapter_probe)
        probe["u_raw"] = u_raw
        probe["u_before_com"] = u_raw
        probe["u_control"] = u
        self._probe_tensors = probe

        if getattr(self, "control_probe_enabled", False) and getattr(self, "control_adapter", None) is not None:
            self._last_bm_control_stats = {
                **(getattr(self, "_last_bm_control_stats", None) or {}),
                "u_raw_rms": _tensor_rms(u_raw, atom_mask),
                "u_control_rms": _tensor_rms(u, atom_mask),
                "controller_com_fraction": _com_fraction(u_raw, atom_mask),
                "controller_noncom_fraction": _noncom_fraction(u_raw, atom_mask),
            }

        if return_x1_hat:  # returns x_hat_t (denoiser estimate at time t)
            return u, x_hat_t
        return u

    def _compute_ram_energy_gate(
        self,
        x_hat: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor,
        *,
        atom_mask: torch.Tensor | None,
        network_condition_kwargs: dict[str, Any] | None,
    ) -> torch.Tensor | None:
        mode = str(getattr(self, "ram_energy_gate", "none")).lower()
        if mode == "none":
            return None
        if mode == "trust":
            from tps_cofolding.training.energy_safety import endpoint_trust_gate

            r_safe = self.r_safe_ij if self.r_safe_ij.numel() > 0 else None
            return endpoint_trust_gate(
                x_hat,
                x_t,
                r_safe_ij=r_safe,
                atom_mask=atom_mask,
            )
        if mode == "silu":
            gate_module = getattr(self, "_ram_silu_gate", None)
            if gate_module is None:
                return None
            s_atom = (network_condition_kwargs or {}).get("s_atom")
            return gate_module(t, s_atom=s_atom)
        raise ValueError(f"Unknown ram_energy_gate mode: {mode!r}")

    def _bm_denoiser_endpoint(
        self,
        x_t: torch.Tensor,
        sigma: torch.Tensor,
        *,
        atom_mask: torch.Tensor | None,
        network_condition_kwargs: dict[str, Any] | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Raw Boltz denoiser endpoint and analytic BM control (no adapter assembly)."""
        batch_size = x_t.shape[0]
        if sigma.dim() == 0:
            sigma = sigma.expand(batch_size)
        sigma = sigma.reshape(-1)[:batch_size].to(dtype=torch.float32)
        state = bridge_state_from_sigma(sigma, self.schedule, self.h1)
        a_t = state.a.clamp(min=self.a_min, max=self.a_max)
        sigma_edm = sigma.to(device=x_t.device, dtype=x_t.dtype)
        if self.sigma_edm_max is not None:
            sigma_edm = sigma_edm.clamp(max=self.sigma_edm_max)
        a_3d = a_t.float().view(-1, 1, 1)
        _x0 = getattr(self, "_x0_for_recentring", None)
        if _x0 is not None:
            y_t = (
                x_t - (1.0 - a_3d) * _x0.to(dtype=x_t.dtype, device=x_t.device)
            ) / a_3d.clamp(min=1e-8)
        else:
            y_t = x_t / a_3d.clamp(min=1e-8)
        nck = network_kwargs_for_preconditioned_forward(
            network_condition_kwargs,
            score_model=self.boltz.score_model,
        )
        self._last_network_condition_kwargs = network_condition_kwargs
        dev = x_t.device
        _no_amp: contextlib.AbstractContextManager[Any] = contextlib.nullcontext()
        if dev.type == "cuda":
            _no_amp = torch.amp.autocast("cuda", enabled=False)
        with _no_amp:
            with nvtx_range("bm_boltz_forward"):
                x_hat, r_update = self._call_preconditioned_network_forward(
                    y_t, sigma_edm, network_condition_kwargs=nck,
                )
        self._last_x_hat_denoiser = x_hat
        self._last_r_update = r_update.detach() if r_update is not None else None
        u_bm = endpoint_to_bridge_control_from_sigma(
            x_hat, x_t, sigma_edm, self.schedule, self.h1,
        )
        if atom_mask is not None:
            mask_3d = _atom_mask_3d(atom_mask, u_bm)
            if mask_3d is not None:
                u_bm = u_bm * mask_3d
                x_hat = x_hat * mask_3d
        return u_bm, x_hat

    def ram_endpoint_adjoint_forward(
        self,
        x_t: torch.Tensor,
        sigma: torch.Tensor,
        *,
        atom_mask: torch.Tensor | None = None,
        network_condition_kwargs: dict[str, Any] | None = None,
        compute_openmm: bool = True,
    ) -> dict[str, torch.Tensor]:
        """BM endpoint + gated physics + adapter residual for RAM adjoint training."""
        u_bm, x_hat = self._bm_denoiser_endpoint(
            x_t,
            sigma,
            atom_mask=atom_mask,
            network_condition_kwargs=network_condition_kwargs,
        )
        batch_size = x_t.shape[0]
        sig = sigma.reshape(-1)[:batch_size].to(dtype=torch.float32)
        state = bridge_state_from_sigma(sig, self.schedule, self.h1)
        t = state.t.to(device=x_t.device, dtype=x_t.dtype)
        grad_e_xhat = torch.zeros_like(x_hat)
        if compute_openmm and self.energy_fn is not None:
            grad_e_xhat = safe_amoeba_call(
                x_hat,
                self.energy_fn,
                crash_dist=self.crash_guard_dist,
                atom_mask=atom_mask,
            )
        residual = torch.zeros_like(x_hat)
        adapter = getattr(self, "control_adapter", None)
        if adapter is not None and hasattr(adapter, "ram_residual_forward"):
            s_atom = (network_condition_kwargs or {}).get("s_atom")
            ram_kw: dict[str, Any] = {
                "s_atom": s_atom,
                "atom_mask": atom_mask,
                "schedule": self.schedule,
                "network_condition_kwargs": network_condition_kwargs,
                "grad_e_xhat": grad_e_xhat,
            }
            from tps_cofolding.core.adapter import DualHeadControlAdapter as PhysicsReprControlAdapter

            if isinstance(adapter, PhysicsReprControlAdapter) and self.force_terms_fn is not None:
                ram_kw["force_terms"] = self.force_terms_fn(x_hat)
            residual = adapter.ram_residual_forward(x_hat, x_t, t, **ram_kw)
        energy_gate = self._compute_ram_energy_gate(
            x_hat,
            x_t,
            t,
            atom_mask=atom_mask,
            network_condition_kwargs=network_condition_kwargs,
        )
        return {
            "u_bm": u_bm,
            "x_hat": x_hat,
            "grad_e_xhat": grad_e_xhat.detach(),
            "residual": residual,
            "energy_gate": energy_gate,
        }

    def _boltz_inference_autocast(
        self, device: torch.device,
    ) -> contextlib.AbstractContextManager[Any]:
        """Autocast for Boltz denoiser forward (bf16 training + inference when configured)."""
        if device.type != "cuda":
            return contextlib.nullcontext()
        if torch.is_grad_enabled():
            dtype = self.train_amp_dtype
            if dtype is None:
                dtype = self.boltz_inference_dtype
        else:
            dtype = self.boltz_inference_dtype
        if dtype is None or dtype == torch.float32:
            return torch.amp.autocast("cuda", enabled=False)
        return torch.amp.autocast("cuda", dtype=dtype)

    def _resolve_r_self_cond(
        self,
        r_self_cond: torch.Tensor | None,
        *,
        self_cond_mode: SelfCondMode,
        batch_size: int,
        num_atoms: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        """Resolve self-conditioning coordinates for the denoiser forward."""
        if not self.self_conditioning_enabled:
            return None
        if self_cond_mode == "none":
            return None
        if self_cond_mode == "provided":
            return r_self_cond
        if r_self_cond is not None:
            return r_self_cond
        prev = self._self_cond_prev_x_hat
        if prev is not None and int(prev.shape[0]) != int(batch_size):
            return None
        return prev

    def _call_preconditioned_network_forward(
        self,
        x_noisy: torch.Tensor,
        sigma_t_hat: torch.Tensor,
        *,
        network_condition_kwargs: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run denoiser forward; return ``(x_hat, r_update)``.

        When ``karras_head_mode='boltz_y_bms'``, assembles ``x_hat`` with BMS-optimal
        ``c_skip`` / ``c_out`` while keeping Boltz ``c_in`` / ``c_noise`` for F_net.
        Otherwise delegates to Boltz ``preconditioned_network_forward`` (EDM).
        """
        if self.uses_bms_forward_precond():
            if (
                self._preconditioned_pfn_compiled is not None
                and not torch.is_grad_enabled()
            ):
                logger.warning(
                    "BMS forward precond: skipping compiled Boltz PFN; using eager "
                    "preconditioned_score_forward",
                )
            bms_kw = getattr(self, "_bms_precond_forward_kwargs", {}) or {}
            tracker = getattr(self, "bms_precond_tracker", None)
            if tracker is not None and not torch.is_grad_enabled():
                precond_cfg = tracker.config
                sig_batch = sigma_t_hat.reshape(-1).to(dtype=torch.float32)
                if sig_batch.numel() == 1 and x_noisy.shape[0] > 1:
                    sig_batch = sig_batch.expand(x_noisy.shape[0])
                bms_kw = {
                    "c_xg": (
                        float(tracker.c_xg_used())
                        if precond_cfg.uses_covariance()
                        else 0.0
                    ),
                    "c_out_mode": str(precond_cfg.c_out_mode),
                    "empirical_c_out": (
                        tracker.c_out_for_sigma(sig_batch)
                        if precond_cfg.uses_empirical_c_out()
                        else None
                    ),
                }
            x_hat, r_update = preconditioned_score_forward(
                self.boltz,
                x_noisy,
                sigma_t_hat,
                network_condition_kwargs=network_condition_kwargs,
                precond_mode="bms",
                h1=self.h1,
                sigma_data=self._resolve_sigma_data(),
                c_xg=float(bms_kw.get("c_xg", 0.0)),
                c_out_mode=bms_kw.get("c_out_mode", "min"),
                empirical_c_out=bms_kw.get("empirical_c_out"),
            )
            return x_hat, r_update

        if (
            self._preconditioned_pfn_compiled is not None
            and not torch.is_grad_enabled()
        ):
            x_hat = self._preconditioned_pfn_compiled(
                x_noisy,
                sigma_t_hat,
                network_condition_kwargs=network_condition_kwargs,
            )
            return x_hat, None
        pfn = self._preconditioned_pfn_uncompiled
        if pfn is not None:
            x_hat = pfn(
                x_noisy,
                sigma_t_hat,
                network_condition_kwargs=network_condition_kwargs,
            )
            return x_hat, None
        x_hat = self.boltz.preconditioned_network_forward(
            x_noisy,
            sigma_t_hat,
            network_condition_kwargs=network_condition_kwargs,
        )
        return x_hat, None

    def denoiser_x_hat_forward(
        self,
        y_t: torch.Tensor,
        sigma: torch.Tensor,
        *,
        network_condition_kwargs: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        """Public denoiser endpoint query respecting ``karras_head_mode``."""
        nck = network_kwargs_for_preconditioned_forward(
            network_condition_kwargs or {},
            score_model=getattr(self.boltz, "score_model", None),
        )
        x_hat, _ = self._call_preconditioned_network_forward(
            y_t,
            sigma,
            network_condition_kwargs=nck,
        )
        return x_hat

    def enable_boltz_denoiser_compile(self, mode: str = "reduce-overhead") -> None:
        """Compile ``boltz.preconditioned_network_forward`` for no-grad rollouts."""
        if self._denoiser_compiled:
            return
        if self.uses_bms_forward_precond():
            logger.info(
                "Skipping Boltz PFN compile: karras_head_mode='boltz_y_bms' uses "
                "preconditioned_score_forward (eager assembly)",
            )
            return
        pfn_raw = self.boltz.preconditioned_network_forward
        self._preconditioned_pfn_uncompiled = pfn_raw
        try:
            from tps_cofolding.backends.boltz.gpu_core import (
                _first_dir_with_cuda_h,
                _prepend_cpath_for_cuda_toolkit,
            )

            cuda_inc = _first_dir_with_cuda_h()
            if cuda_inc is not None:
                _prepend_cpath_for_cuda_toolkit(cuda_inc)
            elif torch.cuda.is_available():
                logger.warning(
                    "enable_boltz_denoiser_compile: cuda.h not found; "
                    "torch.compile may fail when Triton builds GPU helpers",
                )
            self._preconditioned_pfn_compiled = torch.compile(pfn_raw, mode=mode)
            self._denoiser_compiled = True
            logger.info(
                "BoltzAdjointController denoiser compiled (mode=%s; no-grad rollouts only)",
                mode,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "torch.compile failed for Boltz denoiser (mode=%s): %s; continuing eager",
                mode,
                exc,
            )
            self._preconditioned_pfn_compiled = None
            self._denoiser_compiled = False

    def enable_torch_compile(
        self,
        mode: str = "reduce-overhead",
        *,
        dynamic: bool = False,
        scope: str = "auto",
    ) -> None:
        """Compile inner-loop hot path for training (CUDA graphs when supported).

        Parameters
        ----------
        scope:
            ``auto`` or ``forward`` — compile the controller ``forward`` path.
            ``adapter`` — deprecated alias for ``forward``.
        """
        resolved = str(scope).lower()
        if resolved not in {"auto", "adapter", "forward"}:
            raise ValueError(f"Unknown compile scope: {scope!r}")

        if getattr(self, "_forward_compiled", False):
            return

        try:
            self._forward_uncompiled = self.forward
            self.forward = torch.compile(  # type: ignore[method-assign]
                self._forward_uncompiled,
                mode=mode,
                dynamic=dynamic,
            )
            self._forward_compiled = True
            logger.info(
                "BoltzAdjointController.forward compiled (mode=%s, dynamic=%s, scope=%s)",
                mode,
                dynamic,
                resolved,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "torch.compile failed for scope=%s (mode=%s): %s; continuing eager",
                resolved,
                mode,
                exc,
            )
            self._forward_compiled = False
            self._adapter_compiled = False

    def enable_score_model_compile(
        self,
        mode: str = "default",
        *,
        dynamic: bool = False,
    ) -> None:
        """Compile only ``boltz.score_model`` (narrower scope than full forward)."""
        if getattr(self, "_score_model_compiled", False):
            return
        score_model = getattr(self.boltz, "score_model", None)
        if score_model is None:
            logger.warning("enable_score_model_compile: no score_model on boltz bundle")
            return
        try:
            compiled = torch.compile(score_model, mode=mode, dynamic=dynamic)
            self.boltz.score_model = compiled
            self._score_model_compiled = True
            logger.info(
                "Boltz score_model compiled (mode=%s, dynamic=%s)",
                mode,
                dynamic,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "torch.compile failed for score_model (mode=%s): %s; continuing eager",
                mode,
                exc,
            )
            self._score_model_compiled = False

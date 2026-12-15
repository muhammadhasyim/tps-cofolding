"""The Boltz-2 kernel a campaign asks for."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from tps_cofolding.campaign.integrators import INTEGRATOR_AF3
from tps_cofolding.tps.path import TPSForwardKernel
from tps_cofolding.enhanced.tempering.options import (
    _gate_record,
    apply_tempering_direction,
    apply_tempering_gate,
    effective_pcn_noise_frame,
    enable_tilt_recording,
    resolve_tempering_bounds,
    resolve_tempering_direction,
    resolve_tempering_gate,
)

__all__ = [
    "build_live_boltz_kernel",
    "build_live_boltz_score_tempering_kernel",
    "build_live_kernel_for_backend",
    "resolve_schedule_power",
]


def resolve_schedule_power(
    campaign_cfg: dict[str, Any] | None,
    *,
    default: float = 2.0,
) -> float:
    """Return ``adjoint_sde.schedule_power``, else ``default`` (production gate).

    ``0`` ungates Heun/Euler score tempering on every interior churn step.
    Omitted campaigns keep the historical ``2.0`` ramp.
    """
    if campaign_cfg is None:
        return float(default)
    adjoint = campaign_cfg.get("adjoint_sde") or {}
    raw = adjoint.get("schedule_power")
    if raw is None:
        return float(default)
    value = float(raw)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(
            f"adjoint_sde.schedule_power must be finite and >= 0; got {raw!r}",
        )
    return value


def build_live_kernel_for_backend(
    campaign_cfg: dict[str, Any],
    *,
    yaml_path: Path,
    device: str,
    backend: str = "boltz2",
    n_sde_steps: int | None = None,
    multiplicity: int = 1,
    seed: int | None = None,
    score_tempering: bool = False,
    schedule_power: float = 2.0,
    model_id: str | None = None,
) -> tuple[TPSForwardKernel, dict[str, Any]]:
    """Dispatch TPS kernel construction by backend name."""
    from tps_cofolding.backends.registry import resolve_cli_backend

    schedule_power = resolve_schedule_power(campaign_cfg, default=schedule_power)
    name = resolve_cli_backend(backend=backend)
    if name == "boltz2":
        if score_tempering:
            return build_live_boltz_score_tempering_kernel(
                campaign_cfg,
                yaml_path=yaml_path,
                device=device,
                n_sde_steps=n_sde_steps,
                multiplicity=multiplicity,
                seed=seed,
                schedule_power=schedule_power,
                model_id=model_id,
            )
        return build_live_boltz_kernel(
            campaign_cfg,
            yaml_path=yaml_path,
            device=device,
            n_sde_steps=n_sde_steps,
            multiplicity=multiplicity,
            seed=seed,
        )
    raise ValueError(f"unknown backend {name!r}; the supported backend is 'boltz2'")


def build_live_boltz_kernel(
    campaign_cfg: dict[str, Any],
    *,
    yaml_path: Path,
    device: str,
    n_sde_steps: int | None = None,
    integrator: str | None = None,
    multiplicity: int = 1,
    seed: int | None = None,
) -> tuple[TPSForwardKernel, dict[str, Any]]:
    """Build the untempered Boltz kernel: Algorithm 18 through the shared step.

    The label written to the checkpoint is ``af3`` when the campaign asks for
    it (or names no integrator) and ``heun_churn`` when it names one of the
    Heun kernels: an untempered ladder always ran the churn branch, and that
    branch is Algorithm 18 with the pre-noise score direction.
    """
    from tps_cofolding.backends.boltz2.session import build_boltz2_session
    from tps_cofolding.backends.boltz2.kernel import BoltzHeunKernel
    from tps_cofolding.campaign.integrators import INTEGRATOR_HEUN_CHURN, resolve_campaign_integrator

    if integrator is None:
        integrator = resolve_campaign_integrator(campaign_cfg)
        if integrator != INTEGRATOR_AF3:
            integrator = INTEGRATOR_HEUN_CHURN

    session = build_boltz2_session(
        yaml_path,
        out_dir=Path("."),
        device=device,
        cfg=campaign_cfg,
        multiplicity=multiplicity,
        seed=seed,
    )
    sys_cfg = campaign_cfg.get("system") or {}
    diffusion_steps = int(sys_cfg.get("diffusion_steps", 32))
    rollout_steps = int(session.n_sde_steps)
    resolved_steps = (
        int(n_sde_steps)
        if n_sde_steps is not None
        else min(diffusion_steps, rollout_steps)
    )
    core = session.bundle.core
    core.sampling_solver = "af3"
    core.always_direction = False
    if integrator == INTEGRATOR_AF3:
        apply_tempering_direction(resolve_tempering_direction(campaign_cfg, integrator=INTEGRATOR_AF3), core)
    kernel = BoltzHeunKernel(core, n_steps=resolved_steps, schedule_power=resolve_schedule_power(campaign_cfg, default=0.0))
    context = {
        "session": session,
        "integrator": integrator,
        "n_sde_steps": resolved_steps,
        "sampler_params": core.af3_params.fingerprint_dict(),
        "tempering_direction": core.tempering_direction,
    }
    return kernel, context


def build_live_boltz_score_tempering_kernel(
    campaign_cfg: dict[str, Any],
    *,
    yaml_path: Path,
    device: str,
    n_sde_steps: int | None = None,
    multiplicity: int = 1,
    seed: int | None = None,
    schedule_power: float = 2.0,
    model_id: str | None = None,
) -> tuple[TPSForwardKernel, dict[str, Any]]:
    """Build a Boltz score-tempering kernel for replica exchange.

    Integrator selection (from ``rollout.integrator`` / ``system.integrator``):

    * ``euler`` / ``reverse_sde`` / ``reverse_sde_euler`` → refused: the reverse-SDE Euler kernel is not part
      of this release.
    * ``heun`` / ``heun_churn`` → :class:`BoltzHeunKernel` with churn mean-shift.
    * ``stochastic_heun`` / ``heun_sde`` → refused: the stochastic Heun integrator is not part of this release.

    ``model_id`` names the conditioning of the trunk; this release has ``boltz2`` (full alignment) only.
    """
    from tps_cofolding.backends.boltz2.conditioning import IdentityConditioning, perturbation_from_id
    from tps_cofolding.backends.boltz2.session import build_boltz2_session

    resolved_model = str(
        model_id
        or (campaign_cfg.get("study") or {}).get("model_id")
        or (campaign_cfg.get("system") or {}).get("model_id")
        or "boltz2"
    ).strip()
    perturbation = perturbation_from_id(resolved_model)
    feats_perturbation = None
    if not isinstance(perturbation, IdentityConditioning):
        # MSA-level perturbations must run before the trunk.
        if hasattr(perturbation, "perturb_feats"):
            feats_perturbation = perturbation

    session = build_boltz2_session(
        yaml_path,
        out_dir=Path("."),
        device=device,
        cfg=campaign_cfg,
        multiplicity=multiplicity,
        seed=seed,
        feats_perturbation=feats_perturbation,
    )
    sys_cfg = campaign_cfg.get("system") or {}
    diffusion_steps = int(sys_cfg.get("diffusion_steps", 32))
    rollout_steps = int(session.n_sde_steps)
    resolved_steps = (
        int(n_sde_steps)
        if n_sde_steps is not None
        else min(diffusion_steps, rollout_steps)
    )
    adjoint = campaign_cfg.get("adjoint_sde") or {}
    schedule_power = resolve_schedule_power(campaign_cfg, default=schedule_power)
    sigma_min_stop = adjoint.get("schedule_sigma_min")
    sigma_tempering_max, sigma_tempering_min = resolve_tempering_bounds(campaign_cfg)
    from tps_cofolding.campaign.integrators import (
        INTEGRATOR_HEUN_CHURN,
        INTEGRATOR_STOCHASTIC_HEUN,
        resolve_campaign_integrator,
    )

    integrator_name = resolve_campaign_integrator(campaign_cfg)
    use_af3 = integrator_name == INTEGRATOR_AF3
    use_karras_heun = integrator_name == INTEGRATOR_HEUN_CHURN
    use_stochastic_heun = integrator_name == INTEGRATOR_STOCHASTIC_HEUN

    tempering_gate = resolve_tempering_gate(campaign_cfg)
    apply_tempering_gate(tempering_gate, session.bundle.core)
    tempering_direction = resolve_tempering_direction(
        campaign_cfg, integrator=INTEGRATOR_AF3 if use_af3 else integrator_name,
    )
    apply_tempering_direction(tempering_direction, session.bundle.core)
    base_context = {
        "session": session,
        "n_sde_steps": resolved_steps,
        "schedule_power": float(schedule_power),
        "tempering_gate": _gate_record(tempering_gate),
        "tempering_direction": tempering_direction,
        "pcn_noise_frame": effective_pcn_noise_frame(campaign_cfg),
        "model_id": resolved_model,
        "conditioning_id": getattr(perturbation, "conditioning_id", resolved_model),
    }

    if use_af3:
        from tps_cofolding.backends.boltz2.kernel import BoltzHeunKernel

        core = session.bundle.core
        core.sampling_solver = "af3"
        enable_tilt_recording(campaign_cfg, core)
        # Algorithm 18 has its own noise floor: no ramp unless the campaign asks.
        schedule_power = resolve_schedule_power(campaign_cfg, default=0.0)
        base_context["schedule_power"] = float(schedule_power)
        kernel = BoltzHeunKernel(core, n_steps=resolved_steps, schedule_power=float(schedule_power))
        base_context["integrator"] = INTEGRATOR_AF3
        base_context["sampler_params"] = core.af3_params.fingerprint_dict()
        return kernel, base_context

    if use_karras_heun:
        from tps_cofolding.backends.boltz2.kernel import BoltzHeunKernel

        session.bundle.core._always_record_score_tempering_stats = True
        enable_tilt_recording(campaign_cfg, session.bundle.core)
        kernel = BoltzHeunKernel(
            session.bundle.core,
            n_steps=resolved_steps,
            schedule_power=float(schedule_power),
        )
        base_context["integrator"] = "heun_churn"
        return kernel, base_context

    raise ValueError(
        f"rollout.integrator: {integrator_name!r} is not supported: this release does not include the reverse-SDE "
        "Euler kernel or the stochastic Heun integrator; use rollout.integrator: af3",
    )

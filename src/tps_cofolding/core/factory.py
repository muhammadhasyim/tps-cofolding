"""Build DualHeadControlAdapter (base_trunk_dual) from campaign YAML."""

from __future__ import annotations

import logging
import warnings
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn

from tps_cofolding.training.adapter_types import (
    normalize_control_adapter_type,
    resolve_trunk_amber_mode,
)
from tps_cofolding.core.bridge import AdjointNoiseSchedule
from tps_cofolding.core.controller import BoltzAdjointController
from tps_cofolding.training.adjoint_symmetry import AdjointSymmetryConfig

logger = logging.getLogger(__name__)

BM_ARCHITECTURES: frozenset[str] = frozenset({"boltz_endpoint", "edm_bare"})

_DEPRECATED_BM_ARCHITECTURES: frozenset[str] = frozenset(
    {"boltz_endpoint_adapter", "boltz_endpoint_amber", "boltz_endpoint_phys"},
)


def resolve_bm_architecture(bm_cfg: dict[str, Any]) -> str:
    """Return canonical ``bridge_matching.architecture`` key."""
    arch = str(bm_cfg.get("architecture", "")).strip().lower()
    if arch in _DEPRECATED_BM_ARCHITECTURES:
        raise ValueError(
            f"bridge_matching.architecture={arch!r} is no longer supported on the BM "
            "pretrain entrypoint. Use architecture: boltz_endpoint (plain Boltz/IPA "
            "denoiser) for stage-1 bridge matching, or configure "
            "adjoint_sde.control_adapter for adapter/amber/phys arms in stage-2 ASBS."
        )
    if arch not in BM_ARCHITECTURES:
        raise ValueError(
            "bridge_matching.architecture must be one of "
            f"{sorted(BM_ARCHITECTURES)}, got {bm_cfg.get('architecture')!r}. "
            "Legacy control_param / bm_loss_mode / adapter.type options are "
            "no longer accepted on the BM entrypoint."
        )
    return arch


def _arch_adapter_defaults(arch: str, adapter_cfg: dict) -> dict:
    """Return canonical adapter config dict for the given architecture."""
    result = dict(adapter_cfg)
    result["enabled"] = True
    result["control_param"] = "endpoint"
    result["direct_readout"] = "vector"
    result["readout_init"] = "zero"
    result["use_blended_endpoint"] = True
    result.setdefault("endpoint_blend_alpha_init", 0.0)
    if arch == "boltz_endpoint_adapter":
        result["trunk_use_amber"] = False
    elif arch == "boltz_endpoint_amber":
        result["trunk_use_amber"] = True
    elif arch == "boltz_endpoint_phys":
        result["type"] = "phys_trunk_dual"
        result["trunk_use_amber"] = True
    else:
        raise ValueError(f"Unknown adapter architecture: {arch!r}.")
    return result


def apply_edm_bare_defaults(bm_cfg: dict[str, Any]) -> None:
    """Pin ``architecture: edm_bare`` rollout and adapter defaults in place."""
    bm_cfg["bm_loss_mode"] = "precond_head_fast"
    bm_cfg["bridge_sigma_sampling"] = "edm_log_normal"
    bm_cfg.setdefault("preserve_uniform_t_objective", True)
    bm_cfg.setdefault("edm_P_mean", -1.2)
    bm_cfg.setdefault("edm_P_std", 1.2)
    bm_cfg["train_control_adapter"] = False
    adapter_cfg = dict(bm_cfg.get("control_adapter") or {})
    adapter_cfg["enabled"] = False
    bm_cfg["control_adapter"] = adapter_cfg
    bm_cfg.setdefault("rollout_sampler", "edm_bridge")
    bm_cfg.setdefault("rollout_time_grid_scheme", "karras_kappa")
    bm_cfg.setdefault("rollout_integrator", "heun")
    bm_cfg.setdefault("rollout_n_sde_steps", 32)


def apply_bm_architecture_defaults(bm_cfg: dict[str, Any]) -> str:
    """Pin architecture-derived BM settings in place. Returns architecture key."""
    arch = resolve_bm_architecture(bm_cfg)
    if arch == "edm_bare":
        apply_edm_bare_defaults(bm_cfg)
    else:
        bm_cfg["bm_loss_mode"] = "endpoint"
        adapter_cfg = dict(bm_cfg.get("control_adapter") or {})
        adapter_cfg["enabled"] = False
        bm_cfg["control_adapter"] = adapter_cfg
    bm_cfg["_architecture_defaults_applied"] = True
    return arch


def _reject_legacy_bm_options(bm_cfg: dict[str, Any]) -> None:
    """Validate that architecture is in the supported set."""
    resolve_bm_architecture(bm_cfg)


def _count_module_parameters(module: nn.Module) -> int:
    """Count trainable parameters, skipping LazyLinear uninitialized weights."""
    from torch.nn.parameter import UninitializedParameter

    total = 0
    for param in module.parameters():
        if isinstance(param, UninitializedParameter):
            continue
        total += param.numel()
    return total


def _canonical_adapter_control(adapter_cfg: dict[str, Any]) -> str:
    """Resolve deprecated control_param aliases to canonical values."""
    from tps_cofolding.core.bridge import normalize_control_param

    raw_param = str(adapter_cfg.get("control_param", "endpoint"))
    canonical, _ = normalize_control_param(raw_param)
    return canonical


def _adapter_arch_flags(adapter_cfg: dict[str, Any]) -> dict[str, Any]:
    """Shared architecture flags for base_trunk_dual and phys_trunk_dual."""
    return {
        "inject_denoiser_features": bool(
            adapter_cfg.get("inject_denoiser_features", True),
        ),
        "endpoint_self_conditioning": bool(
            adapter_cfg.get("endpoint_self_conditioning", False),
        ),
        "use_edm_preconditioning": bool(
            adapter_cfg.get("use_edm_preconditioning", True),
        ),
        "edm_sigma_data": float(adapter_cfg.get("edm_sigma_data", 16.0)),
        "use_fourier_bridge_time": bool(
            adapter_cfg.get("use_fourier_bridge_time", True),
        ),
        "head_per_layer_time_adaln": bool(
            adapter_cfg.get("head_per_layer_time_adaln", True),
        ),
        "use_boltz_pair_bias": bool(adapter_cfg.get("use_boltz_pair_bias", True)),
        "boltz_pair_dim": int(adapter_cfg.get("boltz_pair_dim", 128)),
        "force_eps": float(adapter_cfg.get("force_eps", 1e-2)),
        "alpha_init": float(adapter_cfg.get("alpha_init", 0.0)),
    }


_VALID_RAM_LOSS_MODES = frozenset({"precond_head_fast"})
_VALID_KARRAS_HEAD_MODES = frozenset({"boltz_y", "boltz_y_bms", "eta_bridge"})
_VALID_BMS_KARRAS_HEAD_MODES = frozenset({"boltz_y", "boltz_y_bms", "eta_bridge", "bms_control"})
_VALID_BM_KARRAS_HEAD_MODES = _VALID_BMS_KARRAS_HEAD_MODES | {"bm_control"}


def _is_edm_bare_asbs_config(sde_cfg: dict[str, Any]) -> bool:
    """True when ASBS uses denoiser-only control + Boltz-shared corrector."""
    corrector = sde_cfg.get("corrector") or {}
    if str(corrector.get("architecture", "")).lower() == "boltz_endpoint_shared":
        return True
    adapter = sde_cfg.get("control_adapter") or {}
    return str(adapter.get("control_param", "")).lower() == "edm_bare"


def apply_asbs_corrector_defaults(sde_cfg: dict[str, Any]) -> None:
    """Pin Boltz endpoint-shared corrector defaults for ASBS adjoint training."""
    corrector = sde_cfg.setdefault("corrector", {})
    if not bool(corrector.get("enabled", False)):
        return
    corrector.setdefault("architecture", "boltz_endpoint_shared")
    corrector.setdefault("sigma_cond", "sigma_min")
    corrector.setdefault("reverse_precond", False)
    sde_cfg.setdefault("train_boltz_corrector", True)


def apply_bms_training_defaults(sde_cfg: dict[str, Any]) -> None:
    """Pin BMS defaults: no corrector, no CM steps, energy-only collection target."""
    if str(sde_cfg.get("training_mode", "") or "").lower() != "bms":
        return
    corrector = sde_cfg.setdefault("corrector", {})
    corrector["enabled"] = False
    sde_cfg["train_boltz_corrector"] = False
    asbs = sde_cfg.setdefault("asbs", {})
    asbs["M_crt"] = 0
    sde_cfg.setdefault("ram_loss_mode", "precond_head_fast")
    sde_cfg.setdefault("bms_xi_variant", "alt")
    sde_cfg.setdefault("bms_c_variate", "gamma")
    sde_cfg.setdefault("bms_source_weight", False)
    sde_cfg.setdefault("bms_loss_mode", "scaled_control_z")
    sde_cfg.setdefault("ram_loss_weighting", "bms_target_var")
    sde_cfg.setdefault("karras_head_mode", "boltz_y")


def _validate_bms_training_config(sde_cfg: dict[str, Any]) -> None:
    """Validate Bridge Matching Sampler (BMS) adjoint training configuration."""
    if str(sde_cfg.get("training_mode", "") or "").lower() != "bms":
        return
    corrector_cfg = sde_cfg.get("corrector") or {}
    if bool(corrector_cfg.get("enabled", False)):
        raise ValueError("BMS training requires corrector.enabled=false")
    if bool(sde_cfg.get("train_boltz_corrector", False)):
        raise ValueError("BMS training requires train_boltz_corrector=false")
    asbs = sde_cfg.get("asbs") or {}
    if int(asbs.get("M_crt", 0)) > 0:
        raise ValueError("BMS training requires asbs.M_crt=0 (no corrector matching)")
    variant = str(sde_cfg.get("bms_xi_variant", "alt")).lower()
    if variant not in ("standard", "alt"):
        raise ValueError(f"bms_xi_variant must be 'standard' or 'alt', got {variant!r}")
    c_var = str(sde_cfg.get("bms_c_variate", "gamma")).lower()
    if c_var not in ("gamma", "learned"):
        raise ValueError(f"bms_c_variate must be 'gamma' or 'learned', got {c_var!r}")
    if c_var == "learned" and variant == "alt":
        raise ValueError(
            "BMS learned control variate (bms_c_variate='learned') requires "
            "bms_xi_variant='standard'",
        )
    source = sde_cfg.get("source")
    if not isinstance(source, dict):
        raise ValueError("BMS training requires adjoint_sde.source (Gaussian prior)")
    weight = str(sde_cfg.get("ram_loss_weighting", "bms_target_var")).lower()
    if weight not in ("none", "kappa_over_cout", "bms_target_var"):
        raise ValueError(
            f"BMS ram_loss_weighting must be 'none', 'kappa_over_cout', or "
            f"'bms_target_var', got {weight!r}",
        )
    if weight == "kappa_over_cout":
        logger.warning(
            "BMS training with ram_loss_weighting='kappa_over_cout' is inert over "
            "most of the EDM ladder (clamp(min=1)); prefer 'bms_target_var'.",
        )
    karras_head = str(sde_cfg.get("karras_head_mode", "boltz_y")).lower()
    if karras_head == "bm_control":
        raise ValueError(
            "karras_head_mode='bm_control' is BM-pretrain-only; "
            "use 'bms_control' for BMS adjoint training",
        )
    if karras_head not in _VALID_BMS_KARRAS_HEAD_MODES:
        raise ValueError(
            f"BMS karras_head_mode must be one of {sorted(_VALID_BMS_KARRAS_HEAD_MODES)}, "
            f"got {karras_head!r}",
        )
    if karras_head == "boltz_y":
        logger.info(
            "BMS karras_head_mode='boltz_y': Option B vanilla EDM preconditioning; "
            "on/off-policy mixing changes endpoint targets only",
        )
    elif karras_head == "boltz_y_bms":
        logger.info(
            "BMS karras_head_mode='boltz_y_bms': forward and loss use BMS-optimal "
            "c_skip/c_out (F_net input scaling unchanged)",
        )
    elif karras_head == "bms_control":
        logger.info(
            "BMS karras_head_mode='bms_control': bridge-native scaled-control regression "
            "with per-sigma-bin EMA preconditioning statistics",
        )
        weight = str(sde_cfg.get("ram_loss_weighting", "bms_target_var")).lower()
        if weight not in ("none",):
            logger.warning(
                "BMS scaled-control (karras_head_mode='bms_control'): "
                "ram_loss_weighting=%r is inert; F-space head loss embeds 1/c_out^2. "
                "Use endpoint heads (boltz_y_bms) for bms_target_var weighting.",
                weight,
            )
    from tps_cofolding.training.bms_loss_mode import normalize_bms_loss_mode

    bms_loss_mode = normalize_bms_loss_mode(sde_cfg.get("bms_loss_mode"))
    if bms_loss_mode == "endpoint_impulse_option_b":
        logger.info(
            "BMS bms_loss_mode='endpoint_impulse_option_b': train via Option-B RAM "
            "head (X1* = X_t - kappa a1, recentred y_t); rollout head=%r",
            karras_head,
        )
        if str(sde_cfg.get("ram_loss_mode", "precond_head_fast")).lower() != "precond_head_fast":
            raise ValueError(
                "bms_loss_mode='endpoint_impulse_option_b' requires "
                "ram_loss_mode='precond_head_fast'",
            )
    if bool(sde_cfg.get("offpolicy_enabled", False)):
        lam = float(sde_cfg.get("offpolicy_lambda", 0.3))
        if not (0.0 <= lam <= 1.0):
            raise ValueError(f"offpolicy_lambda must be in [0, 1], got {lam}")
        lam_min = float(sde_cfg.get("offpolicy_lambda_min", 0.0))
        if not (0.0 <= lam_min <= 1.0):
            raise ValueError(f"offpolicy_lambda_min must be in [0, 1], got {lam_min}")
        schedule = str(sde_cfg.get("offpolicy_lambda_schedule", "constant")).lower()
        if schedule not in (
            "constant",
            "linear_decay",
            "cosine_decay",
            "plateau_decay_hold",
            "outer_round_ladder",
        ):
            raise ValueError(
                "offpolicy_lambda_schedule must be 'constant', 'linear_decay', "
                "'cosine_decay', 'plateau_decay_hold', or 'outer_round_ladder', got "
                f"{schedule!r}",
            )
        if schedule == "plateau_decay_hold":
            decay_steps = int(sde_cfg.get("offpolicy_lambda_decay_steps", 0))
            if decay_steps <= 0:
                raise ValueError(
                    "offpolicy_lambda_decay_steps must be positive when "
                    "offpolicy_lambda_schedule='plateau_decay_hold'",
                )
        if schedule == "outer_round_ladder":
            ladder = sde_cfg.get("offpolicy_lambda_ladder") or []
            if not ladder:
                raise ValueError(
                    "offpolicy_lambda_ladder must be non-empty when "
                    "offpolicy_lambda_schedule='outer_round_ladder'",
                )
            n_outer = int(sde_cfg.get("n_outer_rounds", 1))
            if len(ladder) != n_outer:
                raise ValueError(
                    "offpolicy_lambda_ladder length must equal n_outer_rounds "
                    f"({n_outer}), got {len(ladder)}",
                )
            for idx, lam_val in enumerate(ladder):
                lam_f = float(lam_val)
                if not (0.0 <= lam_f <= 1.0):
                    raise ValueError(
                        "offpolicy_lambda_ladder values must be in [0, 1], "
                        f"got {lam_f} at index {idx}",
                    )
        source_kind = str(sde_cfg.get("offpolicy_source", "native_cache")).lower()
        if source_kind not in ("native_cache", "gb99dms_md_trajectory"):
            raise ValueError(
                "offpolicy_source must be 'native_cache' or "
                f"'gb99dms_md_trajectory', got {source_kind!r}",
            )
        if source_kind == "gb99dms_md_trajectory":
            data_path = sde_cfg.get("offpolicy_data_path")
            if not data_path:
                raise ValueError(
                    "offpolicy_data_path is required when "
                    "offpolicy_source='gb99dms_md_trajectory'",
                )
        if lam > 0.8 and source_kind == "native_cache":
            logger.warning(
                "offpolicy_lambda=%.3g > 0.8: hybrid BMS is heavily data-anchored; "
                "consider annealing if native cache is a single conformer.",
                lam,
            )
        endpoint_tgt = str(sde_cfg.get("offpolicy_endpoint_target", "boltzmann")).lower()
        if endpoint_tgt not in ("boltzmann", "bms_adjoint"):
            raise ValueError(
                "offpolicy_endpoint_target must be 'boltzmann' or "
                f"'bms_adjoint', got {endpoint_tgt!r}",
            )
    _validate_bms_precond_config(sde_cfg)
    _validate_bms_control_precond_config(sde_cfg)


def _validate_bms_control_precond_config(sde_cfg: dict[str, Any]) -> None:
    """Validate optional ``bms_control_precond`` block for BMS adjoint training."""
    from tps_cofolding.training.bms_precond_stats import BmsControlPrecondConfig

    raw = sde_cfg.get("bms_control_precond")
    if not raw:
        return
    if str(sde_cfg.get("training_mode", "") or "").lower() != "bms":
        raise ValueError(
            "bms_control_precond is only supported when training_mode='bms'",
        )
    karras_head = str(sde_cfg.get("karras_head_mode", "boltz_y")).lower()
    if karras_head != "bms_control":
        raise ValueError(
            "bms_control_precond requires karras_head_mode='bms_control' "
            f"(got {karras_head!r})",
        )
    cfg = BmsControlPrecondConfig.resolve_for_head_mode(
        raw if isinstance(raw, dict) else {},
        karras_head_mode="bms_control",
    )
    logger.info(
        "BMS control preconditioning: stat_mode=%s ema_alpha=%s estimate_stats=%s "
        "cold_start_n_steps=%s training_coeff_source=%s use_analytical=%s precond_variant=%s",
        cfg.stat_mode,
        cfg.ema_alpha,
        cfg.estimate_stats,
        cfg.cold_start_n_steps,
        cfg.training_coeff_source,
        cfg.use_analytical_coeffs,
        cfg.precond_variant,
    )


def _validate_bms_precond_config(sde_cfg: dict[str, Any]) -> None:
    """Validate optional ``bms_precond`` covariance / empirical output block."""
    from tps_cofolding.training.bms_precond_stats import BmsPrecondConfig

    raw = sde_cfg.get("bms_precond")
    if not raw:
        return
    if str(sde_cfg.get("training_mode", "") or "").lower() != "bms":
        raise ValueError("bms_precond is only supported when training_mode='bms'")
    karras_head = str(sde_cfg.get("karras_head_mode", "boltz_y")).lower()
    if karras_head != "boltz_y_bms":
        raise ValueError(
            "bms_precond requires karras_head_mode='boltz_y_bms' "
            f"(got {karras_head!r})",
        )
    cfg = BmsPrecondConfig.from_mapping(raw if isinstance(raw, dict) else {})
    if cfg.uses_covariance() or cfg.uses_empirical_c_out():
        logger.info(
            "BMS covariance preconditioning: c_skip_mode=%s c_out_mode=%s "
            "estimate_stats=%s",
            cfg.c_skip_mode,
            cfg.c_out_mode,
            cfg.estimate_stats,
        )


def _validate_asbs_corrector_config(sde_cfg: dict[str, Any]) -> None:
    """Require supported corrector architecture when CM is enabled."""
    corrector_cfg = sde_cfg.get("corrector") or {}
    if not bool(corrector_cfg.get("enabled", False)):
        return
    from tps_cofolding.core.corrector_dispatch import normalize_corrector_architecture

    arch = str(corrector_cfg.get("architecture", "boltz_endpoint_shared")).lower()
    normalize_corrector_architecture(arch)


def _validate_edm_bare_asbs_config(sde_cfg: dict[str, Any]) -> None:
    """Validate edm_bare ASBS: denoiser control + Boltz-shared h_phi @ sigma_min."""
    if not _is_edm_bare_asbs_config(sde_cfg):
        return
    sde_cfg.setdefault("ram_loss_mode", "precond_head_fast")
    sde_cfg.setdefault("bridge_sigma_sampling", "edm_log_normal")
    sde_cfg.setdefault("preserve_uniform_t_objective", True)
    sde_cfg.setdefault("edm_P_mean", -1.2)
    sde_cfg.setdefault("edm_P_std", 1.2)
    sde_cfg.setdefault("train_control_adapter", False)
    sde_cfg.setdefault("train_boltz_corrector", True)
    ram_mode = str(sde_cfg.get("ram_loss_mode", "precond_head_fast")).lower()
    if ram_mode not in _VALID_RAM_LOSS_MODES:
        raise ValueError(
            f"Invalid ram_loss_mode={ram_mode!r}; "
            f"valid values: {sorted(_VALID_RAM_LOSS_MODES)}"
        )
    karras_head_mode = str(sde_cfg.get("karras_head_mode", "boltz_y")).lower()
    if karras_head_mode == "bm_control":
        raise ValueError(
            "karras_head_mode='bm_control' is BM-pretrain-only; "
            "not supported for ASBS adjoint training",
        )
    if karras_head_mode not in _VALID_KARRAS_HEAD_MODES:
        raise ValueError(
            f"Invalid karras_head_mode={karras_head_mode!r}; "
            f"valid values: {sorted(_VALID_KARRAS_HEAD_MODES)}"
        )
    if bool(sde_cfg.get("train_control_adapter", False)):
        raise ValueError(
            "edm_bare ASBS requires train_control_adapter=false "
            "(control field comes from the denoiser endpoint only)."
        )
    adapter_cfg = sde_cfg.get("control_adapter") or {}
    if bool(adapter_cfg.get("enabled", False)):
        raise ValueError(
            "edm_bare ASBS requires control_adapter.enabled=false "
            "(h_phi uses the Boltz-2 trunk via corrector.architecture=boltz_endpoint_shared)."
        )
    corrector_cfg = sde_cfg.get("corrector") or {}
    if bool(corrector_cfg.get("enabled", False)):
        arch = str(corrector_cfg.get("architecture", "")).lower()
        if arch != "boltz_endpoint_shared":
            raise ValueError(
                "edm_bare ASBS corrector.architecture must be 'boltz_endpoint_shared' "
                f"(mirrors endpoint denoiser head on Boltz-2 trunk), got {arch!r}."
            )
        sigma_cond = str(corrector_cfg.get("sigma_cond", "")).lower()
        if sigma_cond != "sigma_min":
            raise ValueError(
                "edm_bare ASBS corrector.sigma_cond must be 'sigma_min' "
                f"(fixed noise-level conditioning), got {sigma_cond!r}."
            )
        precond_scale = corrector_cfg.get("precond_target_scale")
        if precond_scale is not None and float(precond_scale) <= 0.0:
            raise ValueError(
                "corrector.precond_target_scale must be positive when set, "
                f"got {precond_scale!r}."
            )
    amber_block = sde_cfg.get("amber_adapter_net") or {}
    if bool(amber_block.get("enabled", False)):
        raise ValueError(
            "edm_bare ASBS is incompatible with amber_adapter_net.enabled=true"
        )
    pot_block = sde_cfg.get("potential_net") or {}
    if bool(pot_block.get("enabled", False)):
        raise ValueError(
            "edm_bare ASBS is incompatible with potential_net.enabled=true"
        )


def _validate_bm_training_config(bm_cfg: dict[str, Any] | None) -> None:
    if not bm_cfg:
        return
    _reject_legacy_bm_options(bm_cfg)

    arch = str(bm_cfg.get("architecture", "")).lower()
    if arch == "edm_bare":
        if bool(bm_cfg.get("train_control_adapter", False)):
            raise ValueError(
                "architecture='edm_bare' requires train_control_adapter=false"
            )
        adapter_cfg = bm_cfg.get("control_adapter") or {}
        if bool(adapter_cfg.get("enabled", False)):
            raise ValueError(
                "architecture='edm_bare' requires control_adapter.enabled=false "
                "during bridge matching (denoiser-only control)."
            )

    apply_bm_architecture_defaults(bm_cfg)

    if bool(bm_cfg.get("lora_boltz_denoiser", False)):
        train_adapter = bool(bm_cfg.get("train_control_adapter", False))
        if not train_adapter and not bool(bm_cfg.get("train_boltz_denoiser", True)):
            raise ValueError(
                "lora_boltz_denoiser=True requires train_boltz_denoiser or "
                "train_control_adapter (at least one trainable module)."
            )

    karras_head = str(bm_cfg.get("karras_head_mode", "boltz_y")).lower()
    if karras_head not in _VALID_BM_KARRAS_HEAD_MODES:
        raise ValueError(
            f"Invalid bridge_matching.karras_head_mode={karras_head!r}; "
            f"valid values: {sorted(_VALID_BM_KARRAS_HEAD_MODES)}",
        )
    if karras_head == "boltz_y_bms":
        logger.info(
            "BM karras_head_mode='boltz_y_bms': forward and precond_head_fast loss "
            "use BMS-optimal Karras coefficients (BM target X_1).",
        )
    elif karras_head in ("bms_control", "bm_control"):
        bm_loss = str(bm_cfg.get("bm_loss_mode", "endpoint")).lower()
        if bm_loss != "precond_head_fast":
            raise ValueError(
                f"bridge_matching.karras_head_mode={karras_head!r} requires "
                f"bm_loss_mode='precond_head_fast' (got {bm_loss!r})",
            )
        if karras_head == "bms_control":
            logger.info(
                "BM karras_head_mode='bms_control': bridge-native scaled-control "
                "regression with BMS control preconditioning (BM z-space target).",
            )
        else:
            logger.info(
                "BM karras_head_mode='bm_control': bridge-native scaled-control "
                "regression with batch-precond BM z-space target (EMA for rollout).",
            )
    _validate_bm_bms_precond_config(bm_cfg)
    _validate_bm_bms_control_precond_config(bm_cfg)
    _validate_bm_bm_control_precond_config(bm_cfg)


def _validate_bm_bms_precond_config(bm_cfg: dict[str, Any]) -> None:
    """Validate optional ``bms_precond`` block for BM + BMS-coeff pretraining."""
    from tps_cofolding.training.bms_precond_stats import BmsPrecondConfig

    raw = bm_cfg.get("bms_precond")
    if not raw:
        return
    karras_head = str(bm_cfg.get("karras_head_mode", "boltz_y")).lower()
    if karras_head != "boltz_y_bms":
        raise ValueError(
            "bridge_matching.bms_precond requires karras_head_mode='boltz_y_bms' "
            f"(got {karras_head!r})",
        )
    cfg = BmsPrecondConfig.from_mapping(raw if isinstance(raw, dict) else {})
    if cfg.uses_covariance() or cfg.uses_empirical_c_out():
        logger.info(
            "BM BMS preconditioning: c_skip_mode=%s c_out_mode=%s estimate_stats=%s",
            cfg.c_skip_mode,
            cfg.c_out_mode,
            cfg.estimate_stats,
        )


def _validate_bm_bms_control_precond_config(bm_cfg: dict[str, Any]) -> None:
    """Validate optional ``bms_control_precond`` block for BM + bms_control pretraining."""
    from tps_cofolding.training.bms_precond_stats import BmsControlPrecondConfig

    raw = bm_cfg.get("bms_control_precond")
    if not raw:
        return
    karras_head = str(bm_cfg.get("karras_head_mode", "boltz_y")).lower()
    if karras_head != "bms_control":
        raise ValueError(
            "bridge_matching.bms_control_precond requires karras_head_mode='bms_control' "
            f"(got {karras_head!r})",
        )
    cfg = BmsControlPrecondConfig.from_mapping(raw if isinstance(raw, dict) else {})
    logger.info(
        "BM BMS control preconditioning: stat_mode=%s ema_alpha=%s estimate_stats=%s "
        "cold_start_n_steps=%s training_coeff_source=%s use_analytical=%s precond_variant=%s",
        cfg.stat_mode,
        cfg.ema_alpha,
        cfg.estimate_stats,
        cfg.cold_start_n_steps,
        cfg.training_coeff_source,
        cfg.use_analytical_coeffs,
        cfg.precond_variant,
    )


def _validate_bm_bm_control_precond_config(bm_cfg: dict[str, Any]) -> None:
    """Validate optional ``bm_control_precond`` block for BM + bm_control pretraining."""
    from tps_cofolding.training.bms_precond_stats import BmsControlPrecondConfig

    raw = bm_cfg.get("bm_control_precond")
    if not raw:
        return
    karras_head = str(bm_cfg.get("karras_head_mode", "boltz_y")).lower()
    if karras_head != "bm_control":
        raise ValueError(
            "bridge_matching.bm_control_precond requires karras_head_mode='bm_control' "
            f"(got {karras_head!r})",
        )
    cfg = BmsControlPrecondConfig.resolve_for_head_mode(
        raw if isinstance(raw, dict) else {},
        karras_head_mode="bm_control",
    )
    logger.info(
        "BM control preconditioning: stat_mode=%s ema_alpha=%s estimate_stats=%s "
        "cold_start_n_steps=%s training_coeff_source=%s use_analytical=%s precond_variant=%s",
        cfg.stat_mode,
        cfg.ema_alpha,
        cfg.estimate_stats,
        cfg.cold_start_n_steps,
        cfg.training_coeff_source,
        cfg.use_analytical_coeffs,
        cfg.precond_variant,
    )


def _normalize_adapter_norm_type(norm_type: str) -> str:
    """Map YAML aliases to EquiformerV3 norm names."""
    nt = str(norm_type)
    if nt in ("separable_layer_norm", "sep_layer_norm"):
        return "sep_layer_norm"
    return nt


def build_adjoint_symmetry_config(cfg: dict[str, Any]) -> AdjointSymmetryConfig:
    """Build :class:`AdjointSymmetryConfig` from a YAML subsection."""
    sym = cfg.get("symmetry") or {}
    return AdjointSymmetryConfig(
        se3_augmentation=bool(sym.get("se3_augmentation", False)),
    )


def ram_endpoint_adapter_defaults(adapter_cfg: dict[str, Any]) -> dict[str, Any]:
    """Pin BM-style defaults for RAM endpoint-adjoint residual-head training."""
    result = dict(adapter_cfg)
    result.setdefault("enabled", True)
    result.setdefault("type", "base_trunk_dual")
    result["control_param"] = "endpoint"
    result.setdefault("readout_mode", "direct_field")
    result.setdefault("readout_init", "zero")
    result["use_blended_endpoint"] = False
    result.setdefault("inject_denoiser_features", True)
    result.setdefault("inject_state_vector", True)
    result.setdefault("endpoint_self_conditioning", True)
    result.setdefault("use_edm_preconditioning", True)
    result.setdefault("use_fourier_bridge_time", True)
    result.setdefault("head_per_layer_time_adaln", True)
    result.setdefault("use_boltz_pair_bias", True)
    result.setdefault("residual_init", "zero")
    result.setdefault("random_init_std", 0.02)
    result.setdefault("force_fp32", True)
    return result


def maybe_build_control_adapter(
    cfg: dict[str, Any],
    device: torch.device,
) -> nn.Module | None:
    """Construct a control adapter from YAML config, or None."""
    adapter_cfg = cfg.get("control_adapter")
    if adapter_cfg is None or not adapter_cfg.get("enabled", False):
        return None

    merged_adapter_cfg = dict(adapter_cfg)
    if str(merged_adapter_cfg.get("control_param", "")).lower() == "edm_bare":
        merged_adapter_cfg.setdefault("enabled", True)
    if str(cfg.get("ram_loss_mode", "")).lower() == "endpoint_adjoint":
        merged_adapter_cfg = ram_endpoint_adapter_defaults(merged_adapter_cfg)
    if "use_edm_preconditioning" not in merged_adapter_cfg:
        merged_adapter_cfg["use_edm_preconditioning"] = bool(
            cfg.get("use_edm_preconditioning", True),
        )
    if "edm_sigma_data" not in merged_adapter_cfg:
        merged_adapter_cfg["edm_sigma_data"] = float(cfg.get("sigma_data", 16.0))

    raw_type = str(merged_adapter_cfg.get("type", "base_trunk_dual"))
    adapter_type = normalize_control_adapter_type(raw_type)
    trunk_amber_mode = resolve_trunk_amber_mode(
        merged_adapter_cfg,
        raw_type=raw_type,
    )

    from tps_cofolding.core.amber_physics_graph import AMBER_TERM_ORDER
    from tps_cofolding.core.adapter import (
        DualHeadControlAdapter,
        DualHeadControlAdapterConfig,
    )

    skip_cfg = dict(merged_adapter_cfg.get("control_skip", {}) or {})
    arch = _adapter_arch_flags(merged_adapter_cfg)
    term_groups = list(
        merged_adapter_cfg.get(
            "term_groups",
            list(AMBER_TERM_ORDER)
            if trunk_amber_mode == "per_term"
            else ["bonded", "torsion", "nonbond", "pol", "gb"],
        ),
    )
    dual_cfg = DualHeadControlAdapterConfig(
        enabled=True,
        atom_dim=int(merged_adapter_cfg.get("atom_dim", 128)),
        hidden_dim=int(merged_adapter_cfg.get("hidden_dim", 64)),
        timestep_dim=int(merged_adapter_cfg.get("timestep_dim", 32)),
        term_groups=term_groups,
        pair_topk=int(merged_adapter_cfg.get("pair_topk", 64)),
        mp_layers=int(merged_adapter_cfg.get("mp_layers", 2)),
        equivariant_lmax=int(merged_adapter_cfg.get("equivariant_lmax", 2)),
        equivariant_mmax=(
            None
            if merged_adapter_cfg.get("equivariant_mmax") is None
            else int(merged_adapter_cfg.get("equivariant_mmax"))
        ),
        num_heads=int(merged_adapter_cfg.get("num_heads", 4)),
        attn_alpha_channels=int(merged_adapter_cfg.get("attn_alpha_channels", 32)),
        attn_value_channels=int(merged_adapter_cfg.get("attn_value_channels", 16)),
        ffn_hidden_channels=int(merged_adapter_cfg.get("ffn_hidden_channels", 64)),
        num_radial_basis=int(merged_adapter_cfg.get("num_radial_basis", 32)),
        max_radius=float(merged_adapter_cfg.get("max_radius", 6.0)),
        norm_type=_normalize_adapter_norm_type(
            str(merged_adapter_cfg.get("norm_type", "merge_layer_norm"))
        ),
        attn_activation=str(merged_adapter_cfg.get("attn_activation", "gate")),
        ffn_activation=str(merged_adapter_cfg.get("ffn_activation", "gate")),
        use_grid_mlp=bool(merged_adapter_cfg.get("use_grid_mlp", False)),
        drop_path_rate=float(merged_adapter_cfg.get("drop_path_rate", 0.0)),
        proj_drop=float(merged_adapter_cfg.get("proj_drop", 0.0)),
        time_conditioning=str(merged_adapter_cfg.get("time_conditioning", "adaln")),
        invariant_log1p=bool(merged_adapter_cfg.get("invariant_log1p", True)),
        invariant_encoder_dim=int(merged_adapter_cfg.get("invariant_encoder_dim", 32)),
        alpha_scalar_dim=int(merged_adapter_cfg.get("alpha_scalar_dim", 32)),
        pair_scalar_dim=int(merged_adapter_cfg.get("pair_scalar_dim", 8)),
        residual_init=str(merged_adapter_cfg.get("residual_init", "zero")),
        random_init_std=float(merged_adapter_cfg.get("random_init_std", 0.02)),
        use_tensor_features=bool(merged_adapter_cfg.get("use_tensor_features", True)),
        head_hidden_channels=(
            None
            if merged_adapter_cfg.get("head_hidden_channels") is None
            else int(merged_adapter_cfg.get("head_hidden_channels"))
        ),
        head_mp_layers=int(merged_adapter_cfg.get("head_mp_layers", 2)),
        head_norm_type=(
            None
            if merged_adapter_cfg.get("head_norm_type") is None
            else _normalize_adapter_norm_type(
                str(merged_adapter_cfg.get("head_norm_type"))
            )
        ),
        trunk_input_skip=bool(skip_cfg.get("trunk_input_skip", False)),
        head_embed_skip=bool(skip_cfg.get("head_embed_skip", False)),
        readout_init=(
            None
            if merged_adapter_cfg.get("readout_init") is None
            and skip_cfg.get("readout_init") is None
            else str(
                merged_adapter_cfg.get("readout_init")
                or skip_cfg.get("readout_init")
            )
        ),
        skip_init=(
            None
            if skip_cfg.get("skip_init") is None
            else str(skip_cfg.get("skip_init"))
        ),
        head_residual_scale=bool(merged_adapter_cfg.get("head_residual_scale", False)),
        head_residual_scale_init=float(
            merged_adapter_cfg.get("head_residual_scale_init", 0.1)
        ),
        head_pre_readout_norm=bool(
            merged_adapter_cfg.get("head_pre_readout_norm", False),
        ),
        force_fp32=bool(merged_adapter_cfg.get("force_fp32", False)),
        inject_state_vector=bool(merged_adapter_cfg.get("inject_state_vector", False)),
        control_param=str(merged_adapter_cfg.get("control_param", "endpoint")),
        energy_grad_coords=str(merged_adapter_cfg.get("energy_grad_coords", "x_hat")),
        trunk_amber_mode=trunk_amber_mode,
        vdw_envelope_fraction=float(
            merged_adapter_cfg.get("vdw_envelope_fraction", 0.4),
        ),
        trunk_use_amber=trunk_amber_mode != "none",
        **arch,
    )
    adapter = DualHeadControlAdapter.from_config(dual_cfg).to(device)
    n_params = _count_module_parameters(adapter)
    logger.info(
        "DualHeadControlAdapter: trunk_amber_mode=%s hidden=%d mp_layers=%d "
        "heads=%d pair_topk=%d residual_init=%s params=%d force_fp32=%s "
        "control_param=%s energy_grad_coords=%s",
        dual_cfg.trunk_amber_mode,
        dual_cfg.hidden_dim,
        dual_cfg.mp_layers,
        dual_cfg.num_heads,
        dual_cfg.pair_topk,
        dual_cfg.residual_init,
        n_params,
        dual_cfg.force_fp32,
        dual_cfg.control_param,
        dual_cfg.energy_grad_coords,
    )
    return adapter


def build_adjoint_controller_for_bm(
    bm_cfg: dict[str, Any],
    *,
    boltz_diffusion: nn.Module,
    schedule: AdjointNoiseSchedule,
    device: torch.device,
    energy_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    r_safe_ij: torch.Tensor | None = None,
    sys_cfg: dict[str, Any] | None = None,
) -> BoltzAdjointController:
    """Build :class:`BoltzAdjointController` for bridge-matching pretrain."""
    if not bm_cfg.get("_architecture_defaults_applied"):
        _validate_bm_training_config(bm_cfg)
    else:
        apply_bm_architecture_defaults(bm_cfg)
    control_adapter = maybe_build_control_adapter(bm_cfg, device)
    adapter_cfg = bm_cfg.get("control_adapter") or {}
    beta_phys = float(bm_cfg.get("beta_phys", 38.68))
    default_tau = 1.0 / beta_phys if beta_phys > 0 else 1.0
    # sigma_edm_max: cap on the EDM noise level passed to the frozen Boltz
    # denoiser. ``null`` / <=0 disables clamping, which is the EDM-correct choice
    # because c_in normalizes the (consistent) input to unit variance at any
    # sigma; clamping while leaving y_t=x_t/a_t intact breaks that consistency.
    _sigma_edm_max_raw = bm_cfg.get("sigma_edm_max", 160.0)
    sigma_edm_max = (
        None
        if _sigma_edm_max_raw is None or float(_sigma_edm_max_raw) <= 0.0
        else float(_sigma_edm_max_raw)
    )
    sys_cfg = sys_cfg or {}
    boltz_inference_dtype = getattr(
        torch,
        str(sys_cfg.get("boltz_inference_dtype", "float32")),
        None,
    )
    _train_amp_raw = bm_cfg.get("train_amp_dtype")
    train_amp_dtype = (
        getattr(torch, str(_train_amp_raw), None)
        if _train_amp_raw is not None
        else None
    )
    controller = BoltzAdjointController(
        boltz_diffusion=boltz_diffusion,
        schedule=schedule,
        a_min=float(bm_cfg.get("a_min", 1e-2)),
        a_max=float(bm_cfg.get("a_max", 1.0 - 1e-4)),
        symmetry_config=build_adjoint_symmetry_config(bm_cfg),
        control_adapter=control_adapter,
        tau=float(bm_cfg.get("tau", default_tau)),
        energy_fn=energy_fn,
        r_safe_ij=r_safe_ij,
        crash_guard_dist=float(adapter_cfg.get("crash_guard_dist", 0.01)),
        envelope_p=int(adapter_cfg.get("envelope_p", 2)),
        max_force_norm=float(bm_cfg.get("max_force_norm", 0.0)),
        sigma_edm_max=sigma_edm_max,
        physics_clean_cap=float(bm_cfg.get("physics_clean_cap", 1.0e3)),
        boltz_inference_dtype=boltz_inference_dtype,
        train_amp_dtype=train_amp_dtype,
        karras_head_mode=str(bm_cfg.get("karras_head_mode", "boltz_y")),
        sigma_data=float(bm_cfg.get("sigma_data", 16.0)),
    ).to(device)
    controller.control_probe_enabled = bool(bm_cfg.get("control_probe_enabled", False))
    controller._compile_bridge_math = bool(  # noqa: SLF001
        bm_cfg.get("compile_bridge_math", False)
    )
    return controller


__all__ = [
    "BM_ARCHITECTURES",
    "apply_bm_architecture_defaults",
    "apply_edm_bare_defaults",
    "build_adjoint_controller_for_bm",
    "build_adjoint_symmetry_config",
    "maybe_build_control_adapter",
    "ram_endpoint_adapter_defaults",
    "resolve_bm_architecture",
    "_validate_edm_bare_asbs_config",
]

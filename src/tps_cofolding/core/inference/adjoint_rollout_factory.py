"""Rejected training-rollout flags. Paper TPS–OPES is the OneOPES study loop."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

RolloutFn = Callable[[], tuple[Any, ...]]
SampleMode = Literal["tps_opes", "fkc_opes"]

_REMOVED_ROLLOUT_FLAGS = (
    "rollout.use_tps_opes, use_fkc_opes, and use_am_sde selected a deleted "
    "AM-SDE training rollout. Paper TPS–OPES is "
    "evaluation.tps.studies.oneopes with the EDM kernel; FKC remains a "
    "theory-DAG cousin, not a production sampler."
)


def _resolve_rollout_integrator_from_cfg(
    rollout_cfg: dict[str, Any],
    sde_cfg: dict[str, Any] | None = None,
) -> str:
    """Read and validate ``rollout.integrator`` (fallback ``sde_cfg`` / ``heun``)."""
    raw = rollout_cfg.get("integrator")
    if raw is None and sde_cfg is not None:
        raw = sde_cfg.get("integrator")
    name = str(raw or "heun").strip().lower()
    if name not in ("heun", "euler"):
        raise ValueError(f"Unknown integrator {raw!r}; use 'heun' or 'euler'")
    return name


def infer_default_sample_mode(cfg: dict[str, Any]) -> SampleMode:
    """Reject deleted AM-SDE / FKC / TPS-OPES training-rollout flags."""
    del cfg
    raise ValueError(_REMOVED_ROLLOUT_FLAGS)


def build_opes_rollout_fn_from_cfg(
    *,
    cfg: dict[str, Any],
    sde_cfg: dict[str, Any],
    sys_cfg: dict[str, Any],
    bundle: Any,
    adapter: Any,
    device: Any,
    z_np: Any,
    cache: Any,
    n_structures: int,
    sigma_max_ram: float,
    tau: float,
    offload_boltz: bool,
    mode: Literal["tps_opes", "fkc_opes"],
    controller: Any | None = None,
    schedule: Any | None = None,
    x_dirac: Any | None = None,
    atom_mask: Any | None = None,
    network_condition_kwargs: dict[str, Any] | None = None,
    opes_bias: Any | None = None,
    cv_fn: Any | None = None,
    collection_progress: dict[str, int] | None = None,
) -> RolloutFn:
    """Removed. Paper TPS–OPES is the evaluation study loop, not this factory."""
    del (
        cfg,
        sde_cfg,
        sys_cfg,
        bundle,
        adapter,
        device,
        z_np,
        cache,
        n_structures,
        sigma_max_ram,
        tau,
        offload_boltz,
        mode,
        controller,
        schedule,
        x_dirac,
        atom_mask,
        network_condition_kwargs,
        opes_bias,
        cv_fn,
        collection_progress,
    )
    raise RuntimeError(_REMOVED_ROLLOUT_FLAGS)


def _mlip_backend_name(cfg: dict[str, Any]) -> str:
    sys_cfg = cfg.get("system") or {}
    return str(sys_cfg.get("mlip_backend", "none"))

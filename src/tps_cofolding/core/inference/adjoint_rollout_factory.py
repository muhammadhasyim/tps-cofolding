"""Build TPS/FKC+OPES rollout callables (inference uses ``edm_sampler`` instead)."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, Literal

logger = logging.getLogger(__name__)

RolloutFn = Callable[[], tuple[Any, ...]]
SampleMode = Literal["am_sde", "tps_opes", "fkc_opes"]

_TRAINING_ROLLOUT_REMOVED = (
    "AM-SDE TPS/FKC+OPES training rollouts were removed from main. "
    "Use boltz_eval_session + edm_sampler for model FES sampling."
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
    """Infer sampling mode from campaign ``rollout:`` flags."""
    rollout_cfg = cfg.get("rollout") or {}
    if bool(rollout_cfg.get("use_fkc_opes", False)):
        return "fkc_opes"
    if bool(rollout_cfg.get("use_tps_opes", False)):
        return "tps_opes"
    return "am_sde"


def _require_am_sde_rollout(
    *,
    mode: str,
    use_am_sde: bool,
    controller: Any | None,
    schedule: Any | None,
    x_dirac: Any | None,
) -> None:
    if not use_am_sde:
        raise RuntimeError(
            f"{mode} requires rollout.use_am_sde: true. "
            "Boltz-2 EDM rollouts have been removed."
        )
    if controller is None or schedule is None or x_dirac is None:
        raise RuntimeError(
            f"{mode} requires controller, schedule, and x_dirac for AM-SDE rollouts."
        )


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
    """Return a rollout callable for TPS+OPES or FKC+OPES (mirrors adjoint SDE training)."""
    rollout_cfg = cfg.get("rollout") or {}
    use_am_sde = bool(rollout_cfg.get("use_am_sde", False))
    release = bool(rollout_cfg.get("release_teacher_cuda_after_rollout", False))
    n_sde_steps = int(rollout_cfg.get("n_sde_steps", sde_cfg.get("n_sde_steps", 500)))
    time_grid_scheme = str(
        rollout_cfg.get("time_grid_scheme", sde_cfg.get("time_grid_scheme", "uniform"))
    )
    integrator = _resolve_rollout_integrator_from_cfg(rollout_cfg, sde_cfg)

    if mode == "fkc_opes":
        _require_am_sde_rollout(
            mode="FKC+OPES",
            use_am_sde=use_am_sde,
            controller=controller,
            schedule=schedule,
            x_dirac=x_dirac,
        )
        raise RuntimeError(_TRAINING_ROLLOUT_REMOVED)

    _require_am_sde_rollout(
        mode="TPS+OPES",
        use_am_sde=use_am_sde,
        controller=controller,
        schedule=schedule,
        x_dirac=x_dirac,
    )
    raise RuntimeError(_TRAINING_ROLLOUT_REMOVED)


def _mlip_backend_name(cfg: dict[str, Any]) -> str:
    sys_cfg = cfg.get("system") or {}
    return str(sys_cfg.get("mlip_backend", "none"))

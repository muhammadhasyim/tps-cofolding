"""Build TPS/FKC+OPES rollout callables (shared by training and inference)."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, Literal

logger = logging.getLogger(__name__)

RolloutFn = Callable[[], tuple[Any, ...]]
SampleMode = Literal["am_sde", "tps_opes", "fkc_opes"]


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
        from tps_cofolding.training.rollout_opes import (
            build_am_sde_fkc_rollout_fn,
            build_opes_bias_and_cv_fn,
        )

        if opes_bias is None or cv_fn is None:
            opes_bias, cv_fn = build_opes_bias_and_cv_fn(
                opes_cfg=cfg.get("opes", {}),
                bundle=bundle,
                device=device,
                mlip_backend=_mlip_backend_name(cfg),
                amoeba_cfg=cfg.get("amoeba"),
                cache=cache,
                diffusion_steps=int(sys_cfg.get("diffusion_steps", 32)),
                require_differentiable_cv=True,
            )

        fkc_cfg = rollout_cfg.get("fkc") or {}
        logger.info(
            "Rollout: AM-SDE FKC+OPES (n_sde_steps=%d, scheme=%s).",
            n_sde_steps,
            time_grid_scheme,
        )
        return build_am_sde_fkc_rollout_fn(
            controller=controller,
            schedule=schedule,
            x_dirac=x_dirac,
            n_sde_steps=n_sde_steps,
            time_grid_scheme=time_grid_scheme,
            sigma_max_ram=float(sigma_max_ram),
            tau=tau,
            device=device,
            teacher_adapter=adapter,
            offload_boltz=offload_boltz,
            opes_bias=opes_bias,
            cv_fn=cv_fn,
            n_structures=n_structures,
            ess_threshold=float(fkc_cfg.get("ess_threshold", 0.5)),
            lambda_alpha=float(fkc_cfg.get("lambda_alpha", 1.0)),
            resample_every=int(fkc_cfg.get("resample_every", 0)),
            terminal_resample=bool(fkc_cfg.get("terminal_resample", False)),
            opes_base_height=float(fkc_cfg.get("opes_base_height", 1.0)),
            atom_mask=atom_mask,
            network_condition_kwargs=network_condition_kwargs,
            release_teacher_cuda_after_rollout=release,
            collection_progress=collection_progress,
            integrator=integrator,
        )

    tps_cfg = cfg.get("tps") or {}
    tps_proposal = str(tps_cfg.get("proposal", rollout_cfg.get("tps_proposal", "suffix")))
    use_tube = tps_proposal in ("tube", "tube_full", "tube_suffix")
    _require_am_sde_rollout(
        mode="TPS+OPES",
        use_am_sde=use_am_sde,
        controller=controller,
        schedule=schedule,
        x_dirac=x_dirac,
    )

    from tps_cofolding.training.rollout_opes import (
        build_am_sde_tps_rollout_fn,
        build_am_sde_tube_tps_rollout_fn,
        build_opes_bias_and_cv_fn,
    )

    if opes_bias is None or cv_fn is None:
        opes_bias, cv_fn = build_opes_bias_and_cv_fn(
            opes_cfg=cfg.get("opes", {}),
            bundle=bundle,
            device=device,
            mlip_backend=_mlip_backend_name(cfg),
            amoeba_cfg=cfg.get("amoeba"),
            cache=cache,
            diffusion_steps=int(sys_cfg.get("diffusion_steps", 32)),
            require_differentiable_cv=False,
        )

    if use_tube:
        tube_mode = tps_proposal if tps_proposal in ("tube_full", "tube_suffix") else "tube_full"
        logger.info(
            "Rollout: AM-SDE Tube TPS+OPES (n_sde_steps=%d, tube_mode=%s).",
            n_sde_steps,
            tube_mode,
        )
        return build_am_sde_tube_tps_rollout_fn(
            controller=controller,
            schedule=schedule,
            x_dirac=x_dirac,
            n_sde_steps=n_sde_steps,
            time_grid_scheme=time_grid_scheme,
            sigma_max_ram=float(sigma_max_ram),
            tau=tau,
            device=device,
            teacher_adapter=adapter,
            offload_boltz=offload_boltz,
            opes_bias=opes_bias,
            cv_fn=cv_fn,
            n_structures=n_structures,
            tube_mode=tube_mode,
            tube_alpha=float(tps_cfg.get("tube_alpha", 0.8)),
            tube_alpha_schedule=str(tps_cfg.get("tube_alpha_schedule", "constant")),
            tube_distance_K=float(tps_cfg.get("tube_distance_K", 0.1)),
            tube_target_acceptance=float(tps_cfg.get("tube_target_acceptance", 0.5)),
            reshuffle_prob=float(tps_cfg.get("reshuffle_prob", 0.0)),
            atom_mask=atom_mask,
            network_condition_kwargs=network_condition_kwargs,
            release_teacher_cuda_after_rollout=release,
            integrator=integrator,
        )

    logger.info(
        "Rollout: AM-SDE TPS+OPES (n_sde_steps=%d, scheme=%s).",
        n_sde_steps,
        time_grid_scheme,
    )
    return build_am_sde_tps_rollout_fn(
        controller=controller,
        schedule=schedule,
        x_dirac=x_dirac,
        n_sde_steps=n_sde_steps,
        time_grid_scheme=time_grid_scheme,
        sigma_max_ram=float(sigma_max_ram),
        tau=tau,
        device=device,
        teacher_adapter=adapter,
        offload_boltz=offload_boltz,
        opes_bias=opes_bias,
        cv_fn=cv_fn,
        n_structures=n_structures,
        atom_mask=atom_mask,
        network_condition_kwargs=network_condition_kwargs,
        release_teacher_cuda_after_rollout=release,
        collection_progress=collection_progress,
        opes_bias_during_shooting=bool(
            tps_cfg.get("opes_bias_during_shooting", False)
        ),
        girsanov_mode=str(tps_cfg.get("girsanov_mode", "reweight")),
        integrator=integrator,
    )


def _mlip_backend_name(cfg: dict[str, Any]) -> str:
    sys_cfg = cfg.get("system") or {}
    return str(sys_cfg.get("mlip_backend", "amber_gb_cuda"))

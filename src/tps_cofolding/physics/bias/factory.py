"""Config-driven ``EnhancedSamplingBias`` factory.

Turns a ``bias:`` YAML block into a bias object, so swapping OPES for
umbrella sampling, standard metadynamics, OPES-explore, etc. is a config
change rather than new code::

    bias:
      engine: plumed            # plumed | torch
      method: opes_metad        # opes_metad | opes_explore | opes_multithermal | metad | restraint | none
      kbt: 2.4943398
      pace: 1
      params: {barrier: 50.0, biasfactor: 10.0}   # or {at: 0.0, kappa: 500.0}
      cvs: [rg, rmsd]

``engine: torch`` uses :class:`~tps_cofolding.physics.bias.opes_gpu.TorchOPESBias`
(or :class:`~tps_cofolding.physics.bias.umbrella.HarmonicUmbrellaBias` for
``method: restraint``) -- the GPU-native, dependency-free fallback and
numerical-parity oracle. ``engine: plumed`` uses
:class:`~tps_cofolding.physics.bias.plumed_bias.PlumedBias`, delegating the
bias math to a live PLUMED kernel so any PLUMED sampling method is
available for free (only the input-line template needs updating, see
:func:`tps_cofolding.physics.bias.plumed_bias.build_plumed_input_line`).

``method: none`` builds no bias at all and :func:`build_bias` returns ``None``.
It is the unbiased reference arm of an ablation, and it is deliberately not a
zero-height OPES: a disabled bias object would still contribute its (zero, but
present) energy difference to the Metropolis acceptance and would still
accumulate a kernel bank, so the run would not be the unbiased path ensemble.
``cvs`` stay meaningful under ``none`` -- the arm still evaluates them for the
CV dumps and the free-energy estimate.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from tps_cofolding.physics.bias import EnhancedSamplingBias
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.bias.umbrella import HarmonicUmbrellaBias
from tps_cofolding.physics.bias.walls import (
    CompositeBias,
    WallSpec,
    build_wall_biases,
    wall_specs_from_dicts,
)

__all__ = [
    "NO_BIAS_METHOD",
    "BiasConfig",
    "WallSpec",
    "bias_config_from_campaign",
    "build_bias",
    "build_bias_from_config",
    "composite_cv_names_for_bias",
    "load_bias_from_campaign_yaml",
    "replica_configs_from_campaign",
    "resolve_bias_config_from_campaign",
]

_TORCH_OPES_METHODS = {"opes_metad", "opes_explore"}
COMPOSITE_BIAS_METHODS = frozenset({"opes_composite", "opes_composite_score_pt"})

#: ``method`` value that means "sample the unbiased path ensemble".
#:
#: Spelled as a method rather than an omitted ``bias:`` block because omitting
#: the block falls back to :class:`BiasConfig`'s ``opes_metad`` default. The
#: unbiased arm of an ablation has to be requested explicitly and has to be
#: visible in the campaign YAML next to the arms it is compared against.
NO_BIAS_METHOD = "none"


@dataclass(frozen=True)
class BiasConfig:
    """Parsed form of a ``bias:`` YAML block."""

    engine: str = "plumed"
    method: str = "opes_metad"
    cvs: tuple[str, ...] = ()
    kbt: float = 2.4943398
    pace: int = 1
    params: dict[str, Any] = field(default_factory=dict)
    walls: tuple[WallSpec, ...] = ()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BiasConfig":
        walls_raw = data.get("walls")
        walls: tuple[WallSpec, ...] = ()
        if walls_raw is not None:
            if not isinstance(walls_raw, list):
                raise ValueError("bias config 'walls' must be a list")
            walls = wall_specs_from_dicts(walls_raw)
        method = str(data.get("method", "opes_metad")).strip().lower()
        if method == "opes_composite_score_pt":
            method = "opes_composite"
        return cls(
            engine=str(data.get("engine", "plumed")).strip().lower(),
            method=method,
            cvs=tuple(str(c) for c in data.get("cvs", ())),
            kbt=float(data.get("kbt", 2.4943398)),
            pace=int(data.get("pace", 1)),
            params=dict(data.get("params") or {}),
            walls=walls,
        )


def _reject_walls_without_a_bias(wall_specs: Sequence[WallSpec]) -> None:
    """Raise: a wall under ``method=none`` would leave the ensemble biased.

    ``CompositeBias`` adds wall energies to the same total the Metropolis
    acceptance differences, so a wall is not a boundary condition here -- it is
    a bias term, and keeping one would make the "unbiased" arm a restrained
    ensemble whose samples need reweighting like any other.
    """
    named = ", ".join(sorted({str(spec.cv) for spec in wall_specs}))
    raise ValueError(
        f"bias method=none cannot carry walls (on {named}): a wall enters the "
        "Metropolis acceptance like any other bias, so the arm would not "
        "sample the unbiased ensemble. Drop bias.walls, or use a biased "
        "method and reweight.",
    )


def build_bias(
    cvs: Sequence[str],
    *,
    engine: str = "plumed",
    method: str = "opes_metad",
    kbt: float,
    pace: int = 1,
    params: dict[str, Any] | None = None,
    walls: Sequence[WallSpec] | None = None,
    device: str = "cpu",
    **engine_kwargs: Any,
) -> EnhancedSamplingBias | None:
    """Build an :class:`EnhancedSamplingBias` for ``method`` on ``cvs``.

    Parameters
    ----------
    cvs
        Names of the collective variables the bias acts on (order matters:
        it is the ``ARG=`` order for ``engine=plumed``, and fixes ``ndim``
        for ``engine=torch``).
    engine
        ``"torch"`` (GPU-native :class:`TorchOPESBias` / :class:`HarmonicUmbrellaBias`,
        the default/fallback) or ``"plumed"`` (delegate to a live PLUMED kernel).
    method
        ``"opes_metad"``, ``"opes_explore"``, ``"opes_multithermal"``,
        ``"opes_expanded_score_pt"``, ``"metad"``, ``"restraint"``, or
        ``"none"`` for the unbiased ensemble.
        ``engine=torch`` only implements
        ``opes_metad``/``opes_explore``/``opes_multithermal``/``opes_expanded_score_pt``/``restraint``
        (no torch-native standard metadynamics; use ``engine=plumed``).
    params
        Method-specific keyword parameters, e.g. ``{"barrier": 50.0, "biasfactor": 10.0}``
        for OPES/metadynamics, or ``{"at": 0.0, "kappa": 500.0}`` for restraint.
    walls
        Optional one-sided walls ``[{cv, at, kappa, kind: upper|lower}, ...]``.
    device
        Torch device for ``engine=torch``; ignored for ``engine=plumed`` (CPU-only kernel).
    **engine_kwargs
        Passed through to the underlying engine constructor (e.g.
        ``opes_module_path=...`` / ``log_file=...`` for ``engine=plumed``).

    Returns
    -------
    EnhancedSamplingBias or None
        ``None`` for ``method="none"``; callers must handle the unbiased case.
    """
    engine = engine.strip().lower()
    method = method.strip().lower()
    if method == "opes_composite_score_pt":
        method = "opes_composite"
    params = dict(params or {})
    wall_specs = tuple(walls or ())
    cv_names = tuple(cvs)
    ndim = len(cv_names)
    if method == NO_BIAS_METHOD:
        # Before the engine dispatch, so `engine: plumed` does not drag in a
        # PLUMED kernel for a run that has no bias to evaluate.
        if wall_specs:
            return _reject_walls_without_a_bias(wall_specs)
        return None
    if ndim == 0 and method not in {
        "opes_multithermal",
        "opes_expanded_score_pt",
        *COMPOSITE_BIAS_METHODS,
        "opes_composite",
    }:
        raise ValueError("build_bias requires at least one CV name")
    composite_cv_names = tuple(
        dict.fromkeys([*cv_names, *(spec.cv for spec in wall_specs)]),
    )

    if engine == "torch":
        if method == "restraint":
            if ndim != 1:
                raise ValueError(
                    f"engine=torch method=restraint supports a single scalar CV, got {list(cvs)!r}",
                )
            main: EnhancedSamplingBias = HarmonicUmbrellaBias(
                center=float(params.get("at", params.get("center", 0.0))),
                kappa=float(params.get("kappa", 1.0)),
                kbt=float(kbt),
            )
        elif method == "opes_multithermal":
            from tps_cofolding.physics.bias.opes_expanded_gpu import TorchOPESExpanded

            temp_set_all = params.get("temp_set_all", params.get("TEMP_SET_ALL"))
            if temp_set_all is not None:
                temp_set_all = [float(t) for t in temp_set_all]
            temp_min_raw = params.get("temp_min", params.get("TEMP_MIN"))
            temp_min = float(temp_min_raw) if temp_min_raw is not None else None
            temp_max = float(params.get("temp_max", params.get("TEMP_MAX", 1000.0)))
            temp_steps = int(params.get("temp_steps", params.get("TEMP_STEPS", 0)))
            observation_steps = int(
                params.get("observation_steps", params.get("OBSERVATION_STEPS", 100)),
            )
            no_geom = bool(params.get("no_geom_spacing", params.get("NO_GEOM_SPACING", False)))
            main = TorchOPESExpanded(
                kbt=float(kbt),
                temp_max=temp_max,
                temp_min=temp_min,
                temp_set_all=temp_set_all,
                pace=int(pace),
                temp_steps=temp_steps,
                geom_spacing=not no_geom,
                observation_steps=observation_steps,
                device=device,
                mpi_comm=engine_kwargs.get("mpi_comm"),
            )
        elif method == "opes_expanded_score_pt":
            from tps_cofolding.physics.bias.opes_expanded_score_pt import (
                TorchOPESExpandedScorePT,
            )

            score_scales = params.get("score_scales")
            noise_scales = params.get("noise_scales")
            if score_scales is None or noise_scales is None:
                raise ValueError(
                    "method=opes_expanded_score_pt requires params['score_scales'] and "
                    "params['noise_scales'] (the replica ladder's (gamma_r, c_r) values, "
                    "rung 0 = reference); build via the OneOPES study, which fills these "
                    "in from replicas.configs",
                )
            observation_steps = int(
                params.get("observation_steps", params.get("OBSERVATION_STEPS", 100)),
            )
            main = TorchOPESExpandedScorePT(
                kbt=float(kbt),
                score_scales=[float(g) for g in score_scales],
                noise_scales=[float(c) for c in noise_scales],
                pace=int(pace),
                observation_steps=observation_steps,
                device=device,
            )
        elif method == "opes_composite":
            from tps_cofolding.physics.bias.composite_kernel_expanded import (
                CompositeOpesBias,
            )
            from tps_cofolding.physics.bias.opes_expanded_gpu import TorchOPESExpanded

            kernel_method = str(params.get("kernel_method", "opes_explore")).strip().lower()
            if kernel_method not in _TORCH_OPES_METHODS:
                raise ValueError(
                    f"method=opes_composite params.kernel_method must be one of "
                    f"{sorted(_TORCH_OPES_METHODS)!r}; got {kernel_method!r}",
                )
            kernel_params = dict(params)
            for key in (
                "kernel_method",
                "multithermal_temp_max",
                "multithermal_pace",
                "observation_steps",
                "OBSERVATION_STEPS",
                "score_scale",
                "noise_scale",
                "score_scales",
                "noise_scales",
                "TEMP_MAX",
                "temp_max",
                "multithermal_start_replica",
            ):
                kernel_params.pop(key, None)
            kernel = build_bias(
                cv_names,
                engine="torch",
                method=kernel_method,
                kbt=float(kbt),
                pace=int(pace),
                params=kernel_params,
                device=device,
                **engine_kwargs,
            )
            from tps_cofolding.physics.bias.walls import CompositeBias as WallCompositeBias

            if isinstance(kernel, WallCompositeBias):
                raise ValueError(
                    "method=opes_composite does not support bias walls in v1",
                )
            if not isinstance(kernel, TorchOPESBias):
                raise TypeError(
                    f"expected TorchOPESBias kernel half, got {type(kernel)!r}",
                )
            temp_max_raw = params.get(
                "multithermal_temp_max",
                params.get("TEMP_MAX", params.get("temp_max")),
            )
            multithermal = None
            if temp_max_raw is not None:
                observation_steps = int(
                    params.get("observation_steps", params.get("OBSERVATION_STEPS", 100)),
                )
                mt_pace = int(params.get("multithermal_pace", max(1, int(pace) // 100 or 1)))
                if int(pace) == 1:
                    mt_pace = 1
                multithermal = TorchOPESExpanded(
                    kbt=float(kbt),
                    temp_max=float(temp_max_raw),
                    pace=mt_pace,
                    observation_steps=observation_steps,
                    device=device,
                    mpi_comm=engine_kwargs.get("mpi_comm"),
                )
            main = CompositeOpesBias(
                kernel=kernel,
                multithermal=multithermal,
                cv_names=cv_names,
                score_scale=float(params.get("score_scale", 1.0)),
                noise_scale=float(params.get("noise_scale", 1.0)),
            )
        elif method not in _TORCH_OPES_METHODS:
            raise ValueError(
                f"engine=torch supports methods {sorted({*_TORCH_OPES_METHODS, 'restraint', 'opes_multithermal', 'opes_expanded_score_pt', 'opes_composite'})}, got {method!r} "
                "(use engine=plumed for metad or other PLUMED-only methods)",
            )
        else:
            opes_kwargs: dict[str, Any] = dict(engine_kwargs)
            opes_kwargs.pop("work_dir", None)
            opes_kwargs.pop("mpi_comm", None)
            if "epsilon" in params:
                opes_kwargs["epsilon"] = float(params["epsilon"])
            if "compression_threshold" in params:
                opes_kwargs["compression_threshold"] = float(params["compression_threshold"])
            if params.get("recursive_merge_off"):
                opes_kwargs["recursive_merge"] = False
            sigma_raw = params.get("sigma")
            if sigma_raw == "ADAPTIVE" or params.get("adaptive_sigma"):
                opes_kwargs["adaptive_sigma"] = True
            elif "sigma" in params:
                opes_kwargs["fixed_sigma"] = params["sigma"]
            elif "fixed_sigma" in params:
                opes_kwargs["fixed_sigma"] = params["fixed_sigma"]
            else:
                raise ValueError(
                    "engine=torch OPES requires params['sigma'] (numeric) or 'ADAPTIVE'",
                )
            if "fixed_sigma_no_shrink" in params:
                opes_kwargs["fixed_sigma_no_shrink"] = bool(params["fixed_sigma_no_shrink"])
            if "sigma_min" in params:
                opes_kwargs["sigma_min"] = params["sigma_min"]
            if "sigma_max" in params:
                opes_kwargs["sigma_max"] = params["sigma_max"]
            stride_raw = params.get("adaptive_sigma_stride", params.get("ADAPTIVE_SIGMA_STRIDE"))
            if stride_raw is not None:
                is_adaptive = (
                    sigma_raw == "ADAPTIVE"
                    or params.get("adaptive_sigma")
                )
                if not is_adaptive:
                    raise ValueError(
                        "ADAPTIVE_SIGMA_STRIDE cannot be set when sigma is not ADAPTIVE",
                    )
                opes_kwargs["adaptive_sigma_stride"] = int(stride_raw)
            if "no_zed" in params:
                opes_kwargs["no_zed"] = bool(params["no_zed"])
            if "update_until" in params and params["update_until"] is not None:
                opes_kwargs["update_until"] = int(params["update_until"])
            if "deposition_mode" in params:
                opes_kwargs["deposition_mode"] = str(params["deposition_mode"])
            if "max_bias_height_kbt" in params:
                opes_kwargs["max_bias_height_kbt"] = float(params["max_bias_height_kbt"])
            if "cv_period" in params:
                opes_kwargs["cv_period"] = params["cv_period"]
            if "kernel_cutoff" in params:
                opes_kwargs["kernel_cutoff"] = float(params["kernel_cutoff"])
            if params.get("nlist") or params.get("NLIST"):
                opes_kwargs["nlist"] = True
            nlist_params = params.get("nlist_parameters", params.get("NLIST_PARAMETERS"))
            if nlist_params is not None:
                opes_kwargs["nlist"] = True
                opes_kwargs["nlist_param"] = tuple(float(x) for x in nlist_params)
            if params.get("nlist_pace_reset") or params.get("NLIST_PACE_RESET"):
                opes_kwargs["nlist_pace_reset"] = True
            if "nlist_distance" in params:
                opes_kwargs["nlist_distance"] = float(params["nlist_distance"])
            if params.get("calc_work"):
                opes_kwargs["calc_work"] = True
            if "num_walkers" in params:
                opes_kwargs["num_walkers"] = int(params["num_walkers"])
            if "deposit_weight_mode" in params:
                from tps_cofolding.physics.bias.opes_gpu import normalize_deposit_weight_mode

                opes_kwargs["deposit_weight_mode"] = normalize_deposit_weight_mode(
                    params["deposit_weight_mode"],
                )
            if "extra_bias_fn" in params:
                opes_kwargs["extra_bias_fn"] = params["extra_bias_fn"]
            if "excluded_region_fn" in params:
                opes_kwargs["excluded_region_fn"] = params["excluded_region_fn"]
            barrier = float(params.get("barrier", 5.0))
            biasfactor_raw = params.get("biasfactor")
            biasfactor = (
                float(biasfactor_raw)
                if biasfactor_raw is not None
                else barrier / float(kbt)
            )
            main = TorchOPESBias(
                ndim=ndim,
                kbt=float(kbt),
                barrier=barrier,
                biasfactor=biasfactor,
                pace=int(pace),
                explore=(method == "opes_explore"),
                device=device,
                **opes_kwargs,
            )
        if not wall_specs:
            return main
        return CompositeBias(
            main,
            build_wall_biases(wall_specs, composite_cv_names, kbt=float(kbt)),
            cv_names=composite_cv_names,
            main_ndim=ndim,
        )

    if engine == "plumed":
        from tps_cofolding.physics.bias.plumed_bias import PlumedBias

        plumed_cvs = composite_cv_names if wall_specs else cv_names
        if method == "oneopes_composite":
            from tps_cofolding.physics.bias.plumed_composite import build_oneopes_plumed_bias

            rep_idx = int(params.get("replica_index", 0))
            return build_oneopes_plumed_bias(
                rep_idx,
                explore_cvs=plumed_cvs,
                explore_params={k: v for k, v in params.items() if k not in {
                    "replica_index", "multithermal_temp_max", "walkers_mpi", "oneopes_mode",
                }},
                explore_pace=int(pace),
                walls=wall_specs,
                multithermal_temp_max=params.get("multithermal_temp_max"),
                multithermal_pace=params.get("multithermal_pace"),
                aux_cvs=params.get("aux_cvs"),
                aux_params=params.get("aux_params"),
                mode=str(
                    params.get("aux_cvs") and "oneopes_multicv" or "oneopes"
                ),
                walkers_mpi=bool(params.get("walkers_mpi", False)),
                kbt=float(kbt),
                work_dir=engine_kwargs.get("work_dir"),
                opes_module_path=engine_kwargs.get("opes_module_path"),
                kernel=engine_kwargs.get("kernel"),
                log_file=engine_kwargs.get("log_file"),
                mpi_comm=engine_kwargs.get("mpi_comm"),
                mpi_multisim_comm=engine_kwargs.get("mpi_multisim_comm"),
                restart=bool(engine_kwargs.get("restart", False)),
                restart_state_files=engine_kwargs.get("restart_state_files"),
            )
        if method == "opes_multithermal" and len(plumed_cvs) == 0:
            plumed_cvs = (str(params.get("energy_cv", "ene")),)
        return PlumedBias(
            plumed_cvs,
            kbt=float(kbt),
            method=method,
            params=params,
            pace=int(pace),
            walls=wall_specs,
            **engine_kwargs,
        )

    raise ValueError(f"Unknown bias engine {engine!r}; choose 'torch' or 'plumed'")


def composite_cv_names_for_bias(bias_cfg: BiasConfig) -> tuple[str, ...]:
    """CV evaluation order: OPES bias CVs plus any wall-only derived CVs."""
    names = list(bias_cfg.cvs)
    for wall in bias_cfg.walls:
        if wall.cv not in names:
            names.append(wall.cv)
    return tuple(names)


def build_bias_from_config(
    config: dict[str, Any] | BiasConfig,
    *,
    device: str = "cpu",
    **engine_kwargs: Any,
) -> EnhancedSamplingBias | None:
    """Build a bias from a parsed ``bias:`` YAML block (dict or :class:`BiasConfig`).

    ``None`` when the block asks for ``method: none``.
    """
    cfg = config if isinstance(config, BiasConfig) else BiasConfig.from_dict(config)
    return build_bias(
        cfg.cvs,
        engine=cfg.engine,
        method=cfg.method,
        kbt=cfg.kbt,
        pace=cfg.pace,
        params=cfg.params,
        walls=cfg.walls,
        device=device,
        **engine_kwargs,
    )


def bias_config_from_campaign(cfg: dict[str, Any]) -> BiasConfig:
    """Parse ``bias:`` from a campaign config, falling back to legacy ``opes:``."""
    bias = cfg.get("bias")
    if bias is not None:
        if not isinstance(bias, dict):
            raise ValueError("campaign config 'bias' must be a mapping")
        return BiasConfig.from_dict(bias)

    opes = cfg.get("opes") or {}
    if not opes:
        return BiasConfig()

    params: dict[str, Any] = {}
    if "barrier" in opes:
        params["barrier"] = opes["barrier"]
    if "biasfactor" in opes:
        params["biasfactor"] = opes["biasfactor"]
    cvs = opes.get("bias_cv") or opes.get("cvs") or ()
    return BiasConfig(
        kbt=float(opes.get("kbt", 2.4943398)),
        pace=int(opes.get("pace", 1)),
        cvs=tuple(str(c) for c in cvs),
        params=params,
    )


def _merge_bias_cli_overrides(
    base: BiasConfig,
    cli_overrides: dict[str, Any],
) -> BiasConfig:
    if not cli_overrides:
        return base
    data: dict[str, Any] = {
        "engine": base.engine,
        "method": base.method,
        "cvs": list(base.cvs),
        "kbt": base.kbt,
        "pace": base.pace,
        "params": dict(base.params),
        "walls": [
            {"cv": w.cv, "at": w.at, "kappa": w.kappa, "kind": w.kind}
            for w in base.walls
        ],
    }
    for key in ("engine", "method", "kbt", "pace"):
        if key in cli_overrides and cli_overrides[key] is not None:
            data[key] = cli_overrides[key]
    if "cvs" in cli_overrides and cli_overrides["cvs"] is not None:
        data["cvs"] = list(cli_overrides["cvs"])
    if "walls" in cli_overrides and cli_overrides["walls"] is not None:
        data["walls"] = list(cli_overrides["walls"])
    extra_params = cli_overrides.get("params")
    if extra_params:
        data["params"] = {**data["params"], **extra_params}
    return BiasConfig.from_dict(data)


def resolve_bias_config_from_campaign(
    cfg: dict[str, Any],
    cli_overrides: dict[str, Any] | None = None,
) -> BiasConfig:
    """Resolve a :class:`BiasConfig` from campaign YAML with optional CLI overrides."""
    return _merge_bias_cli_overrides(bias_config_from_campaign(cfg), cli_overrides or {})


def load_bias_from_campaign_yaml(
    cfg: dict[str, Any],
    *,
    device: str = "cpu",
    cli_overrides: dict[str, Any] | None = None,
    **engine_kwargs: Any,
) -> EnhancedSamplingBias | None:
    """Build a bias from campaign YAML (``bias:`` or legacy ``opes:``) plus CLI overrides.

    ``None`` when the resolved config asks for ``method: none``.
    """
    resolved = resolve_bias_config_from_campaign(cfg, cli_overrides)
    return build_bias_from_config(resolved, device=device, **engine_kwargs)


def replica_configs_from_campaign(cfg: dict[str, Any]):
    """Parse ``replicas:`` from a campaign YAML (delegates to replica_config)."""
    from tps_cofolding.evaluation.tps.replica_config import (
        replica_configs_from_campaign as _parse,
    )

    return _parse(cfg)

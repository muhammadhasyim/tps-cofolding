"""Campaign ``bias:`` schema and factory builders for enhanced-sampling biases.

Paper: Eqs. (10)-(13) [eq:main-opes-target .. eq:main-opes], Eq. (19) [eq:main-bias-total];
SI Alg. S3 [alg:opes-deposit].

Turns a declarative ``bias:`` YAML block into a PyTorch bias instance::

    bias:
      engine: torch
      method: opes_metad        # opes_metad | opes_explore | opes_composite | restraint | none
      kbt: 2.4943398
      pace: 1
      params: {barrier: 50.0, biasfactor: 10.0, sigma: ADAPTIVE}
      cvs: [rg, rmsd]
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from tps_cofolding.enhanced.base import EnhancedSamplingBias
from tps_cofolding.enhanced.opes.bias import TorchOPESBias, normalize_deposit_weight_mode
from tps_cofolding.enhanced.restraints import (
    CompositeBias,
    HarmonicUmbrellaBias,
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
    "resolve_bias_config_from_campaign",
]

_TORCH_OPES_METHODS = {"opes_metad", "opes_explore"}
COMPOSITE_BIAS_METHODS = frozenset({"opes_composite", "opes_composite_score_pt"})
TORCH_ENGINE = "torch"
_PLUMED_ONLY_METHODS = frozenset({"metad", "oneopes_composite"})
NO_BIAS_METHOD = "none"

_COMPOSITE_NON_KERNEL_PARAM_KEYS: tuple[str, ...] = (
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
)


def _torch_only_error(engine: str) -> ValueError:
    return ValueError(
        f"bias engine {engine!r} is not available: this release supports the "
        "torch engine only (set bias.engine: torch)",
    )


def _require_torch_engine(engine: str) -> None:
    if str(engine).strip().lower() != TORCH_ENGINE:
        raise _torch_only_error(engine)


def _reject_plumed_only_method(method: str) -> None:
    if str(method).strip().lower() in _PLUMED_ONLY_METHODS:
        raise ValueError(
            f"bias method {method!r} ran on the PLUMED engine: this release supports "
            "the torch engine only",
        )


@dataclass(frozen=True)
class BiasConfig:
    """Parsed declarative form of a campaign ``bias:`` YAML block."""

    engine: str = TORCH_ENGINE
    method: str = "opes_metad"
    cvs: tuple[str, ...] = ()
    kbt: float = 2.4943398
    pace: int = 1
    params: dict[str, Any] = field(default_factory=dict)
    walls: tuple[WallSpec, ...] = ()

    def __post_init__(self) -> None:
        _require_torch_engine(self.engine)
        _reject_plumed_only_method(self.method)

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
            engine=str(data.get("engine", TORCH_ENGINE)).strip().lower(),
            method=method,
            cvs=tuple(str(c) for c in data.get("cvs", ())),
            kbt=float(data.get("kbt", 2.4943398)),
            pace=int(data.get("pace", 1)),
            params=dict(data.get("params") or {}),
            walls=walls,
        )


def _reject_walls_without_a_bias(wall_specs: Sequence[WallSpec]) -> None:
    named = ", ".join(sorted({str(spec.cv) for spec in wall_specs}))
    raise ValueError(
        f"bias method=none cannot carry walls (on {named}): a wall enters the "
        "Metropolis acceptance like any other bias, so the arm would not "
        "sample the unbiased ensemble. Drop bias.walls, or use a biased "
        "method and reweight.",
    )


def _build_restraint_bias(
    cv_names: tuple[str, ...],
    *,
    kbt: float,
    params: dict[str, Any],
) -> HarmonicUmbrellaBias:
    if len(cv_names) != 1:
        raise ValueError(
            f"engine=torch method=restraint supports a single scalar CV, got {list(cv_names)!r}",
        )
    return HarmonicUmbrellaBias(
        center=float(params.get("at", params.get("center", 0.0))),
        kappa=float(params.get("kappa", 1.0)),
        kbt=float(kbt),
    )


def _build_multithermal_bias(
    *,
    kbt: float,
    pace: int,
    params: dict[str, Any],
    device: str,
    engine_kwargs: dict[str, Any],
) -> EnhancedSamplingBias:
    from tps_cofolding.enhanced.composite.multithermal import TorchOPESExpanded

    temp_set_all = params.get("temp_set_all", params.get("TEMP_SET_ALL"))
    if temp_set_all is not None:
        temp_set_all = [float(t) for t in temp_set_all]
    temp_min_raw = params.get("temp_min", params.get("TEMP_MIN"))
    temp_min = float(temp_min_raw) if temp_min_raw is not None else None
    temp_max = float(params.get("temp_max", params.get("TEMP_MAX", 1000.0)))
    temp_steps = int(params.get("temp_steps", params.get("TEMP_STEPS", 0)))
    observation_steps = int(
        params.get("observation_steps", params.get("OBSERVATION_STEPS", 100))
    )
    no_geom = bool(params.get("no_geom_spacing", params.get("NO_GEOM_SPACING", False)))
    return TorchOPESExpanded(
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


def _build_expanded_score_pt_bias(
    *,
    kbt: float,
    pace: int,
    params: dict[str, Any],
    device: str,
) -> EnhancedSamplingBias:
    from tps_cofolding.enhanced.composite.expanded_ladder import TorchOPESExpandedScorePT

    score_scales = params.get("score_scales")
    noise_scales = params.get("noise_scales")
    if score_scales is None or noise_scales is None:
        raise ValueError(
            "method=opes_expanded_score_pt requires params['score_scales'] and "
            "params['noise_scales'] (the replica ladder's (gamma_r, c_r) values, "
            "replica 0 = reference); build via the run driver, which fills these "
            "in from replicas.configs",
        )
    observation_steps = int(
        params.get("observation_steps", params.get("OBSERVATION_STEPS", 100))
    )
    return TorchOPESExpandedScorePT(
        kbt=float(kbt),
        score_scales=[float(g) for g in score_scales],
        noise_scales=[float(c) for c in noise_scales],
        pace=int(pace),
        observation_steps=observation_steps,
        device=device,
    )


def _build_composite_opes_bias(
    cv_names: tuple[str, ...],
    *,
    kbt: float,
    pace: int,
    params: dict[str, Any],
    wall_specs: tuple[WallSpec, ...],
    device: str,
    engine_kwargs: dict[str, Any],
) -> EnhancedSamplingBias:
    """Build Composite OPES Explore/MetaD + multithermal expanded bias (Paper Eq. 19)."""
    from tps_cofolding.enhanced.composite.bias import CompositeOpesBias
    from tps_cofolding.enhanced.composite.multithermal import TorchOPESExpanded

    kernel_method = str(params.get("kernel_method", "opes_explore")).strip().lower()
    if kernel_method not in _TORCH_OPES_METHODS:
        raise ValueError(
            f"method=opes_composite params.kernel_method must be one of "
            f"{sorted(_TORCH_OPES_METHODS)!r}; got {kernel_method!r}",
        )
    kernel_params = dict(params)
    for key in _COMPOSITE_NON_KERNEL_PARAM_KEYS:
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
    if wall_specs or isinstance(kernel, CompositeBias):
        raise ValueError("method=opes_composite does not support bias walls in v1")
    if not isinstance(kernel, TorchOPESBias):
        raise TypeError(f"expected TorchOPESBias kernel half, got {type(kernel)!r}")

    temp_max_raw = params.get(
        "multithermal_temp_max",
        params.get("TEMP_MAX", params.get("temp_max")),
    )
    multithermal = None
    if temp_max_raw is not None:
        observation_steps = int(
            params.get("observation_steps", params.get("OBSERVATION_STEPS", 100))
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
    return CompositeOpesBias(
        kernel=kernel,
        multithermal=multithermal,
        cv_names=cv_names,
        score_scale=float(params.get("score_scale", 1.0)),
        noise_scale=float(params.get("noise_scale", 1.0)),
    )


def _build_torch_opes_kernel_bias(
    ndim: int,
    *,
    method: str,
    kbt: float,
    pace: int,
    params: dict[str, Any],
    device: str,
    engine_kwargs: dict[str, Any],
) -> TorchOPESBias:
    """Build GPU-native :class:`TorchOPESBias` for ``opes_metad`` or ``opes_explore`` (Paper Eqs. 12-13)."""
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
    is_adaptive = sigma_raw == "ADAPTIVE" or bool(params.get("adaptive_sigma"))
    if is_adaptive:
        opes_kwargs["adaptive_sigma"] = True
    elif "sigma" in params:
        opes_kwargs["fixed_sigma"] = params["sigma"]
    elif "fixed_sigma" in params:
        opes_kwargs["fixed_sigma"] = params["fixed_sigma"]
    else:
        raise ValueError(
            "engine=torch OPES requires params['sigma'] (numeric) or 'ADAPTIVE'"
        )

    if "fixed_sigma_no_shrink" in params:
        opes_kwargs["fixed_sigma_no_shrink"] = bool(params["fixed_sigma_no_shrink"])
    if "sigma_min" in params:
        opes_kwargs["sigma_min"] = params["sigma_min"]
    if "sigma_max" in params:
        opes_kwargs["sigma_max"] = params["sigma_max"]

    stride_raw = params.get(
        "adaptive_sigma_stride", params.get("ADAPTIVE_SIGMA_STRIDE")
    )
    if stride_raw is not None:
        if not is_adaptive:
            raise ValueError(
                "ADAPTIVE_SIGMA_STRIDE cannot be set when sigma is not ADAPTIVE"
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
        opes_kwargs["deposit_weight_mode"] = normalize_deposit_weight_mode(
            params["deposit_weight_mode"]
        )
    if "extra_bias_fn" in params:
        opes_kwargs["extra_bias_fn"] = params["extra_bias_fn"]
    if "excluded_region_fn" in params:
        opes_kwargs["excluded_region_fn"] = params["excluded_region_fn"]

    barrier = float(params.get("barrier", 5.0))
    biasfactor_raw = params.get("biasfactor")
    biasfactor = (
        float(biasfactor_raw) if biasfactor_raw is not None else barrier / float(kbt)
    )
    return TorchOPESBias(
        ndim=ndim,
        kbt=float(kbt),
        barrier=barrier,
        biasfactor=biasfactor,
        pace=int(pace),
        explore=(method == "opes_explore"),
        device=device,
        **opes_kwargs,
    )


def build_bias(
    cvs: Sequence[str],
    *,
    engine: str = TORCH_ENGINE,
    method: str = "opes_metad",
    kbt: float,
    pace: int = 1,
    params: dict[str, Any] | None = None,
    walls: Sequence[WallSpec] | None = None,
    device: str = "cpu",
    **engine_kwargs: Any,
) -> EnhancedSamplingBias | None:
    """Build an :class:`EnhancedSamplingBias` for ``method`` on ``cvs`` (or ``None`` for ``none``)."""
    engine_norm = engine.strip().lower()
    _require_torch_engine(engine_norm)
    method_norm = method.strip().lower()
    _reject_plumed_only_method(method_norm)
    if method_norm == "opes_composite_score_pt":
        method_norm = "opes_composite"

    params_dict = dict(params or {})
    wall_specs = tuple(walls or ())
    cv_names = tuple(cvs)
    ndim = len(cv_names)

    if method_norm == NO_BIAS_METHOD:
        if wall_specs:
            _reject_walls_without_a_bias(wall_specs)
        return None
    if ndim == 0 and method_norm not in {
        "opes_multithermal",
        "opes_expanded_score_pt",
        *COMPOSITE_BIAS_METHODS,
        "opes_composite",
    }:
        raise ValueError("build_bias requires at least one CV name")

    if method_norm == "restraint":
        main: EnhancedSamplingBias = _build_restraint_bias(
            cv_names, kbt=kbt, params=params_dict
        )
    elif method_norm == "opes_multithermal":
        main = _build_multithermal_bias(
            kbt=kbt,
            pace=pace,
            params=params_dict,
            device=device,
            engine_kwargs=engine_kwargs,
        )
    elif method_norm == "opes_expanded_score_pt":
        main = _build_expanded_score_pt_bias(
            kbt=kbt, pace=pace, params=params_dict, device=device
        )
    elif method_norm == "opes_composite":
        main = _build_composite_opes_bias(
            cv_names,
            kbt=kbt,
            pace=pace,
            params=params_dict,
            wall_specs=wall_specs,
            device=device,
            engine_kwargs=engine_kwargs,
        )
    elif method_norm in _TORCH_OPES_METHODS:
        main = _build_torch_opes_kernel_bias(
            ndim,
            method=method_norm,
            kbt=kbt,
            pace=pace,
            params=params_dict,
            device=device,
            engine_kwargs=engine_kwargs,
        )
    else:
        supported = sorted(
            {
                *_TORCH_OPES_METHODS,
                "restraint",
                "opes_multithermal",
                "opes_expanded_score_pt",
                "opes_composite",
            }
        )
        raise ValueError(
            f"engine=torch supports methods {supported}, got {method_norm!r}"
        )

    if not wall_specs:
        return main
    composite_cv_names = tuple(
        dict.fromkeys([*cv_names, *(spec.cv for spec in wall_specs)])
    )
    return CompositeBias(
        main,
        build_wall_biases(wall_specs, composite_cv_names, kbt=float(kbt)),
        cv_names=composite_cv_names,
        main_ndim=ndim,
    )


def composite_cv_names_for_bias(bias_cfg: BiasConfig) -> tuple[str, ...]:
    """CV evaluation order: OPES bias CVs followed by any wall-only derived CVs."""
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
    """Build a bias from a parsed ``bias:`` YAML block (dict or :class:`BiasConfig`)."""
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

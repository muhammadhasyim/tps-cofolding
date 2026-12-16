"""Typed boundary configuration schema for campaign YAML files.

Parses and validates the six top-level campaign blocks (``system``, ``rollout``,
``adjoint_sde``, ``study``, ``bias``, and ``replicas``) into frozen stdlib
dataclasses once at the YAML boundary, keeping all 80 shipped campaign YAML
files unchanged while eliminating scattered ``dict.get(...)`` plumbing across
the runner, dumper, hooks, and CLI.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from tps_cofolding.campaign.integrators import DEFAULT_INTEGRATOR
from tps_cofolding.campaign.replicas import (
    ReplicaConfig,
    ReplicaExchangeConfig,
    replica_configs_from_campaign,
    resolved_replica_ladder,
    validate_joint_tempering_config,
    validate_mw_config,
    validate_noise_tempering_config,
    validate_score_tempering_config,
)
from tps_cofolding.campaign.schema import (
    _CheckpointSettings,
    _fes_sigma_fallback,
    _is_cv_tempering_mode,
    _is_joint_tempering_mode,
    _is_mw_mode,
    _is_noise_tempering_mode,
    _is_score_tempering_mode,
    _ladder_is_path_tempered,
    _needs_mean_shift_kernel,
    _parse_checkpoint_settings,
    _parse_structure_dump_settings,
    load_campaign_yaml,
    mw_layout_summary,
    resolve_integrator,
    resolve_unbiased_round_moves,
)
from tps_cofolding.campaign.validation import (
    reject_removed_feature_keys,
    reject_removed_steer_study_keys,
    validate_composite_multicv_groups,
    validate_composite_score_pt_campaign,
    validate_expanded_score_pt_campaign,
    validate_no_bias_campaign,
)
from tps_cofolding.enhanced.from_campaign import BiasConfig, resolve_bias_config_from_campaign
from tps_cofolding.io.cv_dump import parse_dump_cvs
from tps_cofolding.io.structures import StructureDumpSettings
from tps_cofolding.tps.layout import expand_mw_slots, mw_group_sizes, mw_slot_group_indices
from tps_cofolding.tps.shoot_index import ShootIndexConfig, parse_shoot_index_config

__all__ = [
    "AdjointSDEConfig",
    "CLIStudyOverrides",
    "CampaignConfig",
    "CheckpointConfig",
    "FESConfig",
    "ResolvedMethodConfig",
    "RolloutConfig",
    "StudyConfig",
    "SystemConfig",
    "ToySystemConfig",
]

CheckpointConfig = _CheckpointSettings


def _as_float_pair(value: Any, *, default: tuple[float, float]) -> tuple[float, float]:
    if value is None:
        return default
    if isinstance(value, (list, tuple)):
        return tuple(float(x) for x in value)  # type: ignore[return-value]
    scalar = float(value)
    return (scalar, scalar)


def _as_int_pair(value: Any, *, default: tuple[int, int]) -> tuple[int, int]:
    if value is None:
        return default
    if isinstance(value, (list, tuple)):
        return tuple(int(x) for x in value)  # type: ignore[return-value]
    scalar = int(value)
    return (scalar, scalar)


@dataclass(frozen=True)
class CLIStudyOverrides:
    """Command-line and Python API overrides applied once during config parsing."""

    model_id: str | None = None
    reshuffle_prob: float | None = None
    integrator: str = DEFAULT_INTEGRATOR
    n_walkers: int = 1
    seed: int | None = None
    checkpoint_interval: int | None = None
    checkpoint_keep_last: int | None = None
    structure_dump_interval: int | None = None
    resume: str | None = None
    collect_replica0_interval: int | None = None


@dataclass(frozen=True)
class ToySystemConfig:
    """Analytic double-well model parameters under ``system.toy``."""

    a: float = 2.0
    variance: float = 0.5
    spectator_variance: float = 0.5
    n_atoms: int = 2
    sampler: str | Mapping[str, Any] = "paper"

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "ToySystemConfig":
        raw = dict(data or {})
        sampler_raw = raw.get("sampler", "paper")
        sampler: str | Mapping[str, Any]
        if isinstance(sampler_raw, Mapping):
            sampler = dict(sampler_raw)
        else:
            sampler = str(sampler_raw)
        return cls(
            a=float(raw.get("a", 2.0)),
            variance=float(raw.get("variance", 0.5)),
            spectator_variance=float(raw.get("spectator_variance", 0.5)),
            n_atoms=int(raw.get("n_atoms", 2)),
            sampler=sampler,
        )


@dataclass(frozen=True)
class SystemConfig:
    """Model, input, and numerical precision settings under ``system:``."""

    benchmark: str = "mdd"
    boltz_yaml: Path | None = None
    boltz_prep_dir: Path | None = None
    diffusion_steps: int = 32
    boltz_compile: bool = False
    boltz_compile_mode: str = "reduce-overhead"
    boltz_inference_dtype: str = "float32"
    boltz_method: str | None = None
    boltz_use_potentials: bool = False
    use_msa_server: bool = False
    recycling_steps: int = 1
    toy: ToySystemConfig = field(default_factory=ToySystemConfig)

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any] | None,
        *,
        default_diffusion_steps: int = 32,
    ) -> "SystemConfig":
        from tps_cofolding.backends.boltz2.properties import normalize_boltz_method

        raw = dict(data or {})
        boltz_yaml = raw.get("boltz_yaml")
        boltz_prep_dir = raw.get("boltz_prep_dir")
        boltz_method = normalize_boltz_method(raw.get("boltz_method"))
        return cls(
            benchmark=str(raw.get("benchmark", "mdd")),
            boltz_yaml=Path(str(boltz_yaml)) if boltz_yaml is not None else None,
            boltz_prep_dir=Path(str(boltz_prep_dir)) if boltz_prep_dir is not None else None,
            diffusion_steps=int(raw.get("diffusion_steps", default_diffusion_steps)),
            boltz_compile=bool(raw.get("boltz_compile", False)),
            boltz_compile_mode=str(raw.get("boltz_compile_mode", "reduce-overhead")),
            boltz_inference_dtype=str(raw.get("boltz_inference_dtype", "float32")),
            boltz_method=boltz_method,
            boltz_use_potentials=bool(raw.get("boltz_use_potentials", False)),
            use_msa_server=bool(raw.get("use_msa_server", False)),
            recycling_steps=int(raw.get("recycling_steps", 1)),
            toy=ToySystemConfig.from_dict(
                raw.get("toy") if isinstance(raw.get("toy"), Mapping) else None,
            ),
        )


@dataclass(frozen=True)
class RolloutConfig:
    """Path-integrator settings under ``rollout:``."""

    integrator: str = DEFAULT_INTEGRATOR
    raw_integrator: str | None = None
    n_sde_steps: int | None = None
    recycling_steps: int = 1

    @classmethod
    def from_blocks(
        cls,
        rollout_data: Mapping[str, Any] | None,
        *,
        system: SystemConfig,
        adjoint_data: Mapping[str, Any] | None,
        resolved_integrator: str,
    ) -> "RolloutConfig":
        raw = dict(rollout_data or {})
        adj = dict(adjoint_data or {})
        raw_integrator = raw.get("integrator")
        steps_raw = raw.get("n_sde_steps", adj.get("n_sde_steps"))
        recycling_raw = raw.get("recycling_steps")
        return cls(
            integrator=resolved_integrator,
            raw_integrator=str(raw_integrator) if raw_integrator is not None else None,
            n_sde_steps=int(steps_raw) if steps_raw is not None else None,
            recycling_steps=(
                int(recycling_raw) if recycling_raw is not None else system.recycling_steps
            ),
        )


@dataclass(frozen=True)
class AdjointSDEConfig:
    """Noise-schedule ramp and tempering-direction settings under ``adjoint_sde:``."""

    schedule_power: float = 0.0
    tempering_direction: str | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "AdjointSDEConfig":
        raw = dict(data or {})
        direction = raw.get("tempering_direction")
        return cls(
            schedule_power=float(raw.get("schedule_power", 0.0)),
            tempering_direction=str(direction) if direction is not None else None,
        )


@dataclass(frozen=True)
class FESConfig:
    """Landscape and CV-dump settings under ``study.fes:``."""

    reweight_cv: str = "phi"
    cv_names: tuple[str, ...] = ()
    dump_cvs: tuple[str, ...] = ()
    grid_min: float = -3.14
    grid_max: float = 3.14
    n_bins: int = 100
    burnin_fraction: float = 0.1
    estimators: tuple[str, ...] = ("per_replica",)
    dump_grid_min: tuple[float, ...] = (-3.14, -3.14)
    dump_grid_max: tuple[float, ...] = (3.14, 3.14)
    dump_n_bins: tuple[int, ...] = (72, 72)
    dump_sigma: tuple[float, ...] | float | None = None
    bias_epoch_stride: int = 0
    mbar_live_refresh_interval: int | None = None
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)

    def sigma_fallback(self, default: float = 0.2) -> float:
        """Fallback KDE bandwidth when ``bias.params.sigma`` is ``ADAPTIVE``."""
        return _fes_sigma_fallback(dict(self.raw), default=default)

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any] | None,
        *,
        validate_dump: bool = True,
    ) -> "FESConfig":
        raw = dict(data or {}) if isinstance(data, Mapping) else {}
        dump_cvs = (
            parse_dump_cvs(raw)
            if validate_dump
            else tuple(str(c) for c in (raw.get("dump_cvs") or ()))
        )
        cv_names_raw = raw.get("cv_names")
        cv_names = (
            tuple(str(c) for c in cv_names_raw)
            if cv_names_raw is not None
            else dump_cvs
        )
        estimators_raw = raw.get("estimators")
        estimators = (
            tuple(str(e) for e in estimators_raw)
            if estimators_raw is not None
            else ("per_replica",)
        )
        dump_sigma_raw = raw.get("dump_sigma")
        dump_sigma: tuple[float, ...] | float | None
        if isinstance(dump_sigma_raw, (list, tuple)):
            dump_sigma = tuple(float(x) for x in dump_sigma_raw)
        elif dump_sigma_raw is not None:
            dump_sigma = float(dump_sigma_raw)
        else:
            dump_sigma = None
        refresh_raw = raw.get("mbar_live_refresh_interval")
        return cls(
            reweight_cv=str(raw.get("reweight_cv", "phi")),
            cv_names=cv_names,
            dump_cvs=dump_cvs,
            grid_min=float(raw.get("grid_min", -3.14)),
            grid_max=float(raw.get("grid_max", 3.14)),
            n_bins=int(raw.get("n_bins", 100)),
            burnin_fraction=float(raw.get("burnin_fraction", 0.1)),
            estimators=estimators,
            dump_grid_min=_as_float_pair(raw.get("dump_grid_min"), default=(-3.14, -3.14)),
            dump_grid_max=_as_float_pair(raw.get("dump_grid_max"), default=(3.14, 3.14)),
            dump_n_bins=_as_int_pair(raw.get("dump_n_bins"), default=(72, 72)),
            dump_sigma=dump_sigma,
            bias_epoch_stride=int(raw.get("bias_epoch_stride", 0) or 0),
            mbar_live_refresh_interval=int(refresh_raw) if refresh_raw is not None else None,
            raw=raw,
        )


@dataclass(frozen=True)
class StudyConfig:
    """Moves, checkpoints, structure dumps, and landscape settings under ``study:``."""

    seed: int | None = None
    model_id: str = "boltz2"
    reshuffle_prob: float = 0.0
    pcn_prob: float = 0.0
    pcn_config: Any | None = None
    shoot_min_frac: float = 0.0
    shoot_index_config: ShootIndexConfig = field(
        default_factory=lambda: parse_shoot_index_config({}),
    )
    move_schedule: str = "composed"
    exchange_prob: float = 0.5
    deposit_timing: str = "inline"
    allow_biased_terminal_reshoot: bool = False
    terminal_reshoot_dgamma: float | None = None
    collect_replica0_interval: int | None = None
    sparse_confidence_interval: int = 0
    topo_npz: Path | None = None
    native_cache_dir: Path | None = None
    checkpoint: CheckpointConfig = field(default_factory=_CheckpointSettings)
    structure_dump: StructureDumpSettings = field(
        default_factory=lambda: _parse_structure_dump_settings({}),
    )
    fes: FESConfig = field(default_factory=FESConfig)
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)


@dataclass(frozen=True)
class ResolvedMethodConfig:
    """Derived replica-layout, tempering, and bias-stack dispatch flags."""

    mw_mode: bool
    slot_configs: tuple[ReplicaConfig, ...]
    slot_groups: tuple[int, ...] | None
    explore_params: dict[str, Any]
    explore_cfg: dict[str, Any]
    explore_mode: str
    local_explore: bool
    deposit_weight_mode: str
    aux_cvs: tuple[str, ...]
    cv_tempering: bool
    noise_tempering: bool
    score_tempering: bool
    joint_tempering: bool
    path_tempering: bool
    needs_mean_shift_kernel: bool
    expanded_score_pt: bool
    composite_score_pt: bool
    integrator: str
    tempering_mode: str | None
    replica_ladder: list[dict[str, float | int | None]]


def _reject_retired_study_keys(study: Mapping[str, Any]) -> None:
    """Refuse retired Particle Gibbs and sparse confidence rescoring keys."""
    shoot_mode = study.get("shoot_mode")
    if shoot_mode is not None and str(shoot_mode).strip().lower() not in ("", "single"):
        raise ValueError(
            "Particle Gibbs shooting has been removed; "
            f"got study.shoot_mode={shoot_mode!r}",
        )
    retired_pg = ("n_particles", "pg_ess_threshold", "pg_ancestor_sampling")
    present = [key for key in retired_pg if study.get(key) is not None]
    if present:
        raise ValueError(
            "Particle Gibbs shooting has been removed; drop "
            + ", ".join(f"study.{k}" for k in present),
        )
    if int(study.get("sparse_confidence_interval", 0) or 0) < 0:
        raise ValueError(
            f"study.sparse_confidence_interval must be >= 0; got {study.get('sparse_confidence_interval')!r}",
        )


def _parse_study_config(
    campaign: dict[str, Any],
    *,
    bias_cfg: BiasConfig,
    overrides: CLIStudyOverrides,
    validate_runtime: bool,
) -> StudyConfig:
    study = dict(campaign.get("study") or {})
    model_id = str(overrides.model_id or study.get("model_id") or "boltz2")
    seed_raw = overrides.seed if overrides.seed is not None else study.get("seed")
    seed = int(seed_raw) if seed_raw is not None else None

    if overrides.reshuffle_prob is not None:
        requested_reshuffle: float | None = float(overrides.reshuffle_prob)
    elif "reshuffle_prob" in study:
        requested_reshuffle = float(study["reshuffle_prob"])
    else:
        requested_reshuffle = None

    shoot_min_frac = float(study.get("shoot_min_frac", 0.0))
    pcn_prob = float(study.get("pcn_prob", 0.0))
    move_schedule = str(study.get("move_schedule", "composed"))
    exchange_prob = float(study.get("exchange_prob", 0.5))
    deposit_timing = str(study.get("deposit_timing", "inline"))
    allow_reshoot = bool(study.get("allow_biased_terminal_reshoot", False))
    raw_reshoot = study.get("terminal_reshoot_dgamma")
    reshoot_dgamma = (
        float(raw_reshoot)
        if raw_reshoot is not None and str(raw_reshoot).strip() != ""
        else None
    )

    if validate_runtime:
        from tps_cofolding.tps.shooting import pcn_config_from_dict, reject_legacy_tube_keys

        shoot_index_config = parse_shoot_index_config(study)
        reshuffle_prob = resolve_unbiased_round_moves(
            bias_method=str(bias_cfg.method),
            requested_reshuffle_prob=requested_reshuffle,
            pcn_prob=pcn_prob,
            move_schedule=move_schedule,
        )
        reject_legacy_tube_keys(study)
        pcn_config = pcn_config_from_dict(study.get("pcn"))
        if pcn_prob > 0.0 and pcn_config is None:
            pcn_config = pcn_config_from_dict({"rho": 0.8})
        if float(reshuffle_prob) + pcn_prob > 1.0 + 1e-12:
            raise ValueError(
                "study.reshuffle_prob + study.pcn_prob must be <= 1; "
                f"got {reshuffle_prob} + {pcn_prob}",
            )
        _reject_retired_study_keys(study)
    else:
        shoot_index_config = parse_shoot_index_config({})
        reshuffle_prob = 0.0 if requested_reshuffle is None else float(requested_reshuffle)
        pcn_config = None

    ckpt = _parse_checkpoint_settings(campaign)
    if overrides.resume is not None:
        ckpt = replace(ckpt, resume=str(overrides.resume).lower())
    if overrides.checkpoint_interval is not None:
        ckpt = replace(ckpt, interval_rounds=int(overrides.checkpoint_interval))
    if overrides.checkpoint_keep_last is not None:
        ckpt = replace(ckpt, keep_last=int(overrides.checkpoint_keep_last))

    if validate_runtime:
        dump_settings = _parse_structure_dump_settings(
            campaign,
            interval_override=overrides.structure_dump_interval,
        )
    else:
        dump_settings = _parse_structure_dump_settings({})

    fes = FESConfig.from_dict(
        study.get("fes") if isinstance(study.get("fes"), Mapping) else None,
        validate_dump=validate_runtime,
    )

    collect_raw = (
        overrides.collect_replica0_interval
        if overrides.collect_replica0_interval is not None
        else study.get("collect_replica0_interval")
    )
    collect_interval = max(1, int(collect_raw)) if collect_raw is not None else None
    sparse_conf_interval = max(0, int(study.get("sparse_confidence_interval", 0) or 0))
    topo_npz = study.get("topo_npz")
    native_cache_dir = study.get("native_cache_dir")

    return StudyConfig(
        seed=seed,
        model_id=model_id,
        reshuffle_prob=reshuffle_prob,
        pcn_prob=pcn_prob,
        pcn_config=pcn_config,
        shoot_min_frac=shoot_min_frac,
        shoot_index_config=shoot_index_config,
        move_schedule=move_schedule,
        exchange_prob=exchange_prob,
        deposit_timing=deposit_timing,
        allow_biased_terminal_reshoot=allow_reshoot,
        terminal_reshoot_dgamma=reshoot_dgamma,
        collect_replica0_interval=collect_interval,
        sparse_confidence_interval=sparse_conf_interval,
        topo_npz=Path(str(topo_npz)) if topo_npz is not None else None,
        native_cache_dir=Path(str(native_cache_dir)) if native_cache_dir is not None else None,
        checkpoint=ckpt,
        structure_dump=dump_settings,
        fes=fes,
        raw=study,
    )


def _resolve_method_config(
    campaign: dict[str, Any],
    *,
    replica_cfg: ReplicaExchangeConfig,
    bias_cfg: BiasConfig,
    cli_integrator: str,
    n_walkers: int,
    validate_runtime: bool,
) -> ResolvedMethodConfig:
    mw_mode = _is_mw_mode(replica_cfg)
    if mw_mode:
        if validate_runtime:
            validate_mw_config(replica_cfg)
        slot_configs = expand_mw_slots(replica_cfg.replicas)
        slot_groups: tuple[int, ...] | None = mw_slot_group_indices(replica_cfg.replicas)
    else:
        slot_configs = tuple(replica_cfg.replicas)
        slot_groups = None

    explore_params = dict(bias_cfg.params)
    legacy_mode = explore_params.pop("oneopes_mode", None)
    if (
        validate_runtime
        and legacy_mode is not None
        and str(legacy_mode).strip().lower() == "multiple_walkers"
    ):
        raise ValueError(
            "bias.params.oneopes_mode is removed (including multiple_walkers); "
            "walker sharing is replicas.n_walkers + replicas.bias_sharing.",
        )
    local_explore = bool(explore_params.pop("local_explore", False))
    deposit_weight_mode = str(explore_params.get("deposit_weight_mode", "vanilla"))
    aux_cvs_raw = explore_params.pop("aux_cvs", None)
    aux_cvs = tuple(str(c) for c in (aux_cvs_raw or ()))
    explore_mode = "oneopes_multicv" if aux_cvs else "oneopes"

    cv_tempering = _is_cv_tempering_mode(replica_cfg)
    noise_tempering = _is_noise_tempering_mode(replica_cfg)
    score_tempering = _is_score_tempering_mode(replica_cfg)
    joint_tempering = _is_joint_tempering_mode(replica_cfg)
    path_tempering = _ladder_is_path_tempered(replica_cfg) or mw_mode
    needs_mean_shift = _needs_mean_shift_kernel(replica_cfg)

    rollout_block = campaign.get("rollout") or {}
    if validate_runtime:
        integrator = resolve_integrator(
            cli_integrator=cli_integrator,
            rollout_integrator=rollout_block.get("integrator"),
            score_tempering=needs_mean_shift,
        )
    else:
        raw_int = rollout_block.get("integrator")
        integrator = str(raw_int).strip().lower() if raw_int is not None else cli_integrator

    from tps_cofolding.enhanced.tempering.options import campaign_has_tempered_replicas

    if campaign_has_tempered_replicas(campaign):
        needs_mean_shift = True

    tempering_mode = replica_cfg.preset or replica_cfg.mode if path_tempering else None
    replica_ladder = resolved_replica_ladder(
        replica_cfg.replicas,
        mode=replica_cfg.preset or replica_cfg.mode,
    )
    expanded_score_pt = bias_cfg.method == "opes_expanded_score_pt"
    composite_score_pt = bias_cfg.method in {"opes_composite", "opes_composite_score_pt"}

    if validate_runtime:
        if noise_tempering:
            validate_noise_tempering_config(replica_cfg)
        if score_tempering and not mw_mode:
            validate_score_tempering_config(replica_cfg, n_walkers_per_replica=int(n_walkers))
            if int(n_walkers) > 1:
                raise ValueError("score preset requires n_walkers=1 (use replicas[].n_walkers)")
        if joint_tempering:
            validate_joint_tempering_config(replica_cfg)
        if mw_mode:
            if int(n_walkers) > 1:
                raise ValueError(
                    "walker multiplicity is replicas[].n_walkers, not --n-walkers; "
                    f"pass n_walkers=1 (got {n_walkers})",
                )
            if aux_cvs and not composite_score_pt:
                raise ValueError(
                    "multi-walker replicas do not support auxiliary MultiCV replicas yet",
                )
            if local_explore:
                raise ValueError(
                    "multi-walker replicas own bias sharing through replicas.bias_sharing; "
                    "drop bias.params.local_explore",
                )
        if cv_tempering and aux_cvs:
            raise ValueError(
                "bias_scale ladders do not support auxiliary MultiCV replicas yet",
            )
        if path_tempering and aux_cvs and not score_tempering:
            raise ValueError(
                "this (gamma, c) ladder does not support auxiliary MultiCV replicas yet",
            )
        if expanded_score_pt:
            validate_expanded_score_pt_campaign(
                replica_cfg,
                mw_mode=mw_mode,
                deposit_weight_mode=deposit_weight_mode,
            )
        if composite_score_pt:
            validate_composite_score_pt_campaign(
                replica_cfg,
                mw_mode=mw_mode,
                bias_cvs=bias_cfg.cvs,
                multithermal_start_replica=int(
                    explore_params.get("multithermal_start_replica", 4),
                ),
            )
            if aux_cvs:
                validate_composite_multicv_groups(replica_cfg, aux_cvs=aux_cvs)
        validate_no_bias_campaign(
            replica_cfg,
            bias_method=str(bias_cfg.method),
            bias_params=explore_params,
        )

    if composite_score_pt:
        explore_method = "opes_composite"
    elif expanded_score_pt:
        explore_method = "opes_expanded_score_pt"
    else:
        explore_method = bias_cfg.method

    explore_cfg = {
        "engine": bias_cfg.engine,
        "method": explore_method,
        "cvs": list(bias_cfg.cvs),
        "kbt": bias_cfg.kbt,
        "pace": bias_cfg.pace,
        "params": explore_params,
        "walls": [
            {"cv": w.cv, "at": w.at, "kappa": w.kappa, "kind": w.kind}
            for w in bias_cfg.walls
        ],
    }

    return ResolvedMethodConfig(
        mw_mode=mw_mode,
        slot_configs=slot_configs,
        slot_groups=slot_groups,
        explore_params=explore_params,
        explore_cfg=explore_cfg,
        explore_mode=explore_mode,
        local_explore=local_explore,
        deposit_weight_mode=deposit_weight_mode,
        aux_cvs=aux_cvs,
        cv_tempering=cv_tempering,
        noise_tempering=noise_tempering,
        score_tempering=score_tempering,
        joint_tempering=joint_tempering,
        path_tempering=path_tempering,
        needs_mean_shift_kernel=needs_mean_shift,
        expanded_score_pt=expanded_score_pt,
        composite_score_pt=composite_score_pt,
        integrator=integrator,
        tempering_mode=tempering_mode,
        replica_ladder=replica_ladder,
    )


@dataclass(frozen=True)
class CampaignConfig:
    """Validated boundary representation of a campaign YAML file."""

    name: str
    system: SystemConfig
    rollout: RolloutConfig
    adjoint_sde: AdjointSDEConfig
    study: StudyConfig
    bias: BiasConfig
    replicas: ReplicaExchangeConfig
    method: ResolvedMethodConfig
    n_walkers_cli: int = 1
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)

    def as_raw_dict(self) -> dict[str, Any]:
        """Return a shallow dictionary copy for leaf backend and CV builders."""
        return dict(self.raw)

    def to_dry_run_layout(self) -> dict[str, Any]:
        """Build the JSON replica-layout dictionary printed by ``--dry-run``."""
        layout: dict[str, Any] = {
            "n_replicas": len(self.replicas.replicas),
            "exchange_interval": self.replicas.exchange_interval,
            "explore_cvs": list(self.bias.cvs),
            "replicas": [
                {
                    "kbt": r.kbt,
                    "bias_scale": r.bias_scale,
                    "score_scale": r.score_scale,
                    "noise_scale": r.noise_scale,
                    "n_walkers": r.n_walkers,
                    "umbrella_center": r.umbrella_center,
                    "umbrella_kappa": r.umbrella_kappa,
                }
                for r in self.replicas.replicas
            ],
            "mode": self.replicas.mode,
            "preset": self.replicas.preset,
            "integrator": self.rollout.raw_integrator,
        }
        if self.method.mw_mode:
            layout["n_slots"] = self.replicas.n_slots
            layout["mw_layout"] = list(mw_group_sizes(self.replicas.replicas))
            layout["mw_bias_sharing"] = self.replicas.bias_sharing
            layout["mw_summary"] = mw_layout_summary(self.replicas)
        return layout

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        overrides: CLIStudyOverrides | None = None,
        validate_runtime: bool = True,
    ) -> "CampaignConfig":
        """Parse and validate a raw campaign YAML dictionary."""
        if not isinstance(data, Mapping):
            raise TypeError(f"campaign config must be a mapping; got {type(data).__name__}")
        opts = overrides or CLIStudyOverrides()
        campaign = dict(data)
        study_mut = dict(campaign.get("study") or {})
        if opts.model_id is not None:
            study_mut["model_id"] = str(opts.model_id)
            campaign["study"] = study_mut

        reject_removed_steer_study_keys(campaign.get("study"))
        reject_removed_feature_keys(campaign)

        replica_cfg = replica_configs_from_campaign(campaign)
        bias_cfg = resolve_bias_config_from_campaign(campaign)

        study_cfg = _parse_study_config(
            campaign,
            bias_cfg=bias_cfg,
            overrides=opts,
            validate_runtime=validate_runtime,
        )
        method_cfg = _resolve_method_config(
            campaign,
            replica_cfg=replica_cfg,
            bias_cfg=bias_cfg,
            cli_integrator=opts.integrator,
            n_walkers=opts.n_walkers,
            validate_runtime=validate_runtime,
        )

        default_diff_steps = 200 if study_cfg.model_id == "toy_double_well" else 32
        system_cfg = SystemConfig.from_dict(
            campaign.get("system") if isinstance(campaign.get("system"), Mapping) else None,
            default_diffusion_steps=default_diff_steps,
        )
        adjoint_raw = (
            campaign.get("adjoint_sde")
            if isinstance(campaign.get("adjoint_sde"), Mapping)
            else None
        )
        adjoint_cfg = AdjointSDEConfig.from_dict(adjoint_raw)
        rollout_cfg = RolloutConfig.from_blocks(
            campaign.get("rollout") if isinstance(campaign.get("rollout"), Mapping) else None,
            system=system_cfg,
            adjoint_data=adjoint_raw,
            resolved_integrator=method_cfg.integrator,
        )

        return cls(
            name=str(campaign.get("name", "target")),
            system=system_cfg,
            rollout=rollout_cfg,
            adjoint_sde=adjoint_cfg,
            study=study_cfg,
            bias=bias_cfg,
            replicas=replica_cfg,
            method=method_cfg,
            n_walkers_cli=int(opts.n_walkers),
            raw=campaign,
        )

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        *,
        overrides: CLIStudyOverrides | None = None,
        validate_runtime: bool = True,
    ) -> "CampaignConfig":
        """Load and validate a campaign YAML file from disk."""
        return cls.from_dict(
            load_campaign_yaml(path),
            overrides=overrides,
            validate_runtime=validate_runtime,
        )

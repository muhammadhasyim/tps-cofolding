"""The compatibility record of a run, from campaign and kernel."""

from __future__ import annotations

from typing import Any

from tps_cofolding.campaign import files as campaign_files
from tps_cofolding.io.checkpoint.compatibility import CompatibilitySpec
from tps_cofolding.campaign.replicas import ReplicaExchangeConfig
from tps_cofolding.tps.layout import mw_group_sizes


def _sucos_bias_bundle_sha256(bias_cvs: Any, study: dict[str, Any]) -> str | None:
    """Content hash of ``study.sucos.bundle`` when a bias CV reads it."""
    from tps_cofolding.cvs.sucos.rdkit_exact.exact_cpu import EXACT_SUCOS_NAMES  # noqa: PLC0415

    if not any(str(c).startswith("sucos_pocket_") or str(c) in EXACT_SUCOS_NAMES for c in (bias_cvs or ())):
        return None
    return _study_file_sha256((study.get("sucos") or {}).get("bundle"), "study.sucos.bundle")


def _xtal_bias_reference_sha256(bias_cvs: Any, study: dict[str, Any]) -> str | None:
    """Content hash of ``study.xtal.reference`` when a ``*_xtal`` bias CV reads it."""
    if not any(str(c).endswith("_xtal") for c in (bias_cvs or ())):
        return None
    return _study_file_sha256((study.get("xtal") or {}).get("reference"), "study.xtal.reference")


def _study_file_sha256(raw: Any, key: str) -> str | None:
    if not raw:
        return None
    import hashlib  # noqa: PLC0415

    return hashlib.sha256(campaign_files.existing_path(raw, key=key).read_bytes()).hexdigest()


def _build_compatibility_spec(
    *,
    explore_mode: str,
    replica_cfg: ReplicaExchangeConfig,
    bias_engine: str,
    leading_pace: int,
    exchange_interval: int,
    n_walkers: int,
    master_seed: int,
    world_size: int,
    collect_replica0_interval: int,
    shared_explore: bool,
    leading_ndim: int,
    aux_names: tuple[str, ...],
    dump_names: tuple[str, ...] = (),
    deterministic: bool,
    kernel_integrator: str | None = None,
    schedule_power: float | None = None,
    sigma_min_stop: float | None = None,
    sigma_tempering_max: float | None = None,
    sigma_tempering_min: float | None = None,
    tilt_placement: str | None = None,
    tempering_gate: dict[str, Any] | None = None,
    tempering_direction: str | None = None,
    pcn_noise_frame: str | None = None,
    sampler_params: dict[str, Any] | None = None,
    pcn_augmentation: str | None = None,
    structure_dump_interval_rounds: int = 250,
    structure_dump_scope: str = "all_walkers",
    structure_dump_formats: tuple[str, ...] = ("npz",),
    pcn_prob: float = 0.0,
    reshuffle_prob: float = 0.0,
    shoot_min_frac: float = 0.0,
    shoot_index_mode: str | None = None,
    shoot_p_zero: float | None = None,
    independent_shoot_index: bool | None = None,
    pcn_rho: float | None = None,
    pcn_full_seed: bool | None = None,
    move_schedule: str | None = None,
    denoiser_matmul_precision: str | None = None,
    denoiser_cached_conditioning: bool | None = None,
    sucos_bundle_sha256: str | None = None,
    xtal_reference_sha256: str | None = None,
) -> CompatibilitySpec:
    is_mw = replica_cfg.is_mw
    return CompatibilitySpec(
        oneopes_mode=explore_mode,
        n_replicas=len(replica_cfg.replicas),
        replica_configs=tuple(
            {
                "kbt": float(rep.kbt),
                "bias_scale": float(rep.bias_scale),
                "score_scale": float(rep.score_scale),
                "noise_scale": float(rep.noise_scale),
                "n_walkers": int(rep.n_walkers),
                "multithermal_temp_max": rep.multithermal_temp_max,
            }
            for rep in replica_cfg.replicas
        ),
        exchange_interval=int(exchange_interval),
        n_walkers_per_replica=int(n_walkers),
        master_seed=int(master_seed),
        world_size=int(world_size),
        collect_replica0_interval=int(collect_replica0_interval),
        shared_explore=bool(shared_explore),
        leading_ndim=int(leading_ndim),
        aux_cv_names=tuple(aux_names),
        dump_cv_names=tuple(dump_names),
        bias_engine=str(bias_engine),
        leading_pace=int(leading_pace),
        deterministic=bool(deterministic),
        replica_tempering_mode=replica_cfg.preset or replica_cfg.mode,
        kernel_integrator=kernel_integrator,
        schedule_power=schedule_power,
        sigma_min_stop=sigma_min_stop,
        sigma_tempering_max=sigma_tempering_max,
        sigma_tempering_min=sigma_tempering_min,
        tilt_placement=tilt_placement,
        tempering_gate=tempering_gate,
        tempering_direction=tempering_direction,
        pcn_noise_frame=pcn_noise_frame,
        sampler_params=dict(sampler_params) if sampler_params is not None else None,
        pcn_augmentation=pcn_augmentation,
        structure_dump_interval_rounds=int(structure_dump_interval_rounds),
        structure_dump_scope=str(structure_dump_scope),
        structure_dump_formats=tuple(structure_dump_formats),
        mw_layout=mw_group_sizes(replica_cfg.replicas) if is_mw else None,
        mw_bias_sharing=replica_cfg.bias_sharing if is_mw else None,
        pcn_prob=float(pcn_prob),
        reshuffle_prob=float(reshuffle_prob),
        shoot_min_frac=float(shoot_min_frac),
        shoot_index_mode=shoot_index_mode,
        shoot_p_zero=shoot_p_zero,
        independent_shoot_index=independent_shoot_index,
        pcn_rho=pcn_rho,
        pcn_full_seed=pcn_full_seed,
        move_schedule=move_schedule,
        denoiser_matmul_precision=denoiser_matmul_precision,
        denoiser_cached_conditioning=denoiser_cached_conditioning,
        sucos_bundle_sha256=sucos_bundle_sha256,
        xtal_reference_sha256=xtal_reference_sha256,
    )

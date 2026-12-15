"""The run driver: a campaign run in stages, from its settings to its final products, and its command line."""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Sequence

from tps_cofolding.campaign import files as campaign_files
from tps_cofolding.campaign.bias_stacks import expected_exchange_interval, validate_exchange_cadence
from tps_cofolding.io.checkpoint.compatibility import CheckpointError, validate_resume_target
from tps_cofolding.io.checkpoint.hooks import CheckpointRoundHooks
from tps_cofolding.io.checkpoint.restore import align_run_state_cv_columns, restore_run_state_from_checkpoint
from tps_cofolding.io.checkpoint.manager import CheckpointRuntime, CheckpointManager
from tps_cofolding.enhanced.opes.live_heights import (
    MbarLiveRefreshHooks,
    apply_deposit_weight_config,
    resolve_deposit_weight_mode,
)
from tps_cofolding.enhanced.opes.occupancy_freeze import (
    OccupancyFreezeHooks,
    current_update_until,
    parse_occupancy_freeze_config,
    sync_occupancy_freeze,
)
from tps_cofolding.enhanced.opes.convergence_freeze import (
    OpesConvergenceFreezeHooks,
    parse_opes_convergence_freeze_config,
    sync_opes_convergence_freeze,
)
from tps_cofolding.io.cv_dump import (
    parse_dump_cvs,
    stored_replica0_cv_names,
    try_write_all_replicas_cv_dump,
    try_write_replica0_cv_dump,
    validate_dump_cvs_known,
)
from tps_cofolding.enhanced.opes.bias_epochs import BIAS_EPOCH_DIRNAME, write_bias_epoch_snapshot
from tps_cofolding.campaign.replicas import (
    replica_configs_from_campaign,
    resolved_replica_ladder,
    validate_joint_tempering_config,
    validate_mw_config,
    validate_noise_tempering_config,
    validate_score_tempering_config,
)
from tps_cofolding.tps.layout import expand_mw_slots, mw_group_sizes, mw_slot_group_indices
from tps_cofolding.tps.shoot_index import parse_shoot_index_config
from tps_cofolding.tps.shooting import attach_pcn_controller
from tps_cofolding.tps.runner import init_run_state, run_replica_exchange
from tps_cofolding.tps.state import RoundSettings
from tps_cofolding.io.structures import StructureDumpRuntime
from tps_cofolding.backends.boltz2.build_kernel import build_live_kernel_for_backend
from tps_cofolding.campaign.cvs import build_extended_study_cv_fn, build_study_cv_fn_with_context
from tps_cofolding.io.atomic_json import atomic_write_json
from tps_cofolding.enhanced.from_campaign import composite_cv_names_for_bias, resolve_bias_config_from_campaign
from tps_cofolding.diffusion.seeds import seed_rank
from tps_cofolding.io.checkpoint.rng_state import configure_exact_runtime, restore_rng
from tps_cofolding.campaign.bias_stacks import (
    _build_composite_stacks,
    _build_cv_tempering_stacks,
    _build_mw_stacks,
    _build_noise_tempering_stacks,
    _build_score_tempering_stacks,
    _build_shared_explore_stacks,
    _build_torch_per_replica_stacks,
    apply_yaml_update_until_on_resume,
)
from tps_cofolding.io.landscape_files import (
    _composite_fes_kwargs,
    _estimator_fes_filename,
    _write_pooled_fes_estimators,
)
from tps_cofolding.campaign.schema import (
    DEFAULT_INTEGRATOR,
    _fes_sigma_fallback,
    _in_campaign_files,
    _is_cv_tempering_mode,
    _is_joint_tempering_mode,
    _is_mw_mode,
    _is_noise_tempering_mode,
    _is_score_tempering_mode,
    _ladder_is_path_tempered,
    _needs_mean_shift_kernel,
    _parse_checkpoint_settings,
    _parse_structure_dump_settings,
    _resolve_master_seed,
    _resolve_resume_mode,
    _resolve_reweight_cv_index,
    _resolve_structure_dump_topology,
    _resolve_yaml_path,
    load_campaign_yaml,
    mw_layout_summary,
    resolve_aux_cv_indices,
    resolve_integrator,
    resolve_numeric_bias_sigma,
    resolve_unbiased_round_moves,
    score_tempering_uses_local_explore,
    validate_round_schedule,
)
from tps_cofolding.campaign.validation import (
    reject_multi_process_environment,
    reject_removed_feature_keys,
    reject_removed_steer_study_keys,
    validate_composite_multicv_groups,
    validate_composite_score_pt_campaign,
    validate_expanded_score_pt_campaign,
    validate_no_bias_campaign,
)
from tps_cofolding.campaign.cpu_budget import _warn_cpu_oversubscription
from tps_cofolding.campaign.compatibility import (
    _build_compatibility_spec,
    _sucos_bias_bundle_sha256,
    _xtal_bias_reference_sha256,
)

logger = logging.getLogger(__name__)

__all__ = [
    "run_study",
    "main",
]


def _checkpoint_terminal_export(
    state: Any,
    *,
    run_root: Path,
    gen_dir: Path,
    campaign_yaml: Path | None,
    kbt0: float,
    tempering_mode: str | None,
) -> dict[str, Any] | None:
    """Partial ``tps_terminal_ensemble.npz`` from the in-memory state.

    Runs at every checkpoint so a cell that is killed before its final round
    still leaves a suite-readable ensemble. Uses the state the hook already
    holds rather than re-reading ``state.pt``. For a long time this call
    passed a keyword the exporter did not accept and the failure was logged
    at DEBUG, so no checkpoint ensemble was ever written; a failure is now a
    warning, and the checkpoint itself still never fails on it.
    """
    from tps_cofolding.io.terminals import export_terminals_from_state

    started = time.perf_counter()
    try:
        summary = export_terminals_from_state(
            state,
            checkpoint_dir=Path(run_root) / "checkpoints",
            generation=Path(gen_dir).name,
            output_dir=Path(run_root),
            campaign_yaml=campaign_yaml,
            kbt0=float(kbt0),
            tempering_mode=tempering_mode,
            partial=True,
            compress=False,
        )
    except Exception as exc:  # noqa: BLE001 — checkpoint must not fail
        logger.warning("checkpoint terminal export failed: %s", exc)
        return None
    logger.info(
        "Checkpoint terminal ensemble: %s n=%s n_eff=%.1f (%.1f s)",
        summary.get("ensemble_npz"),
        summary.get("n_samples"),
        float(summary.get("n_eff", float("nan"))),
        time.perf_counter() - started,
    )
    return summary


def _maybe_write_bias_epoch(
    probe: Any,
    root: Path,
    *,
    mc_step: int,
    stride: int,
    bias_cv_names: Sequence[str] | None = None,
) -> None:
    """Archive the live bias when this checkpoint opens a new epoch.

    Off unless ``fes.bias_epoch_stride`` is set, since only epoch-MBAR reads
    these and an in-flight run should not start writing files it never used to.
    The archive lives in the run root rather than the generation directory
    because ``keep_last`` deletes generations, and an epoch's bias is needed
    long after its generation is gone.
    """
    if int(stride) <= 0 or probe is None:
        return
    if not (hasattr(probe, "snapshot") and hasattr(probe, "save_state")):
        return
    epoch_index = int(mc_step) // int(stride)
    directory = Path(root) / BIAS_EPOCH_DIRNAME
    if (directory / f"epoch_{epoch_index:06d}.json").is_file():
        return
    write_bias_epoch_snapshot(
        probe.snapshot(),
        root,
        epoch_index=epoch_index,
        mc_step=int(mc_step),
        bias_cv_names=bias_cv_names,
    )
    logger.info(
        "Wrote bias epoch %d snapshot at mc_step=%d under %s",
        epoch_index,
        mc_step,
        directory,
    )


@dataclass(frozen=True)
class CheckpointProducts:
    """What a run writes beside each checkpoint generation, called once per generation.

    The freeze status of the deposit rules, the CV dumps, the pooled landscapes, the bias-saturation check with
    the frozen bias and its epoch snapshot, the ESS report, and the partial terminal ensemble, in this order. The
    generation itself is already complete when this runs; after each product the call stops if a checkpoint or
    exit signal has arrived (``should_stop``). Only the CV dumps may raise; every other product logs its failure.
    """

    out: Path
    campaign_yaml_path: Path | None
    ckpt_settings: Any
    bias_cfg: Any
    replica_cfg: Any
    explore_params: dict[str, Any]
    explore_biases: Sequence[Any] | None
    occupancy_cfg: Any | None
    convergence_cfg: Any | None
    dump_cvs: tuple[str, ...]
    stored_cv_names: tuple[str, ...]
    fes_cfg: Any
    bias_epoch_stride: int
    path_tempering: bool
    tempering_mode: str | None
    replica_ladder: Any

    @property
    def _fes(self) -> dict[str, Any]:
        return self.fes_cfg if isinstance(self.fes_cfg, dict) else {}

    def __call__(
        self,
        gen_dir: Path,
        state: Any,
        *,
        should_stop: Callable[[], bool] | None = None,
    ) -> None:
        def _stopped(step: str) -> bool:
            if should_stop is None or not should_stop():
                return False
            logger.info(
                "Stop signal during checkpoint diagnostics: skipping %s "
                "(generation %s is complete)",
                step,
                Path(gen_dir).name,
            )
            return True

        self.sync_freeze_status(gen_dir, state)
        self.write_cv_dumps(gen_dir, state)
        if _stopped("pooled landscape estimators"):
            return
        self.write_landscapes(gen_dir, state, should_stop=should_stop)
        if _stopped("bias saturation check"):
            return
        self.check_bias(gen_dir, state)
        if _stopped("ESS control-rule report"):
            return
        self.report_ess(gen_dir, state)
        if _stopped("terminal ensemble export"):
            return
        if self.ckpt_settings.terminal_export:
            _checkpoint_terminal_export(
                state,
                run_root=self.out,
                gen_dir=Path(gen_dir),
                campaign_yaml=self.campaign_yaml_path,
                kbt0=float(self.bias_cfg.kbt),
                tempering_mode=self.tempering_mode,
            )

    def sync_freeze_status(self, gen_dir: Path, state: Any) -> None:
        """The occupancy and OPES-convergence freeze rules, evaluated on the state of this generation."""
        if self.occupancy_cfg is not None:
            try:
                sync_occupancy_freeze(
                    r0_samples=getattr(state, "replica0_samples", ()) or (),
                    all_samples=getattr(state, "all_replica_samples", ()) or (),
                    explore_biases=self.explore_biases,
                    completed_round=int(getattr(state, "completed_round", 0) or 0),
                    config=self.occupancy_cfg,
                    output_dir=self.out,
                    checkpoint_dir=gen_dir,
                )
            except Exception as exc:  # noqa: BLE001 — diagnostic only
                logger.warning("Checkpoint occupancy freeze failed: %s", exc)
        if self.convergence_cfg is not None:
            try:
                sync_opes_convergence_freeze(
                    explore_biases=self.explore_biases,
                    completed_round=int(getattr(state, "completed_round", 0) or 0),
                    config=self.convergence_cfg,
                    output_dir=self.out,
                    checkpoint_dir=gen_dir,
                )
            except Exception as exc:  # noqa: BLE001 — diagnostic only
                logger.warning("Checkpoint OPES convergence freeze failed: %s", exc)

    def write_cv_dumps(self, gen_dir: Path, state: Any) -> None:
        """The replica-0 and all-replica CV dumps of the generation, when the campaign names dump CVs."""
        if not self.dump_cvs:
            return
        try_write_replica0_cv_dump(
            state.replica0_samples,
            out_json=Path(gen_dir) / "replica0_cv_dump.json",
            out_png=None,
            dump_cvs=self.dump_cvs,
            stored_cv_names=self.stored_cv_names,
            fes_cfg=self._fes,
            bias_sigma=self.explore_params.get("sigma", 0.2),
        )
        try_write_all_replicas_cv_dump(
            state.all_replica_samples,
            out_json=Path(gen_dir) / "all_replicas_cv_dump.json",
            dump_cvs=self.dump_cvs,
            stored_cv_names=self.stored_cv_names,
            fes_cfg=self._fes,
            bias_sigma=self.explore_params.get("sigma", 0.2),
            tempering_mode=self.tempering_mode,
            kbt0=float(self.bias_cfg.kbt),
            replica_ladder=self.replica_ladder,
            bias_sharing=self.replica_cfg.bias_sharing,
        )

    def write_landscapes(
        self,
        gen_dir: Path,
        state: Any,
        *,
        should_stop: Callable[[], bool] | None = None,
    ) -> None:
        """The pooled reweighted landscapes of every estimator the campaign asks for, in the generation."""
        try:
            fes_live = self._fes
            ckpt_samples = (
                state.all_replica_samples
                if self.path_tempering and state.all_replica_samples
                else state.replica0_samples
            )
            if ckpt_samples:
                reweight_cv = str(fes_live.get("reweight_cv", "phi"))
                sample_cv_len = len(ckpt_samples[0].cv)
                cv_index = _resolve_reweight_cv_index(
                    reweight_cv,
                    stored_cv_names=self.stored_cv_names,
                    sample_cv_len=sample_cv_len,
                )
                sigma_ckpt = resolve_numeric_bias_sigma(
                    self.explore_params.get("sigma", 0.2),
                    cv_index=cv_index,
                    fallback=_fes_sigma_fallback(fes_live),
                )
                estimator_summaries = _write_pooled_fes_estimators(
                    ckpt_samples,
                    out_dir=Path(gen_dir),
                    fes_cfg=fes_live,
                    cv_index=cv_index,
                    kbt=float(self.bias_cfg.kbt),
                    sigma=sigma_ckpt,
                    tempering_mode=self.tempering_mode,
                    replica_ladder=self.replica_ladder,
                    run_root=self.out,
                    bias_sharing=self.replica_cfg.bias_sharing,
                    should_stop=should_stop,
                    **_composite_fes_kwargs(state),
                )
                for estimator, written in estimator_summaries.items():
                    if written is None:
                        continue
                    fes_name = _estimator_fes_filename(self.tempering_mode, estimator)
                    logger.info(
                        "Checkpoint pooled landscape (%s): %s n=%s ess=%.2f ess/n_r0=%.3f",
                        estimator,
                        Path(gen_dir) / fes_name,
                        written.get("n_samples"),
                        float(written.get("effective_sample_size", 0.0)),
                        float(written.get("ess_over_n_replica0", float("nan"))),
                    )
        except Exception as exc:  # noqa: BLE001 — diagnostic only
            logger.warning("Checkpoint pooled landscape failed: %s", exc)

    def check_bias(self, gen_dir: Path, state: Any) -> None:
        """Warn when the explore bias is saturated; write the frozen bias once deposits stop, and its epoch."""
        try:
            from tps_cofolding.enhanced.opes.saturation import bias_v_contrast_kbt, warn_if_bias_saturated
            from tps_cofolding.enhanced.opes.scaled_explore import _unwrap_opes_bias

            probe = None
            if self.explore_biases:
                probe = _unwrap_opes_bias(self.explore_biases[0])
            if probe is not None and hasattr(probe, "evaluate"):
                fes_live = self._fes
                g_min = fes_live.get("dump_grid_min")
                g_max = fes_live.get("dump_grid_max")
                _, _, contrast = bias_v_contrast_kbt(
                    probe,
                    n_bins=24,
                    grid_min=g_min,
                    grid_max=g_max,
                )
                msg = warn_if_bias_saturated(contrast)
                if msg:
                    logger.warning("%s (checkpoint=%s)", msg, Path(gen_dir).name)
                # Persist a frozen snapshot once deposits stop.
                update_until = getattr(probe, "update_until", None)
                completed = int(getattr(state, "completed_round", 0) or 0)
                if (
                    update_until is not None
                    and completed > int(update_until)
                    and hasattr(probe, "snapshot")
                    and hasattr(probe, "save_state")
                ):
                    snap_path = Path(gen_dir) / "frozen_opes_bias.json"
                    if not snap_path.is_file():
                        probe.snapshot().save_state(snap_path)
                        logger.info(
                            "Wrote frozen OPES bias snapshot: %s (update_until=%s)",
                            snap_path,
                            update_until,
                        )
                _maybe_write_bias_epoch(
                    probe,
                    self.out,
                    mc_step=int(getattr(state, "completed_round", 0) or 0),
                    stride=self.bias_epoch_stride,
                    bias_cv_names=self.stored_cv_names,
                )
        except Exception as exc:  # noqa: BLE001 — diagnostic only
            logger.debug("bias saturation check skipped: %s", exc)

    def report_ess(self, gen_dir: Path, state: Any) -> None:
        """One log line: effective sample size of the pooled samples and the operating regime it indicates."""
        try:
            from tps_cofolding.io.cv_dump import ess_diagnostics_from_log_weights
            from tps_cofolding.reweighting.snis import reweight_log_weights_for_samples

            if state.all_replica_samples:
                logw = reweight_log_weights_for_samples(
                    state.all_replica_samples,
                    kbt0=float(self.bias_cfg.kbt),
                    tempering_mode=self.tempering_mode,
                )
                diag = ess_diagnostics_from_log_weights(logw)
                ess_n = float(diag["ess_over_n"])
                if ess_n < 0.2:
                    regime = (
                        "low ESS/n — bias likely too aggressive if transitions "
                        "are frequent; suspect CV if transitions are rare"
                    )
                elif ess_n > 0.7:
                    regime = (
                        "high ESS/n — target may be too close to unbiased; "
                        "check that transitions still occur"
                    )
                else:
                    regime = "ESS/n in useful 0.2–0.7 operating window"
                logger.info(
                    "ESS control rule (%s): ESS=%.2f ESS/n=%.4f "
                    "std(betaV)=%.3f max_w_ratio=%.3g — %s",
                    Path(gen_dir).name,
                    float(diag["ess"]),
                    ess_n,
                    float(diag["std_bias_kbt"]),
                    float(diag["max_weight_ratio"]),
                    regime,
                )
        except Exception as exc:  # noqa: BLE001 — diagnostic only
            logger.debug("ESS control-rule report skipped: %s", exc)


@dataclass(frozen=True)
class RunRequest:
    """Stage 1: the campaign with the model id set, its replica settings, the slots they expand to, the bias."""

    campaign: dict[str, Any]
    study: dict[str, Any]
    replica_cfg: Any
    mw_mode: bool
    slot_configs: Any
    slot_groups: tuple[int, ...] | None
    bias_cfg: Any


@dataclass(frozen=True)
class MoveSettings:
    """Stage 2: the probabilities and settings of the moves of a round, from the ``study:`` block."""

    reshuffle_prob: float
    pcn_prob: float
    pcn_config: Any | None
    shoot_min_frac: float
    shoot_index_config: Any
    move_schedule: str


@dataclass(frozen=True)
class MethodSettings:
    """Stage 3: which method the campaign runs: tempering flags, explore settings, auxiliary CVs, integrator."""

    explore_params: dict[str, Any]
    explore_cfg: dict[str, Any]
    explore_mode: str
    local_explore: bool
    deposit_weight_mode: str
    aux_cvs: tuple[str, ...]
    dump_cvs: Any
    cv_tempering: bool
    noise_tempering: bool
    score_tempering: bool
    joint_tempering: bool
    path_tempering: bool
    needs_mean_shift_kernel: bool
    composite_score_pt: bool
    integrator: str
    tempering_mode: str | None
    replica_ladder: Any


@dataclass(frozen=True)
class RunControl:
    """Stage 4: output folder, checkpoint and dump settings, target rounds, seeds, and whether to resume."""

    out: Path
    campaign_yaml_path: Path | None
    ckpt_settings: Any
    dump_settings: Any
    target_rounds: int
    master_seed: int
    rank_seed: int
    driver_rng: random.Random
    do_resume: bool
    resume_path: Path | None


@dataclass(frozen=True)
class ModelContext:
    """Stage 5: the kernel, the CV function, what the kernel builder reports, and the layout of the CV vector."""

    kernel: Any
    cv_fn: Any
    kernel_context: dict[str, Any] | None
    leading_ndim: int
    aux_names: Any


@dataclass(frozen=True)
class BiasStacks:
    """Stage 6: the bias stack of every slot (explore bias and auxiliary biases)."""

    explore_bias: Any | None
    explore_biases: Any | None
    auxiliary_biases_list: Any | None
    shared_explore: bool


@dataclass(frozen=True)
class RunPlan:
    """Stage 7: sample collection interval, structure-dump topology, and the tempering settings of the record."""

    collect_replica0_interval: Any
    dump_topology: Any
    dump_n_struct: Any
    tempering_settings: dict[str, Any]


@dataclass(frozen=True)
class CheckpointSetup:
    """Stage 8: the compatibility record, the checkpoint manager (none when checkpoints are off), resume or not."""

    compatibility: Any
    manager: CheckpointManager | None
    do_resume: bool


@dataclass(frozen=True)
class ResumedRun:
    """Stage 9: the restored state (none for a fresh run), where it came from, and the stacks it carries."""

    initial_state: Any | None
    resumed_from: str | None
    stacks: BiasStacks


@dataclass(frozen=True)
class FreezeRules:
    """Stage 10: the occupancy and OPES-convergence freeze rules, already evaluated on a restored state."""

    occupancy_cfg: Any | None
    convergence_cfg: Any | None


@dataclass(frozen=True)
class RoundPlan:
    """Stage 11: the round settings, the collaborators of the round loop and the rounds still to run."""

    settings: RoundSettings
    runner_args: dict[str, Any]
    additional_rounds: int


@dataclass(frozen=True)
class HookChain:
    """Stage 12: the hooks the round loop calls, the checkpoint hooks among them, and the state to start from."""

    hooks: Any | None
    checkpoint_hooks: CheckpointRoundHooks | None
    initial_state: Any | None


def _read_request(campaign: dict[str, Any], *, model_id: str | None, n_walkers: int) -> RunRequest:
    """Stage 1: set the model id, read the replica settings and expand them to slots."""
    study_mut = dict(campaign.get("study") or {})
    changed = False
    if model_id is not None:
        study_mut["model_id"] = str(model_id)
        changed = True
    if changed:
        campaign = dict(campaign)
        campaign["study"] = study_mut
    replica_cfg = replica_configs_from_campaign(campaign)
    mw_mode = _is_mw_mode(replica_cfg)
    if mw_mode:
        validate_mw_config(replica_cfg)
        slot_configs = expand_mw_slots(replica_cfg.replicas)
        slot_groups: tuple[int, ...] | None = mw_slot_group_indices(replica_cfg.replicas)
        logger.info("%s", mw_layout_summary(replica_cfg))
    else:
        slot_configs = tuple(replica_cfg.replicas)
        slot_groups = None
    n_slots = len(slot_configs)
    _warn_cpu_oversubscription(n_slots, int(n_walkers))
    bias_cfg = resolve_bias_config_from_campaign(campaign)
    return RunRequest(
        campaign=campaign,
        study=campaign.get("study") or {},
        replica_cfg=replica_cfg,
        mw_mode=mw_mode,
        slot_configs=slot_configs,
        slot_groups=slot_groups,
        bias_cfg=bias_cfg,
    )


def _read_move_settings(request: RunRequest, *, reshuffle_prob: float | None) -> MoveSettings:
    """Stage 2: the move probabilities of a round, with the keys that were removed refused."""
    study = request.study
    if reshuffle_prob is not None:
        requested_reshuffle_prob: float | None = float(reshuffle_prob)
    elif "reshuffle_prob" in study:
        requested_reshuffle_prob = float(study["reshuffle_prob"])
    else:
        requested_reshuffle_prob = None
    shoot_min_frac = float(study.get("shoot_min_frac", 0.0))
    shoot_index_config = parse_shoot_index_config(study)
    pcn_prob = float(study.get("pcn_prob", 0.0))
    reject_removed_steer_study_keys(study)
    reject_removed_feature_keys(request.campaign)
    move_schedule = str(study.get("move_schedule", "composed"))
    resolved_reshuffle_prob = resolve_unbiased_round_moves(
        bias_method=str(request.bias_cfg.method),
        requested_reshuffle_prob=requested_reshuffle_prob,
        pcn_prob=pcn_prob,
        move_schedule=move_schedule,
    )
    from tps_cofolding.tps.shooting import pcn_config_from_dict, reject_legacy_tube_keys

    reject_legacy_tube_keys(study)
    pcn_config = pcn_config_from_dict(study.get("pcn"))
    if pcn_prob > 0.0 and pcn_config is None:
        pcn_config = pcn_config_from_dict({"rho": 0.8})
    if float(resolved_reshuffle_prob) + pcn_prob > 1.0 + 1e-12:
        raise ValueError(
            "study.reshuffle_prob + study.pcn_prob must be <= 1; "
            f"got {resolved_reshuffle_prob} + {pcn_prob}",
        )
    return MoveSettings(
        reshuffle_prob=resolved_reshuffle_prob,
        pcn_prob=pcn_prob,
        pcn_config=pcn_config,
        shoot_min_frac=shoot_min_frac,
        shoot_index_config=shoot_index_config,
        move_schedule=move_schedule,
    )


def _resolve_method(request: RunRequest, *, integrator: str, n_walkers: int) -> MethodSettings:
    """Stage 3: the method of the campaign, with every combination the driver cannot run refused."""
    campaign = request.campaign
    replica_cfg = request.replica_cfg
    bias_cfg = request.bias_cfg
    mw_mode = request.mw_mode
    explore_params = dict(bias_cfg.params)
    legacy_mode = explore_params.pop("oneopes_mode", None)
    if (
        legacy_mode is not None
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
    # Aux CVs select the MultiCV stacks; walker sharing is n_i.
    explore_mode = "oneopes_multicv" if aux_cvs else "oneopes"
    fes_cfg_early = request.study.get("fes") or {}
    dump_cvs = parse_dump_cvs(fes_cfg_early if isinstance(fes_cfg_early, dict) else {})
    cv_tempering = _is_cv_tempering_mode(replica_cfg)
    noise_tempering = _is_noise_tempering_mode(replica_cfg)
    score_tempering = _is_score_tempering_mode(replica_cfg)
    joint_tempering = _is_joint_tempering_mode(replica_cfg)
    path_tempering = _ladder_is_path_tempered(replica_cfg) or mw_mode
    needs_mean_shift_kernel = _needs_mean_shift_kernel(replica_cfg)
    rollout_block = campaign.get("rollout") or {}
    integrator = resolve_integrator(
        cli_integrator=integrator,
        rollout_integrator=rollout_block.get("integrator"),
        score_tempering=needs_mean_shift_kernel,
    )
    # A noise-knob ladder has no mean shift but still needs the tempering
    # builder: its gate, holder frame and tilt recording live there.
    from tps_cofolding.enhanced.tempering.options import campaign_has_tempered_replicas

    if campaign_has_tempered_replicas(campaign):
        needs_mean_shift_kernel = True
    tempering_mode = (
        replica_cfg.preset or replica_cfg.mode if path_tempering else None
    )
    # Stamped into the CV dumps so post-hoc reweighting reads the sampled
    # (gamma, c) rather than re-deriving it from the YAML knobs.
    replica_ladder = resolved_replica_ladder(
        replica_cfg.replicas, mode=replica_cfg.preset or replica_cfg.mode,
    )
    if noise_tempering:
        validate_noise_tempering_config(replica_cfg)
    if score_tempering and not mw_mode:
        validate_score_tempering_config(replica_cfg, n_walkers_per_replica=int(n_walkers))
        if int(n_walkers) > 1:
            raise ValueError("score preset requires n_walkers=1 (use replicas[].n_walkers)")
    if joint_tempering:
        validate_joint_tempering_config(replica_cfg)
    expanded_score_pt = bias_cfg.method == "opes_expanded_score_pt"
    composite_score_pt = bias_cfg.method in {"opes_composite", "opes_composite_score_pt"}
    if mw_mode:
        if int(n_walkers) > 1:
            raise ValueError(
                "walker multiplicity is replicas[].n_walkers, not --n-walkers; "
                f"pass n_walkers=1 (got {n_walkers})",
            )
        if aux_cvs and not composite_score_pt:
            raise ValueError(
                "multi-walker replicas do not support auxiliary MultiCV replicas yet"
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
    return MethodSettings(
        explore_params=explore_params,
        explore_cfg=explore_cfg,
        explore_mode=explore_mode,
        local_explore=local_explore,
        deposit_weight_mode=deposit_weight_mode,
        aux_cvs=aux_cvs,
        dump_cvs=dump_cvs,
        cv_tempering=cv_tempering,
        noise_tempering=noise_tempering,
        score_tempering=score_tempering,
        joint_tempering=joint_tempering,
        path_tempering=path_tempering,
        needs_mean_shift_kernel=needs_mean_shift_kernel,
        composite_score_pt=composite_score_pt,
        integrator=integrator,
        tempering_mode=tempering_mode,
        replica_ladder=replica_ladder,
    )


def _resolve_run_control(
    request: RunRequest,
    *,
    n_rounds: int,
    output_dir: str | Path | None,
    yaml_path: Path | str | None,
    structure_dump_interval: int | None,
    resume: str | None,
    resume_from: str | Path | None,
    checkpoint_interval: int | None,
    checkpoint_keep_last: int | None,
    seed: int | None,
    rank: int,
    world_size: int,
) -> RunControl:
    """Stage 4: create the output folder, read checkpoint and dump settings, seed the run, decide on resume."""
    campaign = request.campaign
    out = campaign_files.output_path(output_dir if output_dir is not None else "outputs/oneopes")
    out.mkdir(parents=True, exist_ok=True)
    campaign_yaml_path = _resolve_yaml_path(campaign, Path(yaml_path) if yaml_path else None)

    ckpt_settings = _parse_checkpoint_settings(campaign)
    dump_settings = _parse_structure_dump_settings(
        campaign, interval_override=structure_dump_interval,
    )
    if resume is not None:
        ckpt_settings = replace(ckpt_settings, resume=str(resume).lower())
    if checkpoint_interval is not None:
        ckpt_settings = replace(ckpt_settings, interval_rounds=int(checkpoint_interval))
    if checkpoint_keep_last is not None:
        ckpt_settings = replace(ckpt_settings, keep_last=int(checkpoint_keep_last))

    target_rounds = int(n_rounds)
    if ckpt_settings.exact:
        configure_exact_runtime(strict=True)
    master_seed = _resolve_master_seed(campaign, cli_seed=seed)
    os.environ["TPS_MASTER_SEED"] = str(master_seed)
    if int(world_size) > 1:
        os.environ.setdefault("TPS_DETERMINISTIC_ROW_RNG", "1")
    rank_seed = seed_rank(master_seed, rank)
    driver_rng = random.Random(rank_seed)
    do_resume, resume_path = _resolve_resume_mode(
        ckpt_settings,
        out,
        resume_from=Path(resume_from) if resume_from is not None else None,
    )
    return RunControl(
        out=out,
        campaign_yaml_path=campaign_yaml_path,
        ckpt_settings=ckpt_settings,
        dump_settings=dump_settings,
        target_rounds=target_rounds,
        master_seed=master_seed,
        rank_seed=rank_seed,
        driver_rng=driver_rng,
        do_resume=do_resume,
        resume_path=resume_path,
    )


def _build_model(
    request: RunRequest,
    method: MethodSettings,
    control: RunControl,
    *,
    kernel: Any | None,
    cv_fn: Any | None,
    model_id: str | None,
    yaml_path: Path | str | None,
    device: str,
    n_sde_steps: int | None,
    n_walkers: int,
) -> ModelContext:
    """Stage 5: the kernel and the CV function (given, the toy model's, or built for the named model)."""
    campaign = request.campaign
    bias_cfg = request.bias_cfg
    aux_cvs = method.aux_cvs
    dump_cvs = method.dump_cvs
    kernel_context: dict[str, Any] | None = None
    if kernel is None and cv_fn is None:
        from tps_cofolding.backends.registry import get_model as _get_model

        _named_model = str(model_id or (campaign.get("study") or {}).get("model_id") or "boltz2")
        if _get_model(_named_model).backend == "toy":
            # The analytic double well brings its own kernel and collective variables; nothing is loaded.
            from tps_cofolding.backends.toy import build_double_well

            _toy = build_double_well(campaign, n_steps=n_sde_steps)
            kernel, cv_fn = _toy.kernel, _toy.cv_fn
    if kernel is None or cv_fn is None:
        resolved_yaml = _resolve_yaml_path(campaign, Path(yaml_path) if yaml_path else None)
        resolved_model_id = str(
            model_id or (campaign.get("study") or {}).get("model_id") or "boltz2"
        )
        from tps_cofolding.backends.registry import get_model

        # Raises for a model id this release does not have.
        backend_name = get_model(resolved_model_id).backend
        # Always dispatch by model/backend, so that a campaign naming another
        # backend is refused instead of running Boltz-2 dynamics.
        kernel, kernel_context = build_live_kernel_for_backend(
            campaign,
            yaml_path=resolved_yaml,
            device=device,
            backend=backend_name,
            n_sde_steps=n_sde_steps,
            multiplicity=max(1, int(n_walkers)),
            seed=control.rank_seed,
            score_tempering=bool(method.needs_mean_shift_kernel),
            model_id=resolved_model_id,
        )
        if cv_fn is None:
            need_extended = bool(aux_cvs) or bool(dump_cvs)
            if need_extended:
                cv_fn, leading_ndim, aux_names = build_extended_study_cv_fn(
                    campaign,
                    bias_cfg,
                    aux_cvs=aux_cvs,
                    dump_cvs=dump_cvs,
                    kernel_context=kernel_context,
                )
            else:
                cv_fn = build_study_cv_fn_with_context(
                    campaign,
                    bias_cfg,
                    kernel_context=kernel_context,
                )
                leading_ndim = len(bias_cfg.cvs)
                aux_names = aux_cvs
        else:
            leading_ndim = len(bias_cfg.cvs)
            aux_names = aux_cvs
    else:
        leading_ndim = len(bias_cfg.cvs)
        aux_names = aux_cvs

    from tps_cofolding.io.compute_cost import reset_nfe_counter

    reset_nfe_counter()

    if dump_cvs:
        benchmark = str((campaign.get("system") or {}).get("benchmark", "")).strip().lower()
        validate_dump_cvs_known(
            dump_cvs,
            bias_cvs=bias_cfg.cvs,
            aux_names=aux_names,
            benchmark=benchmark,
        )
    return ModelContext(
        kernel=kernel,
        cv_fn=cv_fn,
        kernel_context=kernel_context,
        leading_ndim=leading_ndim,
        aux_names=aux_names,
    )


def _build_bias_stacks(
    request: RunRequest,
    method: MethodSettings,
    model: ModelContext,
    control: RunControl,
    *,
    device: str,
    mpi_comm: Any | None,
    n_walkers: int,
) -> BiasStacks:
    """Stage 6: the bias stack of every slot, by the builder of the method."""
    replica_cfg = request.replica_cfg
    bias_cfg = request.bias_cfg
    mw_mode = request.mw_mode
    explore_cfg = method.explore_cfg
    explore_params = method.explore_params
    aux_cvs = method.aux_cvs
    out = control.out
    shared_explore = False
    if method.composite_score_pt:
        explore_bias = None
        stored_names = stored_replica0_cv_names(
            bias_cfg.cvs,
            model.aux_names,
            method.dump_cvs,
        )
        aux_cv_indices = (
            resolve_aux_cv_indices(aux_cvs, stored_names) if aux_cvs else ()
        )
        aux_sigma_raw = explore_params.get("aux_sigma", (0.08, 0.25, 0.10))
        explore_biases, auxiliary_biases_list = _build_composite_stacks(
            replica_cfg,
            explore_cfg=explore_cfg,
            device=device,
            work_dir=out,
            mpi_comm=mpi_comm,
            aux_cvs=aux_cvs,
            aux_barrier=float(explore_params.get("aux_barrier", 3.0)),
            aux_sigma=aux_sigma_raw,
            aux_cv_indices=aux_cv_indices,
        )
        shared_explore = False
        logger.info(
            "composite OPES stacks: local explore + progressive expanded; %s",
            mw_layout_summary(replica_cfg) if mw_mode else f"{len(explore_biases)} replicas",
        )
        if aux_cvs:
            logger.info(
                "composite MultiCV: aux_cvs=%s indices=%s barrier=%s",
                list(aux_cvs),
                list(aux_cv_indices),
                float(explore_params.get("aux_barrier", 3.0)),
            )
    elif mw_mode:
        explore_bias = None
        explore_biases, auxiliary_biases_list = _build_mw_stacks(
            replica_cfg,
            explore_cfg=explore_cfg,
            device=device,
            work_dir=out,
            mpi_comm=mpi_comm,
        )
        shared_explore = False
        logger.info(
            "%s; reweight with explore_bias_kbt + rescorable joint path weight",
            mw_layout_summary(replica_cfg),
        )
    elif method.score_tempering:
        explore_bias = None
        use_local = score_tempering_uses_local_explore(
            aux_cvs=aux_cvs,
            explore_params={"local_explore": method.local_explore},
        )
        if use_local:
            explore_biases, auxiliary_biases_list = _build_torch_per_replica_stacks(
                replica_cfg,
                explore_cfg=explore_cfg,
                explore_params=explore_params,
                aux_cvs=aux_cvs,
                explore_mode="oneopes_multicv" if aux_cvs else "oneopes",
                device=device,
                work_dir=out,
                mpi_comm=mpi_comm,
            )
            logger.info(
                "Score tempering (reverse-SDE): local Explore per replica "
                "score_scale ladder=%s aux_cvs=%s; "
                "reweight with explore_bias_kbt + rescorable path weight",
                [float(r.score_scale) for r in replica_cfg.replicas],
                list(aux_cvs),
            )
        else:
            explore_biases, auxiliary_biases_list = _build_score_tempering_stacks(
                replica_cfg,
                explore_cfg=explore_cfg,
                device=device,
                work_dir=out,
                mpi_comm=mpi_comm,
                n_walkers_per_replica=int(n_walkers),
            )
            logger.info(
                "Score tempering (reverse-SDE): per-replica score_scale ladder=%s; "
                "reweight with explore_bias_kbt + rescorable path weight",
                [float(r.score_scale) for r in replica_cfg.replicas],
            )
        shared_explore = False
    elif method.noise_tempering:
        explore_bias = None
        explore_biases, auxiliary_biases_list = _build_noise_tempering_stacks(
            replica_cfg,
            explore_cfg=explore_cfg,
            device=device,
            work_dir=out,
            mpi_comm=mpi_comm,
        )
        shared_explore = False
        logger.info(
            "Noise tempering (EDM): per-replica noise_scale ladder=%s; "
            "reweight with explore_bias_kbt + log_path_weight",
            [float(r.noise_scale) for r in replica_cfg.replicas],
        )
    elif method.joint_tempering or method.path_tempering:
        explore_bias = None
        explore_biases, auxiliary_biases_list = _build_shared_explore_stacks(
            replica_cfg,
            explore_cfg=explore_cfg,
            device=device,
            work_dir=out,
            mpi_comm=mpi_comm,
        )
        shared_explore = False
        logger.info(
            "%s: per-replica (gamma, c) ladder=%s; reweight with "
            "explore_bias_kbt + rescorable joint path weight",
            replica_cfg.preset or replica_cfg.mode,
            [r.tempering_params for r in replica_cfg.replicas],
        )
    elif method.cv_tempering:
        explore_bias = None
        explore_biases, auxiliary_biases_list = _build_cv_tempering_stacks(
            replica_cfg,
            explore_cfg=explore_cfg,
            device=device,
            work_dir=out,
            mpi_comm=mpi_comm,
        )
        shared_explore = False
    else:
        explore_bias = None
        explore_biases, auxiliary_biases_list = _build_torch_per_replica_stacks(
            replica_cfg,
            explore_cfg=explore_cfg,
            explore_params=explore_params,
            aux_cvs=aux_cvs,
            explore_mode=method.explore_mode if aux_cvs else "oneopes",
            device=device,
            work_dir=out,
            mpi_comm=mpi_comm,
        )
        if shared_explore and explore_biases:
            explore_bias = explore_biases[0]
    return BiasStacks(
        explore_bias=explore_bias,
        explore_biases=explore_biases,
        auxiliary_biases_list=auxiliary_biases_list,
        shared_explore=shared_explore,
    )


def _plan_run(
    request: RunRequest,
    moves: MoveSettings,
    method: MethodSettings,
    control: RunControl,
    model: ModelContext,
    *,
    collect_replica0_interval: int | None,
) -> RunPlan:
    """Stage 7: check the exchange cadence, fix the collection interval and the dump topology, log the plan."""
    campaign = request.campaign
    replica_cfg = request.replica_cfg
    bias_cfg = request.bias_cfg
    target_rounds = control.target_rounds
    dump_settings = control.dump_settings
    kernel_context = model.kernel_context
    pcn_config = moves.pcn_config
    expected_exchange = expected_exchange_interval(bias_cfg.pace)
    # The pace/10 rule is the exchange cadence of OPES replica exchange in molecular dynamics. A path
    # ladder swaps whole trajectories once per MC round, so the rule does not
    # apply and enforcing it would forbid the ladders already in flight.
    free_cadence = method.score_tempering or request.mw_mode
    if not free_cadence:
        validate_exchange_cadence(
            leading_pace=bias_cfg.pace,
            exchange_interval=replica_cfg.exchange_interval,
        )
    logger.info(
        "Exchange cadence: leading_pace=%s exchange_interval=%s (expected %s) "
        "reshuffle_prob=%s pcn_prob=%s shoot_min_frac=%s shoot_index_mode=%s",
        bias_cfg.pace,
        replica_cfg.exchange_interval,
        expected_exchange if not free_cadence else f"n/a ({replica_cfg.mode})",
        moves.reshuffle_prob,
        moves.pcn_prob,
        moves.shoot_min_frac,
        moves.shoot_index_config.mode,
    )

    if collect_replica0_interval is None:
        study = campaign.get("study") or {}
        yaml_collect = study.get("collect_replica0_interval")
        if yaml_collect is not None:
            collect_replica0_interval = max(1, int(yaml_collect))
        else:
            collect_replica0_interval = (
                1 if int(target_rounds) <= 10_000 else max(1, int(target_rounds) // 1000)
            )
    logger.info(
        "Replica-0 collection interval: every %s MC steps (%s samples expected)",
        collect_replica0_interval,
        int(target_rounds) // int(collect_replica0_interval),
    )
    dump_topology, dump_n_struct, dump_topology_reason = (
        _resolve_structure_dump_topology(campaign, kernel_context)
    )
    if "mmcif" in dump_settings.formats and dump_topology is None:
        # A cell that quietly writes npz only is discovered after it has spent
        # its GPU-days; a single warning line does not survive a 10,000-round
        # log. This check runs before any sampling, so refusing costs nothing.
        raise ValueError(
            "study.structure_dump.formats includes mmcif but no CV topology "
            f"could be resolved: {dump_topology_reason}. Build the topology "
            "cache for this target, or drop mmcif from "
            "study.structure_dump.formats if npz alone is intended -- the "
            "mmCIF writer must use the same topology the CVs use, so it cannot "
            "fall back to anything else.",
        )
    logger.info(
        "All-walker structure dump: every %s MC steps, scope=%s formats=%s "
        "(independent of checkpoint.interval_rounds=%s and collect_replica0_interval)",
        dump_settings.interval_rounds,
        dump_settings.scope,
        list(dump_settings.formats),
        control.ckpt_settings.interval_rounds,
    )

    tempering_settings = {
        key: (kernel_context or {}).get(key)
        for key in (
            "tilt_placement", "tempering_gate", "tempering_direction", "pcn_noise_frame",
        )
    }
    tempering_settings["integrator"] = (kernel_context or {}).get("integrator")
    tempering_settings["pcn_augmentation"] = (
        pcn_config.augmentation if pcn_config is not None else None
    )
    af3_sampler = (kernel_context or {}).get("sampler_params")
    tempering_settings["align_to_denoised"] = (
        af3_sampler.get("align_to_denoised") if isinstance(af3_sampler, dict) else None
    )
    logger.info(
        "tempering: integrator=%s tilt_placement=%s tempering_gate=%s "
        "tempering_direction=%s pcn_noise_frame=%s pcn_augmentation=%s",
        tempering_settings["integrator"],
        tempering_settings["tilt_placement"],
        tempering_settings["tempering_gate"],
        tempering_settings["tempering_direction"],
        tempering_settings["pcn_noise_frame"],
        tempering_settings["pcn_augmentation"],
    )
    if isinstance(af3_sampler, dict):
        logger.info(
            "af3 sampler: align_to_denoised=%s params=%s",
            tempering_settings["align_to_denoised"],
            af3_sampler,
        )
    return RunPlan(
        collect_replica0_interval=collect_replica0_interval,
        dump_topology=dump_topology,
        dump_n_struct=dump_n_struct,
        tempering_settings=tempering_settings,
    )


def _context_value(kernel_context: dict[str, Any] | None, key: str, convert: Callable[[Any], Any]) -> Any:
    """``convert(kernel_context[key])``, or ``None`` when the context or the value is missing."""
    if kernel_context and kernel_context.get(key) is not None:
        return convert(kernel_context[key])
    return None


def _open_checkpoints(
    request: RunRequest,
    moves: MoveSettings,
    method: MethodSettings,
    control: RunControl,
    model: ModelContext,
    stacks: BiasStacks,
    plan: RunPlan,
    *,
    n_walkers: int,
    rank: int,
    world_size: int,
) -> CheckpointSetup:
    """Stage 8: the compatibility record of the run and, when checkpoints are on, the checkpoint manager."""
    replica_cfg = request.replica_cfg
    bias_cfg = request.bias_cfg
    kernel_context = model.kernel_context
    ckpt_settings = control.ckpt_settings
    dump_settings = control.dump_settings
    pcn_config = moves.pcn_config
    compatibility = _build_compatibility_spec(
        explore_mode=method.explore_mode,
        replica_cfg=replica_cfg,
        bias_engine=bias_cfg.engine,
        leading_pace=bias_cfg.pace,
        exchange_interval=replica_cfg.exchange_interval,
        n_walkers=int(n_walkers),
        master_seed=control.master_seed,
        world_size=int(world_size),
        collect_replica0_interval=int(plan.collect_replica0_interval),
        shared_explore=stacks.shared_explore,
        leading_ndim=int(model.leading_ndim),
        aux_names=tuple(model.aux_names),
        dump_names=tuple(method.dump_cvs),
        deterministic=ckpt_settings.exact,
        kernel_integrator=(
            str(kernel_context.get("integrator"))
            if kernel_context and kernel_context.get("integrator") is not None
            else str(method.integrator)
        ),
        schedule_power=_context_value(kernel_context, "schedule_power", float),
        sigma_min_stop=_context_value(kernel_context, "sigma_min_stop", float),
        sigma_tempering_max=_context_value(kernel_context, "sigma_tempering_max", float),
        sigma_tempering_min=_context_value(kernel_context, "sigma_tempering_min", float),
        tilt_placement=_context_value(kernel_context, "tilt_placement", str),
        tempering_gate=_context_value(kernel_context, "tempering_gate", dict),
        tempering_direction=_context_value(kernel_context, "tempering_direction", str),
        pcn_noise_frame=_context_value(kernel_context, "pcn_noise_frame", str),
        structure_dump_interval_rounds=int(dump_settings.interval_rounds),
        structure_dump_scope=str(dump_settings.scope),
        structure_dump_formats=tuple(dump_settings.formats),
        pcn_prob=float(moves.pcn_prob),
        reshuffle_prob=float(moves.reshuffle_prob),
        shoot_min_frac=float(moves.shoot_min_frac),
        shoot_index_mode=str(moves.shoot_index_config.mode),
        shoot_p_zero=float(moves.shoot_index_config.p_zero),
        independent_shoot_index=bool(moves.shoot_index_config.independent_shoot_index),
        sampler_params=_context_value(kernel_context, "sampler_params", dict),
        pcn_augmentation=(
            str(pcn_config.augmentation) if pcn_config is not None else None
        ),
        pcn_rho=float(pcn_config.rho) if pcn_config is not None else None,
        pcn_full_seed=bool(pcn_config.full_seed) if pcn_config is not None else None,
        move_schedule=moves.move_schedule,
        denoiser_matmul_precision=(
            str(kernel_context["denoiser_matmul_precision"])
            if kernel_context and kernel_context.get("denoiser_matmul_precision")
            else None
        ),
        denoiser_cached_conditioning=_context_value(kernel_context, "denoiser_cached_conditioning", bool),
        sucos_bundle_sha256=_sucos_bias_bundle_sha256(bias_cfg.cvs, request.study),
        xtal_reference_sha256=_xtal_bias_reference_sha256(bias_cfg.cvs, request.study),
    )

    do_resume = control.do_resume
    if do_resume and not ckpt_settings.enabled:
        logger.warning("Resume requested but checkpoint.enabled=false; starting fresh")
        do_resume = False

    checkpoint_manager: CheckpointManager | None = None
    if ckpt_settings.enabled:
        checkpoint_manager = CheckpointManager(
            control.out,
            compatibility=compatibility,
            rank=int(rank),
            world_size=int(world_size),
            keep_last=ckpt_settings.keep_last,
        )
        CheckpointManager.install_signal_handlers()
    return CheckpointSetup(compatibility=compatibility, manager=checkpoint_manager, do_resume=do_resume)


def _resume(
    request: RunRequest,
    moves: MoveSettings,
    method: MethodSettings,
    control: RunControl,
    model: ModelContext,
    stacks: BiasStacks,
    checkpoints: CheckpointSetup,
    *,
    device: str,
    rank: int,
) -> ResumedRun:
    """Stage 9: the state restored from the latest (or the named) generation, or nothing for a fresh run."""
    checkpoint_manager = checkpoints.manager
    if not (checkpoints.do_resume and checkpoint_manager is not None):
        return ResumedRun(initial_state=None, resumed_from=None, stacks=stacks)
    bias_cfg = request.bias_cfg
    compatibility = checkpoints.compatibility
    resume_path = control.resume_path
    master_seed = control.master_seed
    target_rounds = control.target_rounds
    explore_params = method.explore_params
    resume_gen_dir: Path | None
    if resume_path is not None and resume_path.is_dir():
        resume_gen_dir = resume_path
    else:
        resume_gen_dir = checkpoint_manager.discover_latest()
    if resume_gen_dir is None:
        raise CheckpointError("resume requested but no valid checkpoint generation found")
    gen_dir = resume_gen_dir
    checkpoint_manager.validate_manifest(gen_dir, runtime_spec=compatibility)
    payload = checkpoint_manager.load_rank_state(int(rank), generation=gen_dir)
    manifest = checkpoint_manager.validate_manifest(gen_dir, runtime_spec=compatibility)
    checkpoint_master = manifest.get("master_seed")
    if checkpoint_master is not None and int(checkpoint_master) != int(master_seed):
        raise CheckpointError(
            f"supplied seed {master_seed} differs from checkpoint seed {checkpoint_master}",
        )
    initial_state, rng_snapshot = restore_run_state_from_checkpoint(
        payload,
        device=device,
    )
    # dump_cv_names may differ from the checkpoint's (observational): match the stored CV columns by name.
    _ckpt_compat = manifest.get("compatibility") or {}
    if "dump_cv_names" in _ckpt_compat or "aux_cv_names" in _ckpt_compat:
        _old_cv_names = stored_replica0_cv_names(
            composite_cv_names_for_bias(bias_cfg),
            tuple(_ckpt_compat.get("aux_cv_names") or ()),
            tuple(_ckpt_compat.get("dump_cv_names") or ()),
        )
        _new_cv_names = stored_replica0_cv_names(
            composite_cv_names_for_bias(bias_cfg), model.aux_names, method.dump_cvs,
        )
        _first = (initial_state.all_replica_samples or initial_state.replica0_samples or [None])[0]
        if _old_cv_names != _new_cv_names and _first is not None and len(_first.cv) == len(_old_cv_names):
            initial_state, _pad = align_run_state_cv_columns(
                initial_state, old_names=_old_cv_names, new_names=_new_cv_names,
            )
            logger.info(
                "Resume: stored CV columns %s -> %s (NaN before the resume for %s; dropped %s); "
                "%d samples re-laid, %d with another width left as is",
                _old_cv_names, _new_cv_names, _pad["added"], _pad["dropped"], _pad["samples"], _pad["skipped"],
            )
        elif _old_cv_names != _new_cv_names and _first is not None and len(_first.cv) != len(_new_cv_names):
            logger.warning(
                "Resume: stored samples have %d CV columns, neither the checkpoint's %s nor the current %s; not re-laid",
                len(_first.cv), _old_cv_names, _new_cv_names,
            )
    attach_pcn_controller(initial_state, pcn_prob=moves.pcn_prob, pcn_config=moves.pcn_config)
    validate_resume_target(
        completed_round=initial_state.completed_round,
        target_rounds=target_rounds,
    )
    if stacks.explore_biases is not None:
        explore_biases = [rep.explore_bias for rep in initial_state.replicas]
        auxiliary_biases_list = [rep.auxiliary_biases for rep in initial_state.replicas]
        stacks = replace(stacks, explore_biases=explore_biases, auxiliary_biases_list=auxiliary_biases_list)
        yaml_update_until = explore_params.get("update_until")
        if yaml_update_until is not None:
            apply_yaml_update_until_on_resume(
                explore_biases,
                update_until=int(yaml_update_until),
                completed_round=initial_state.completed_round,
            )
    if rng_snapshot is not None:
        restore_rng(rng_snapshot, control.driver_rng)
    resumed_from = gen_dir.name
    logger.info(
        "Resuming from %s at completed_round=%s (target=%s)",
        resumed_from,
        initial_state.completed_round,
        target_rounds,
    )
    study_block = request.study
    apply_deposit_weight_config(
        initial_state,
        deposit_weight_mode=method.deposit_weight_mode,
        local_explore=method.local_explore,
        replica_ladder=method.replica_ladder,
        fes_cfg=study_block.get("fes") if isinstance(study_block.get("fes"), dict) else {},
    )
    # Paths/biases now live on their target device, samples have been
    # unpacked, and caches/RNG have consumed the payload. Keeping it
    # here retains unused CPU paths and serialized sample dictionaries for
    # the entire resumed run (several GiB for mature checkpoints).
    del payload
    return ResumedRun(initial_state=initial_state, resumed_from=resumed_from, stacks=stacks)


def _freeze_rules(
    request: RunRequest,
    control: RunControl,
    resumed: ResumedRun,
) -> FreezeRules:
    """Stage 10: the freeze rules of the campaign; on resume, their status evaluated on the restored state."""
    campaign = request.campaign
    initial_state = resumed.initial_state
    explore_biases = resumed.stacks.explore_biases
    out = control.out
    occupancy_cfg = parse_occupancy_freeze_config(campaign)
    if occupancy_cfg is not None and initial_state is not None:
        resume_occ = sync_occupancy_freeze(
            r0_samples=initial_state.replica0_samples,
            all_samples=initial_state.all_replica_samples,
            explore_biases=explore_biases,
            completed_round=int(initial_state.completed_round),
            config=occupancy_cfg,
            output_dir=out,
        )
        logger.info(
            "Occupancy at resume round=%s r0=%.3f all_rung=%.3f frozen=%s",
            int(initial_state.completed_round),
            resume_occ.r0_occupancy,
            resume_occ.all_rung_occupancy,
            current_update_until(explore_biases) is not None,
        )
    convergence_cfg = parse_opes_convergence_freeze_config(campaign)
    if convergence_cfg is not None and initial_state is not None:
        resume_conv = sync_opes_convergence_freeze(
            explore_biases=explore_biases,
            completed_round=int(initial_state.completed_round),
            config=convergence_cfg,
            output_dir=out,
        )
        logger.info(
            "OPES convergence at resume round=%s zed=%s rct=%s frozen=%s",
            int(initial_state.completed_round),
            None if resume_conv.sample is None else f"{resume_conv.sample.zed:.3e}",
            None if resume_conv.sample is None else f"{resume_conv.sample.rct:.3f}",
            resume_conv.frozen,
        )
    return FreezeRules(occupancy_cfg=occupancy_cfg, convergence_cfg=convergence_cfg)


def _round_settings(
    request: RunRequest,
    moves: MoveSettings,
    method: MethodSettings,
    control: RunControl,
    model: ModelContext,
    plan: RunPlan,
    resumed: ResumedRun,
    *,
    n_walkers: int,
) -> RoundPlan:
    """Stage 11: the arguments of the round loop and the round schedule; removed study keys refused."""
    replica_cfg = request.replica_cfg
    stacks = resumed.stacks
    initial_state = resumed.initial_state
    dump_settings = control.dump_settings
    out = control.out
    target_rounds = control.target_rounds
    additional_rounds = max(0, target_rounds - (initial_state.completed_round if initial_state else 0))

    study_block = request.campaign.get("study") or {}

    schedule = validate_round_schedule(
        study_block,
        replica_cfg,
        n_walkers=n_walkers,
        auxiliary_biases_list=stacks.auxiliary_biases_list,
        explore_biases=stacks.explore_biases,
    )
    move_schedule = schedule.move_schedule
    exchange_prob = schedule.exchange_prob
    deposit_timing = schedule.deposit_timing
    settings = RoundSettings(
        exchange_interval=replica_cfg.exchange_interval,
        explore_bias=stacks.explore_bias,
        shared_explore=stacks.shared_explore if stacks.explore_biases is not None else False,
        leading_ndim=model.leading_ndim,
        aux_cv_names=tuple(model.aux_names),
        collect_replica0_interval=int(plan.collect_replica0_interval),
        structure_dump=StructureDumpRuntime(
            settings=replace(
                dump_settings,
                formats=(
                    dump_settings.formats
                    if plan.dump_topology is not None
                    else tuple(fmt for fmt in dump_settings.formats if fmt != "mmcif")
                ),
            ),
            checkpoint_root=out / "checkpoints",
            topology=plan.dump_topology,
            n_struct=plan.dump_n_struct,
        ),
        reshuffle_prob=float(moves.reshuffle_prob),
        pcn_prob=float(moves.pcn_prob),
        pcn_config=moves.pcn_config,
        shoot_min_frac=float(moves.shoot_min_frac),
        shoot_index_config=moves.shoot_index_config,
        n_walkers_per_replica=int(n_walkers) if int(n_walkers) > 1 else 1,
        score_tempering=bool(method.score_tempering),
        tempering_mode=method.tempering_mode,
        terminal_reshoot_dgamma=schedule.terminal_reshoot_dgamma,
        move_schedule=move_schedule,
        exchange_prob=exchange_prob,
        deposit_timing=deposit_timing,
    )
    runner_args: dict[str, Any] = dict(
        kernel=model.kernel,
        cv_fn=model.cv_fn,
        replica_configs=request.slot_configs,
        n_rounds=additional_rounds,
        rng=control.driver_rng,
        explore_biases=stacks.explore_biases,
        auxiliary_biases_list=stacks.auxiliary_biases_list,
        noise_tempering=bool(method.noise_tempering),
        slot_groups=request.slot_groups,
    )
    if move_schedule == "mixture":
        local_frac = 1.0 - exchange_prob
        exchange_frac = exchange_prob
    else:
        local_frac = 1.0
        exchange_frac = 0.0
    logger.info(
        "Round schedule: move_schedule=%s exchange_prob=%s deposit_timing=%s "
        "local_move_fraction=%.3f exchange_fraction=%.3f",
        move_schedule,
        exchange_prob,
        deposit_timing,
        local_frac,
        exchange_frac,
    )

    shoot_mode = study_block.get("shoot_mode")
    if shoot_mode is not None and str(shoot_mode).strip().lower() not in ("", "single"):
        raise ValueError(
            "Particle Gibbs shooting has been removed; "
            f"got study.shoot_mode={shoot_mode!r}",
        )
    retired_pg = ("n_particles", "pg_ess_threshold", "pg_ancestor_sampling")
    present = [key for key in retired_pg if study_block.get(key) is not None]
    if present:
        raise ValueError(
            "Particle Gibbs shooting has been removed; drop "
            + ", ".join(f"study.{k}" for k in present),
        )

    if int(study_block.get("sparse_confidence_interval", 0) or 0) > 0:
        raise ValueError(
            "study.sparse_confidence_interval is not supported: this release does not include the confidence "
            "rescoring of collected structures; remove the key"
        )
    return RoundPlan(settings=settings, runner_args=runner_args, additional_rounds=additional_rounds)


def _fresh_state(
    request: RunRequest,
    moves: MoveSettings,
    method: MethodSettings,
    model: ModelContext,
    stacks: BiasStacks,
    rounds: RoundPlan,
    *,
    fes_cfg: Any,
) -> Any:
    """Initial paths of every slot, with the shooting move's controller and the deposit-weight settings."""
    state = init_run_state(
        model.kernel,
        model.cv_fn,
        request.slot_configs,
        explore_bias=stacks.explore_bias,
        explore_biases=stacks.explore_biases,
        auxiliary_biases_list=stacks.auxiliary_biases_list,
        shared_explore=stacks.shared_explore,
        score_tempering=method.score_tempering,
        noise_tempering=method.noise_tempering,
        slot_groups=request.slot_groups,
        move_schedule=rounds.settings.move_schedule,
        exchange_prob=rounds.settings.exchange_prob,
        deposit_timing=rounds.settings.deposit_timing,
    )
    attach_pcn_controller(state, pcn_prob=moves.pcn_prob, pcn_config=moves.pcn_config)
    apply_deposit_weight_config(
        state,
        deposit_weight_mode=method.deposit_weight_mode,
        local_explore=method.local_explore,
        replica_ladder=method.replica_ladder,
        fes_cfg=fes_cfg if isinstance(fes_cfg, dict) else {},
    )
    return state


def _attach_hooks(
    request: RunRequest,
    moves: MoveSettings,
    method: MethodSettings,
    control: RunControl,
    model: ModelContext,
    checkpoints: CheckpointSetup,
    resumed: ResumedRun,
    freeze: FreezeRules,
    rounds: RoundPlan,
    *,
    rank: int,
    world_size: int,
) -> HookChain:
    """Stage 12: checkpoint hooks with their products and generation 0, then the freeze and MBAR-live hooks.

    A fresh run with checkpoints writes generation 0 here, from the initial paths; a fresh run whose replicas share
    one explore bias gets its initial paths here too.
    """
    campaign = request.campaign
    bias_cfg = request.bias_cfg
    stacks = resumed.stacks
    explore_biases = stacks.explore_biases
    ckpt_settings = control.ckpt_settings
    target_rounds = control.target_rounds
    out = control.out
    checkpoint_manager = checkpoints.manager
    initial_state = resumed.initial_state
    hooks: Any | None = None
    checkpoint_hooks: CheckpointRoundHooks | None = None
    if checkpoint_manager is not None and ckpt_settings.enabled:
        runtime = CheckpointRuntime(
            driver_rng=control.driver_rng,
            rank=int(rank),
            world_size=int(world_size),
            master_seed=control.master_seed,
            rank_seed=control.rank_seed,
            target_rounds=target_rounds,
            exact_runtime=ckpt_settings.exact,
        )
        interval = (
            ckpt_settings.interval_rounds
            if ckpt_settings.interval_rounds > 0
            else max(1, target_rounds)
        )
        # Match cv_fn column order: bias (+ wall-only CVs) then dump extras then aux.
        stored_cv_names_live = stored_replica0_cv_names(
            composite_cv_names_for_bias(bias_cfg),
            model.aux_names,
            dump_cvs=method.dump_cvs,
        )
        fes_cfg_live = (campaign.get("study") or {}).get("fes") or {}
        bias_epoch_stride = int(fes_cfg_live.get("bias_epoch_stride", 0) or 0)

        on_checkpoint = CheckpointProducts(
            out=out,
            campaign_yaml_path=control.campaign_yaml_path,
            ckpt_settings=ckpt_settings,
            bias_cfg=bias_cfg,
            replica_cfg=request.replica_cfg,
            explore_params=method.explore_params,
            explore_biases=explore_biases,
            occupancy_cfg=freeze.occupancy_cfg,
            convergence_cfg=freeze.convergence_cfg,
            dump_cvs=method.dump_cvs,
            stored_cv_names=stored_cv_names_live,
            fes_cfg=fes_cfg_live,
            bias_epoch_stride=bias_epoch_stride,
            path_tempering=method.path_tempering,
            tempering_mode=method.tempering_mode,
            replica_ladder=method.replica_ladder,
        )
        checkpoint_hooks = CheckpointRoundHooks(
            checkpoint_manager,
            runtime,
            interval_rounds=interval,
            target_rounds=target_rounds,
            on_checkpoint=on_checkpoint,
        )
        hooks = checkpoint_hooks

        if not checkpoints.do_resume:
            fresh_state = _fresh_state(request, moves, method, model, stacks, rounds, fes_cfg=fes_cfg_live)
            gen0 = checkpoint_manager.save_generation(
                fresh_state,
                CheckpointRuntime(
                    driver_rng=control.driver_rng,
                    rank=int(rank),
                    world_size=int(world_size),
                    master_seed=control.master_seed,
                    rank_seed=control.rank_seed,
                    target_rounds=target_rounds,
                    exact_runtime=ckpt_settings.exact,
                ),
            )
            if method.dump_cvs:
                on_checkpoint(gen0, fresh_state)
            initial_state = fresh_state

    if freeze.occupancy_cfg is not None:
        hooks = OccupancyFreezeHooks(
            freeze.occupancy_cfg,
            explore_biases,
            out,
            inner=hooks,
        )
    if freeze.convergence_cfg is not None:
        hooks = OpesConvergenceFreezeHooks(
            freeze.convergence_cfg,
            explore_biases,
            out,
            inner=hooks,
        )

    study_block = request.campaign.get("study") or {}
    fes_cfg_run = study_block.get("fes") or {}
    effective_deposit_mode = resolve_deposit_weight_mode(
        method.deposit_weight_mode,
        local_explore=method.local_explore,
    )
    if (
        effective_deposit_mode == "mbar_live"
        and stacks.shared_explore
        and not method.local_explore
        and not isinstance(hooks, MbarLiveRefreshHooks)
    ):
        default_refresh = 2000
        if checkpoint_manager is not None and ckpt_settings.enabled:
            default_refresh = (
                ckpt_settings.interval_rounds
                if ckpt_settings.interval_rounds > 0
                else max(1, target_rounds)
            )
        refresh_interval = int(
            fes_cfg_run.get("mbar_live_refresh_interval", default_refresh)
            if isinstance(fes_cfg_run, dict)
            else default_refresh
        )
        hooks = MbarLiveRefreshHooks(
            ladder=method.replica_ladder,
            refresh_interval=max(1, refresh_interval),
            burnin_fraction=float(
                fes_cfg_run.get("burnin_fraction", 0.1)
                if isinstance(fes_cfg_run, dict)
                else 0.1
            ),
            inner=hooks,
        )
        logger.info(
            "MBAR-live deposit refresh every %d MC rounds (fallback path_weight until ready)",
            max(1, refresh_interval),
        )

    if stacks.shared_explore and initial_state is None:
        initial_state = _fresh_state(request, moves, method, model, stacks, rounds, fes_cfg=fes_cfg_run)
    return HookChain(hooks=hooks, checkpoint_hooks=checkpoint_hooks, initial_state=initial_state)


def _run_rounds(rounds: RoundPlan, chain: HookChain) -> Any:
    """Stage 13: the round loop; the last checkpoint save is waited for before anything else is written."""
    hooks = chain.checkpoint_hooks
    runner_ok = False
    try:
        result = run_replica_exchange(
            settings=rounds.settings,
            initial_state=chain.initial_state,
            hooks=chain.hooks,
            **rounds.runner_args,
        )
        runner_ok = True
    finally:
        # The final generation may still be saving on the async checkpoint
        # thread; the end-of-run export below must not run beside it. Its
        # failure (or an exit request honoured after the save, as the
        # blocking hook would) is raised only when the runner itself
        # succeeded, so it never replaces the runner's own exception.
        if isinstance(hooks, CheckpointRoundHooks):
            try:
                hooks.close()
            except BaseException:
                if runner_ok:
                    raise
                logger.exception("final checkpoint save failed after the runner failed")
    return result


def _write_final_products(
    result: Any,
    request: RunRequest,
    method: MethodSettings,
    control: RunControl,
    model: ModelContext,
    plan: RunPlan,
    checkpoints: CheckpointSetup,
    resumed: ResumedRun,
) -> dict[str, Any]:
    """Stage 14: terminal ensemble, landscapes, CV dumps, ``compute_cost.json`` and the run summary."""
    campaign = request.campaign
    replica_cfg = request.replica_cfg
    bias_cfg = request.bias_cfg
    out = control.out
    target_rounds = control.target_rounds
    explore_params = method.explore_params
    dump_cvs = method.dump_cvs
    tempering_mode = method.tempering_mode
    path_tempering = method.path_tempering
    try:
        from tps_cofolding.io.terminals import export_terminals_from_state

        # The runner already holds the complete terminal history. Reloading the
        # checkpoint here duplicates several GB while that live state remains.
        export_terminals_from_state(
            result,
            checkpoint_dir=out / "checkpoints",
            generation=(out / "checkpoints" / "LATEST").read_text().strip(),
            output_dir=out,
            campaign_yaml=control.campaign_yaml_path,
            kbt0=float(bias_cfg.kbt),
            tempering_mode=tempering_mode,
            partial=False,
            compress=True,
        )
    except Exception as exc:  # noqa: BLE001 — run summary still written
        logger.warning("terminal ensemble export failed: %s", exc)

    fes_summary: dict[str, Any] | None = None
    fes_failure: str | None = None
    cv_dump_summary: dict[str, Any] | None = None
    all_cv_dump_summary: dict[str, Any] | None = None
    fes_samples = (
        result.all_replica_samples
        if path_tempering and result.all_replica_samples
        else result.replica0_samples
    )
    if fes_samples:
        study = campaign.get("study") or {}
        fes_cfg = study.get("fes") or {}
        reweight_cv = str(fes_cfg.get("reweight_cv", "phi"))
        stored_cv_names = stored_replica0_cv_names(
            composite_cv_names_for_bias(bias_cfg),
            model.aux_names,
            dump_cvs=dump_cvs,
        )
        sample_cv_len = len(fes_samples[0].cv)
        cv_index = _resolve_reweight_cv_index(
            reweight_cv,
            stored_cv_names=stored_cv_names,
            sample_cv_len=sample_cv_len,
        )
        sigma = resolve_numeric_bias_sigma(
            explore_params.get("sigma", 0.2),
            cv_index=cv_index,
            fallback=_fes_sigma_fallback(fes_cfg if isinstance(fes_cfg, dict) else {}),
        )
        try:
            estimator_summaries = _write_pooled_fes_estimators(
                fes_samples,
                out_dir=out,
                fes_cfg=fes_cfg if isinstance(fes_cfg, dict) else {},
                cv_index=cv_index,
                kbt=float(bias_cfg.kbt),
                sigma=sigma,
                tempering_mode=tempering_mode,
                replica_ladder=method.replica_ladder,
                run_root=out,
                bias_sharing=replica_cfg.bias_sharing,
                **_composite_fes_kwargs(result),
            )
            fes_summary = estimator_summaries.get("per_replica") or next(
                (v for v in estimator_summaries.values() if v is not None),
                None,
            )
            if fes_summary is not None:
                logger.info(
                    "%s reweighted landscape: n_samples=%s ess=%.2f ess/n_r0=%.3f cv_index=%s",
                    f"All-replica {tempering_mode}" if path_tempering else "Replica-0",
                    fes_summary.get("n_samples"),
                    fes_summary.get("effective_sample_size", 0.0),
                    float(fes_summary.get("ess_over_n_replica0", float("nan"))),
                    cv_index,
                )
        except Exception as exc:
            # Deliberately non-fatal: the sampling is already checkpointed and
            # every estimator here can be rebuilt post hoc from the CV dump.
            # But a lone warning is invisible in a 10,000-round log, so the
            # reason goes into the summary where the artifact checker sees it.
            fes_failure = f"{type(exc).__name__}: {exc}"
            logger.warning("Landscape reweighting failed: %s", exc)

        if dump_cvs:
            dump_payload = try_write_replica0_cv_dump(
                result.replica0_samples if result.replica0_samples else fes_samples,
                out_json=out / "replica0_cv_dump.json",
                out_png=out / "replica0_cv_dump.png",
                dump_cvs=dump_cvs,
                stored_cv_names=stored_cv_names,
                fes_cfg=fes_cfg if isinstance(fes_cfg, dict) else {},
                bias_sigma=explore_params.get("sigma", 0.2),
            )
            if dump_payload is not None:
                cv_dump_summary = {
                    "n_samples": dump_payload.get("n_samples"),
                    "effective_sample_size": dump_payload.get("effective_sample_size"),
                    "dump_cvs": dump_payload.get("dump_cvs"),
                }
            all_dump_payload = try_write_all_replicas_cv_dump(
                result.all_replica_samples,
                out_json=out / "all_replicas_cv_dump.json",
                dump_cvs=dump_cvs,
                stored_cv_names=stored_cv_names,
                fes_cfg=fes_cfg if isinstance(fes_cfg, dict) else {},
                bias_sigma=explore_params.get("sigma", 0.2),
                tempering_mode=tempering_mode,
                kbt0=float(bias_cfg.kbt),
                replica_ladder=method.replica_ladder,
                bias_sharing=replica_cfg.bias_sharing,
            )
            if all_dump_payload is not None:
                all_cv_dump_summary = {
                    "n_replicas": all_dump_payload.get("n_replicas"),
                    "n_samples_pooled": all_dump_payload.get("n_samples_pooled"),
                    "per_replica_n_samples": all_dump_payload.get("per_replica_n_samples"),
                    "dump_cvs": all_dump_payload.get("dump_cvs"),
                }

    progress = result.progress
    summary = {
        "n_replicas": len(replica_cfg.replicas),
        "n_rounds": target_rounds,
        "completed_round": target_rounds,
        "exchange_interval": replica_cfg.exchange_interval,
        "n_replica0_terminals": len(result.replica0_terminals),
        "n_replica0_samples": len(result.replica0_samples),
        "n_all_replica_samples": len(result.all_replica_samples),
        "seed": control.master_seed,
        "tempering": plan.tempering_settings,
        "rank_seed": control.rank_seed,
        "resumed_from": resumed.resumed_from,
        "compatibility_fingerprint": checkpoints.compatibility.fingerprint(),
        "checkpoint_enabled": control.ckpt_settings.enabled,
    }
    if progress is not None:
        summary["progress"] = {
            "n_shoot": progress.n_shoot,
            "n_shoot_accepted": progress.n_shoot_accepted,
            "n_exchange": progress.n_exchange,
            "n_exchange_accepted": progress.n_exchange_accepted,
        }
    else:
        summary["n_stats"] = len(result.stats)
        summary["n_exchanges"] = sum(1 for s in result.stats if s.get("move") == "exchange")
        summary["n_exchange_accepted"] = sum(
            1 for s in result.stats if s.get("move") == "exchange" and s.get("accepted")
        )
    if fes_summary is not None:
        summary["replica0_fes"] = {
            "n_samples": fes_summary.get("n_samples"),
            "effective_sample_size": fes_summary.get("effective_sample_size"),
            "cv_index": fes_summary.get("cv_index"),
        }
    if fes_failure is not None:
        summary["fes_failure"] = fes_failure
    if cv_dump_summary is not None:
        summary["replica0_cv_dump"] = cv_dump_summary
    if all_cv_dump_summary is not None:
        summary["all_replicas_cv_dump"] = all_cv_dump_summary
    from tps_cofolding.io.compute_cost import snapshot_nfe, write_compute_cost_json

    sampler_method = (
        "tps_opes_pt" if len(replica_cfg.replicas) > 1 else "tps_opes"
    )
    cost = snapshot_nfe(
        method=sampler_method,
        n_samples=len(result.replica0_samples),
        n_mc_rounds=int(target_rounds),
        n_replicas=len(replica_cfg.replicas),
    )
    write_compute_cost_json(out / "compute_cost.json", cost)
    summary["compute_cost"] = cost.to_dict()
    summary_path = out / "oneopes_summary.json"
    atomic_write_json(summary_path, summary)
    logger.info("Run complete: %s", summary)
    return summary


@_in_campaign_files
def run_study(
    campaign: dict[str, Any],
    *,
    kernel: Any | None = None,
    cv_fn: Any | None = None,
    n_rounds: int = 10,
    output_dir: str | Path | None = None,
    device: str = "cpu",
    yaml_path: Path | str | None = None,
    n_sde_steps: int | None = None,
    integrator: str = "heun",
    n_walkers: int = 1,
    mpi_comm: Any | None = None,
    collect_replica0_interval: int | None = None,
    seed: int | None = None,
    checkpoint_interval: int | None = None,
    checkpoint_keep_last: int | None = None,
    structure_dump_interval: int | None = None,
    resume: str | None = None,
    resume_from: str | Path | None = None,
    reshuffle_prob: float | None = None,
    rank: int = 0,
    world_size: int = 1,
    model_id: str | None = None,
    root: str | Path | None = None,
) -> dict[str, Any]:
    """Run the replica exchange of a parsed campaign YAML.

    Relative paths in ``campaign`` are looked for under ``root`` (when given), the working directory and the
    folder of ``yaml_path``, in this order (:mod:`tps_cofolding.campaign.files`); a relative ``output_dir`` is
    written under ``root``, else under the working directory. The run is the stages below, in this order; each
    takes and returns the dataclasses above.
    """
    request = _read_request(campaign, model_id=model_id, n_walkers=n_walkers)
    moves = _read_move_settings(request, reshuffle_prob=reshuffle_prob)
    method = _resolve_method(request, integrator=integrator, n_walkers=n_walkers)
    control = _resolve_run_control(
        request,
        n_rounds=n_rounds,
        output_dir=output_dir,
        yaml_path=yaml_path,
        structure_dump_interval=structure_dump_interval,
        resume=resume,
        resume_from=resume_from,
        checkpoint_interval=checkpoint_interval,
        checkpoint_keep_last=checkpoint_keep_last,
        seed=seed,
        rank=rank,
        world_size=world_size,
    )
    model = _build_model(
        request, method, control,
        kernel=kernel, cv_fn=cv_fn, model_id=model_id, yaml_path=yaml_path, device=device,
        n_sde_steps=n_sde_steps, n_walkers=n_walkers,
    )
    stacks = _build_bias_stacks(request, method, model, control, device=device, mpi_comm=mpi_comm, n_walkers=n_walkers)
    plan = _plan_run(request, moves, method, control, model, collect_replica0_interval=collect_replica0_interval)
    checkpoints = _open_checkpoints(
        request, moves, method, control, model, stacks, plan, n_walkers=n_walkers, rank=rank, world_size=world_size,
    )
    resumed = _resume(request, moves, method, control, model, stacks, checkpoints, device=device, rank=rank)
    freeze = _freeze_rules(request, control, resumed)
    rounds = _round_settings(request, moves, method, control, model, plan, resumed, n_walkers=n_walkers)
    chain = _attach_hooks(
        request, moves, method, control, model, checkpoints, resumed, freeze, rounds, rank=rank, world_size=world_size,
    )
    result = _run_rounds(rounds, chain)
    return _write_final_products(result, request, method, control, model, plan, checkpoints, resumed)


run_oneopes_study = run_study  # old name, kept for the tests


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the replica exchange of a campaign")
    parser.add_argument("--yaml", required=True, type=Path, help="Campaign YAML path")
    parser.add_argument("--output", "-o", type=Path, default=Path("outputs/oneopes"))
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help=(
            "Folder that relative paths (the campaign, the files it names, the output) are taken against first; "
            "without it they are looked for in the working directory, then beside the campaign file"
        ),
    )
    parser.add_argument("--n-rounds", type=int, default=10)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--n-sde-steps", type=int, default=None)
    parser.add_argument(
        "--integrator",
        default=DEFAULT_INTEGRATOR,
        help="Fallback only; rollout.integrator in the campaign YAML wins.",
    )
    parser.add_argument("--n-walkers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=None, help="Master RNG seed (YAML default if omitted)")
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=None,
        help="Checkpoint every N completed outer rounds (YAML default if omitted)",
    )
    parser.add_argument(
        "--checkpoint-keep-last",
        type=int,
        default=None,
        help="Retain this many valid checkpoint generations (YAML default if omitted)",
    )
    parser.add_argument(
        "--structure-dump-interval",
        type=int,
        default=None,
        help=(
            "Write an all-walker structure snapshot every N completed outer "
            "rounds (study.structure_dump.interval_rounds if omitted). Lower it "
            "for short runs, which would otherwise finish before the campaign's "
            "cadence fires. Snapshots live outside the checkpoint generations "
            "and are never pruned by keep_last, so a small interval on a long "
            "run accumulates one directory per snapshot."
        ),
    )
    parser.add_argument(
        "--resume",
        choices=("auto", "required", "never"),
        default=None,
        help="Resume policy: auto | required | never",
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Explicit checkpoint generation directory to resume from",
    )
    parser.add_argument(
        "--collect-replica0-interval",
        type=int,
        default=None,
        help="Record replica-0 samples every N MC steps (default: 1 if n_rounds<=10k else n_rounds//1000)",
    )
    parser.add_argument(
        "--reshuffle-prob",
        type=float,
        default=None,
        help="TPS reshuffle probability (overrides study.reshuffle_prob; default 0)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate campaign YAML and print replica layout without running TPS",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=None,
        help=(
            "Model id; this release has one, boltz2 (the default)."
        ),
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO)

    reject_multi_process_environment(os.environ)

    args.yaml = campaign_files.existing_path(args.yaml, key="the campaign file (--yaml)", root=args.root)
    if args.resume_from is not None:
        args.resume_from = campaign_files.existing_path(
            args.resume_from, key="--resume-from", root=args.root, campaign_file=args.yaml,
        )
    campaign = load_campaign_yaml(args.yaml)
    # Refuse a campaign that asks for the removed coordinate steering before
    # the dry-run layout, so the Slurm validate-and-exit path catches it.
    reject_removed_steer_study_keys(campaign.get("study"))
    reject_removed_feature_keys(campaign)
    # Inject CLI overrides into study before dry-run layout / kernel build.
    study_preview = dict(campaign.get("study") or {})
    if args.model_id is not None:
        study_preview["model_id"] = str(args.model_id)
    if study_preview != dict(campaign.get("study") or {}):
        campaign = dict(campaign)
        campaign["study"] = study_preview
    replica_cfg = replica_configs_from_campaign(campaign)
    bias_cfg = resolve_bias_config_from_campaign(campaign)

    layout = {
        "n_replicas": len(replica_cfg.replicas),
        "exchange_interval": replica_cfg.exchange_interval,
        "explore_cvs": list(bias_cfg.cvs),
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
            for r in replica_cfg.replicas
        ],
        "mode": replica_cfg.mode,
        "preset": replica_cfg.preset,
        "integrator": (campaign.get("rollout") or {}).get("integrator"),
    }
    if _is_mw_mode(replica_cfg):
        layout["n_slots"] = replica_cfg.n_slots
        layout["mw_layout"] = list(mw_group_sizes(replica_cfg.replicas))
        layout["mw_bias_sharing"] = replica_cfg.bias_sharing
        layout["mw_summary"] = mw_layout_summary(replica_cfg)
    print(json.dumps(layout, indent=2))

    if args.dry_run:
        return 0

    run_study(
        campaign,
        n_rounds=args.n_rounds,
        output_dir=args.output,
        device=args.device,
        yaml_path=args.yaml,
        n_sde_steps=args.n_sde_steps,
        integrator=args.integrator,
        n_walkers=args.n_walkers,
        collect_replica0_interval=args.collect_replica0_interval,
        seed=args.seed,
        checkpoint_interval=args.checkpoint_interval,
        checkpoint_keep_last=args.checkpoint_keep_last,
        structure_dump_interval=args.structure_dump_interval,
        resume=args.resume,
        resume_from=args.resume_from,
        reshuffle_prob=args.reshuffle_prob,
        model_id=args.model_id,
        root=args.root,
    )
    return 0

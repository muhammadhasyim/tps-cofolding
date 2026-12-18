"""Campaign Runner: stateful lifecycle orchestration for a parsed CampaignConfig.

Follows a linear table-of-contents runner layout:
1. Parse and validate YAML once at the boundary (:class:`CampaignConfig`).
2. Initialize output paths, deterministic RNGs, model kernel, CVs, and bias stacks.
3. Open checkpoints, restore state on resume, and assemble round hooks + dumper.
4. Execute the replica-exchange TPS round loop (SI Alg. S4 / Alg. S6).
5. Delegate final product exports to :class:`RunDumper`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import logging
import os
from pathlib import Path
import random
from typing import Any, Callable

from tps_cofolding.backends.boltz2.build_kernel import build_live_kernel_for_backend
from tps_cofolding.campaign import files as campaign_files
from tps_cofolding.campaign.bias_stacks import (
    CampaignBiasStacks,
    apply_yaml_update_until_on_resume,
    build_campaign_bias_stacks,
    expected_exchange_interval,
    validate_exchange_cadence,
)
from tps_cofolding.campaign.cli import run_cli
from tps_cofolding.campaign.compatibility import (
    _build_compatibility_spec,
    _sucos_bias_bundle_sha256,
    _xtal_bias_reference_sha256,
)
from tps_cofolding.campaign.config import CLIStudyOverrides, CampaignConfig
from tps_cofolding.campaign.cpu_budget import _warn_cpu_oversubscription
from tps_cofolding.campaign.cvs import build_extended_study_cv_fn, build_study_cv_fn_with_context
from tps_cofolding.campaign.dumper import (
    CheckpointProducts,
    RunDumper,
    _checkpoint_terminal_export,
    _maybe_write_bias_epoch,
)
from tps_cofolding.campaign.hooks import HookChain, build_freeze_rules, build_round_hooks
from tps_cofolding.campaign.schema import (
    _in_campaign_files,
    _resolve_master_seed,
    _resolve_resume_mode,
    _resolve_structure_dump_topology,
    _resolve_yaml_path,
    mw_layout_summary,
    validate_round_schedule,
)
from tps_cofolding.diffusion.seeds import seed_rank
from tps_cofolding.enhanced.from_campaign import composite_cv_names_for_bias
from tps_cofolding.enhanced.opes.live_heights import apply_deposit_weight_config
from tps_cofolding.io.checkpoint.compatibility import CheckpointError, validate_resume_target
from tps_cofolding.io.checkpoint.hooks import CheckpointRoundHooks
from tps_cofolding.io.checkpoint.manager import CheckpointManager
from tps_cofolding.io.checkpoint.restore import (
    align_run_state_cv_columns,
    restore_run_state_from_checkpoint,
)
from tps_cofolding.io.checkpoint.rng_state import configure_exact_runtime, restore_rng
from tps_cofolding.io.cv_dump import stored_replica0_cv_names, validate_dump_cvs_known
from tps_cofolding.io.structures import StructureDumpRuntime
from tps_cofolding.tps.runner import init_run_state, run_replica_exchange
from tps_cofolding.tps.shooting import attach_pcn_controller
from tps_cofolding.tps.state import RoundSettings

logger = logging.getLogger(__name__)

__all__ = [
    "CampaignRunner",
    "CheckpointProducts",
    "RunnerOptions",
    "_checkpoint_terminal_export",
    "_maybe_write_bias_epoch",
    "main",
    "run_oneopes_study",
    "run_replica_exchange",
    "run_study",
]


def _ctx_val(ctx: dict[str, Any] | None, key: str, convert: Callable[[Any], Any]) -> Any:
    if ctx and ctx.get(key) is not None:
        return convert(ctx[key])
    return None


@dataclass(frozen=True)
class RunnerOptions:
    """Runtime execution arguments passed alongside a :class:`CampaignConfig`."""

    kernel: Any | None = None
    cv_fn: Any | None = None
    n_rounds: int = 10
    output_dir: str | Path | None = None
    device: str = "cpu"
    yaml_path: Path | str | None = None
    n_sde_steps: int | None = None
    n_walkers: int = 1
    mpi_comm: Any | None = None
    resume_from: str | Path | None = None
    rank: int = 0
    world_size: int = 1


class CampaignRunner:
    """Stateful lifecycle runner for a parsed :class:`CampaignConfig` (SI Alg. S4 / Alg. S6)."""

    def __init__(self, cfg: CampaignConfig, *, options: RunnerOptions) -> None:
        self.cfg = cfg
        self.opts = options
        self.init_environment()
        self.init_model_and_cvs()
        self.init_bias_stacks()
        self.init_plan_and_checkpoints()
        self.init_state_and_hooks()

    def init_environment(self) -> None:
        """Create output directory, configure deterministic RNGs, and resolve resume policy."""
        cfg, opts = self.cfg, self.opts
        if cfg.method.mw_mode:
            logger.info("%s", mw_layout_summary(cfg.replicas))
        _warn_cpu_oversubscription(len(cfg.method.slot_configs), int(opts.n_walkers))

        self.out = campaign_files.output_path(
            opts.output_dir if opts.output_dir is not None else "outputs/oneopes",
        )
        self.out.mkdir(parents=True, exist_ok=True)
        self.campaign_yaml_path = _resolve_yaml_path(
            cfg.as_raw_dict(),
            Path(opts.yaml_path) if opts.yaml_path else None,
        )
        self.target_rounds = int(opts.n_rounds)
        if cfg.study.checkpoint.exact:
            configure_exact_runtime(strict=True)
        self.master_seed = _resolve_master_seed(cfg.as_raw_dict(), cli_seed=cfg.study.seed)
        os.environ["TPS_MASTER_SEED"] = str(self.master_seed)
        if int(opts.world_size) > 1:
            os.environ.setdefault("TPS_DETERMINISTIC_ROW_RNG", "1")
        self.rank_seed = seed_rank(self.master_seed, opts.rank)
        self.driver_rng = random.Random(self.rank_seed)
        self.do_resume, self.resume_path = _resolve_resume_mode(
            cfg.study.checkpoint,
            self.out,
            resume_from=Path(opts.resume_from) if opts.resume_from is not None else None,
        )

    def init_model_and_cvs(self) -> None:
        """Build or attach the forward diffusion kernel and collective-variable evaluator."""
        cfg, opts = self.cfg, self.opts
        raw_campaign = cfg.as_raw_dict()
        kernel, cv_fn = opts.kernel, opts.cv_fn
        self.kernel_context: dict[str, Any] | None = None
        aux_cvs = cfg.method.aux_cvs
        dump_cvs = cfg.study.fes.dump_cvs

        if kernel is None and cv_fn is None:
            from tps_cofolding.backends.registry import get_model

            if get_model(cfg.study.model_id).backend == "toy":
                from tps_cofolding.backends.toy import build_double_well

                toy = build_double_well(raw_campaign, n_steps=opts.n_sde_steps)
                kernel, cv_fn = toy.kernel, toy.cv_fn

        if kernel is None or cv_fn is None:
            from tps_cofolding.backends.registry import get_model

            backend_name = get_model(cfg.study.model_id).backend
            kernel, self.kernel_context = build_live_kernel_for_backend(
                raw_campaign,
                yaml_path=self.campaign_yaml_path,
                device=opts.device,
                backend=backend_name,
                n_sde_steps=opts.n_sde_steps,
                multiplicity=max(1, int(opts.n_walkers)),
                seed=self.rank_seed,
                score_tempering=bool(cfg.method.needs_mean_shift_kernel),
                model_id=cfg.study.model_id,
            )
            if cv_fn is None:
                if aux_cvs or dump_cvs:
                    cv_fn, leading_ndim, aux_names = build_extended_study_cv_fn(
                        raw_campaign,
                        cfg.bias,
                        aux_cvs=aux_cvs,
                        dump_cvs=dump_cvs,
                        kernel_context=self.kernel_context,
                    )
                else:
                    cv_fn = build_study_cv_fn_with_context(
                        raw_campaign,
                        cfg.bias,
                        kernel_context=self.kernel_context,
                    )
                    leading_ndim, aux_names = len(cfg.bias.cvs), aux_cvs
            else:
                leading_ndim, aux_names = len(cfg.bias.cvs), aux_cvs
        else:
            leading_ndim, aux_names = len(cfg.bias.cvs), aux_cvs

        from tps_cofolding.io.compute_cost import reset_nfe_counter

        reset_nfe_counter()
        if dump_cvs:
            validate_dump_cvs_known(
                dump_cvs,
                bias_cvs=cfg.bias.cvs,
                aux_names=aux_names,
                benchmark=cfg.system.benchmark.strip().lower(),
            )
        self.kernel = kernel
        self.cv_fn = cv_fn
        self.leading_ndim = int(leading_ndim)
        self.aux_names = tuple(aux_names)

    def init_bias_stacks(self) -> None:
        """Construct per-slot explore and auxiliary bias stacks."""
        self.stacks: CampaignBiasStacks = build_campaign_bias_stacks(
            self.cfg,
            aux_names=self.aux_names,
            device=self.opts.device,
            work_dir=self.out,
            mpi_comm=self.opts.mpi_comm,
            n_walkers=self.opts.n_walkers,
        )

    def init_plan_and_checkpoints(self) -> None:
        """Validate cadence and structure-dump topology, build compatibility spec, and open checkpoints."""
        cfg, opts = self.cfg, self.opts
        free_cadence = cfg.method.score_tempering or cfg.method.mw_mode
        if not free_cadence:
            validate_exchange_cadence(
                leading_pace=cfg.bias.pace,
                exchange_interval=cfg.replicas.exchange_interval,
            )
        logger.info(
            "Exchange cadence: leading_pace=%s exchange_interval=%s (expected %s) "
            "reshuffle_prob=%s pcn_prob=%s shoot_min_frac=%s shoot_index_mode=%s",
            cfg.bias.pace,
            cfg.replicas.exchange_interval,
            expected_exchange_interval(cfg.bias.pace) if not free_cadence else f"n/a ({cfg.replicas.mode})",
            cfg.study.reshuffle_prob,
            cfg.study.pcn_prob,
            cfg.study.shoot_min_frac,
            cfg.study.shoot_index_config.mode,
        )
        if (
            cfg.study.shoot_index_config.mode == "uniform"
            and float(cfg.study.shoot_index_config.p_zero) <= 0.0
            and float(cfg.study.reshuffle_prob) <= 0.0
            and cfg.study.pcn_config is not None
            and cfg.study.pcn_config.should_refresh_initial_at_zero
        ):
            logger.warning(
                "shoot_index_mode='uniform' with shoot_p_zero=0.0 and reshuffle_prob=0.0 "
                "never samples k=0; set study.shoot_p_zero > 0 (e.g. 0.02) to refresh x_0 and step 0",
            )

        if cfg.study.collect_replica0_interval is not None:
            self.collect_interval = int(cfg.study.collect_replica0_interval)
        else:
            self.collect_interval = (
                1 if self.target_rounds <= 10_000 else max(1, self.target_rounds // 1000)
            )
        logger.info(
            "Replica-0 collection interval: every %s MC steps (%s samples expected)",
            self.collect_interval,
            self.target_rounds // self.collect_interval,
        )

        dump_settings = cfg.study.structure_dump
        self.dump_topology, self.dump_n_struct, reason = _resolve_structure_dump_topology(
            cfg.as_raw_dict(),
            self.kernel_context,
        )
        if "mmcif" in dump_settings.formats and self.dump_topology is None:
            raise ValueError(
                "study.structure_dump.formats includes mmcif but no CV topology "
                f"could be resolved: {reason}. Build the topology cache for this target, "
                "or drop mmcif from study.structure_dump.formats if npz alone is intended: "
                "the mmCIF writer must use the same topology the CVs use.",
            )

        ctx = self.kernel_context
        pcn_cfg = cfg.study.pcn_config
        af3_sampler = (ctx or {}).get("sampler_params")
        self.tempering_settings: dict[str, Any] = {
            key: (ctx or {}).get(key)
            for key in ("tilt_placement", "tempering_gate", "tempering_direction", "pcn_noise_frame")
        }
        self.tempering_settings["integrator"] = (ctx or {}).get("integrator")
        self.tempering_settings["pcn_augmentation"] = pcn_cfg.augmentation if pcn_cfg is not None else None
        self.tempering_settings["align_to_denoised"] = (
            af3_sampler.get("align_to_denoised") if isinstance(af3_sampler, dict) else None
        )

        ckpt = cfg.study.checkpoint
        self.compatibility = _build_compatibility_spec(
            explore_mode=cfg.method.explore_mode,
            replica_cfg=cfg.replicas,
            bias_engine=cfg.bias.engine,
            leading_pace=cfg.bias.pace,
            exchange_interval=cfg.replicas.exchange_interval,
            n_walkers=int(opts.n_walkers),
            master_seed=self.master_seed,
            world_size=int(opts.world_size),
            collect_replica0_interval=self.collect_interval,
            shared_explore=self.stacks.shared_explore,
            leading_ndim=self.leading_ndim,
            aux_names=self.aux_names,
            dump_names=cfg.study.fes.dump_cvs,
            deterministic=ckpt.exact,
            kernel_integrator=(
                str(ctx.get("integrator"))
                if ctx and ctx.get("integrator") is not None
                else str(cfg.method.integrator)
            ),
            schedule_power=_ctx_val(ctx, "schedule_power", float),
            sigma_min_stop=_ctx_val(ctx, "sigma_min_stop", float),
            sigma_tempering_max=_ctx_val(ctx, "sigma_tempering_max", float),
            sigma_tempering_min=_ctx_val(ctx, "sigma_tempering_min", float),
            tilt_placement=_ctx_val(ctx, "tilt_placement", str),
            tempering_gate=_ctx_val(ctx, "tempering_gate", dict),
            tempering_direction=_ctx_val(ctx, "tempering_direction", str),
            pcn_noise_frame=_ctx_val(ctx, "pcn_noise_frame", str),
            structure_dump_interval_rounds=int(dump_settings.interval_rounds),
            structure_dump_scope=str(dump_settings.scope),
            structure_dump_formats=tuple(dump_settings.formats),
            pcn_prob=float(cfg.study.pcn_prob),
            reshuffle_prob=float(cfg.study.reshuffle_prob),
            shoot_min_frac=float(cfg.study.shoot_min_frac),
            shoot_index_mode=str(cfg.study.shoot_index_config.mode),
            shoot_p_zero=float(cfg.study.shoot_index_config.p_zero),
            independent_shoot_index=bool(cfg.study.shoot_index_config.independent_shoot_index),
            sampler_params=_ctx_val(ctx, "sampler_params", dict),
            pcn_augmentation=str(pcn_cfg.augmentation) if pcn_cfg is not None else None,
            pcn_rho=float(pcn_cfg.rho) if pcn_cfg is not None else None,
            pcn_full_seed=bool(pcn_cfg.full_seed) if pcn_cfg is not None else None,
            move_schedule=cfg.study.move_schedule,
            denoiser_matmul_precision=(
                str(ctx["denoiser_matmul_precision"])
                if ctx and ctx.get("denoiser_matmul_precision")
                else None
            ),
            denoiser_cached_conditioning=_ctx_val(ctx, "denoiser_cached_conditioning", bool),
            sucos_bundle_sha256=_sucos_bias_bundle_sha256(cfg.bias.cvs, dict(cfg.study.raw)),
            xtal_reference_sha256=_xtal_bias_reference_sha256(cfg.bias.cvs, dict(cfg.study.raw)),
        )
        if self.do_resume and not ckpt.enabled:
            logger.warning("Resume requested but checkpoint.enabled=false; starting fresh")
            self.do_resume = False

        self.checkpoint_manager: CheckpointManager | None = None
        if ckpt.enabled:
            self.checkpoint_manager = CheckpointManager(
                self.out,
                compatibility=self.compatibility,
                rank=int(opts.rank),
                world_size=int(opts.world_size),
                keep_last=ckpt.keep_last,
            )
            CheckpointManager.install_signal_handlers()

    def _restore_if_resuming(self) -> tuple[Any | None, str | None]:
        """Load and validate a checkpoint generation when resuming."""
        if not (self.do_resume and self.checkpoint_manager is not None):
            return None, None
        cfg, opts = self.cfg, self.opts
        gen_dir = (
            self.resume_path
            if self.resume_path is not None and self.resume_path.is_dir()
            else self.checkpoint_manager.discover_latest()
        )
        if gen_dir is None:
            raise CheckpointError("resume requested but no valid checkpoint generation found")
        self.checkpoint_manager.validate_manifest(gen_dir, runtime_spec=self.compatibility)
        payload = self.checkpoint_manager.load_rank_state(int(opts.rank), generation=gen_dir)
        manifest = self.checkpoint_manager.validate_manifest(gen_dir, runtime_spec=self.compatibility)
        ckpt_master = manifest.get("master_seed")
        if ckpt_master is not None and int(ckpt_master) != int(self.master_seed):
            raise CheckpointError(
                f"supplied seed {self.master_seed} differs from checkpoint seed {ckpt_master}",
            )
        state, rng_snapshot = restore_run_state_from_checkpoint(payload, device=opts.device)
        del payload

        ckpt_compat = manifest.get("compatibility") or {}
        if "dump_cv_names" in ckpt_compat or "aux_cv_names" in ckpt_compat:
            old_names = stored_replica0_cv_names(
                composite_cv_names_for_bias(cfg.bias),
                tuple(ckpt_compat.get("aux_cv_names") or ()),
                tuple(ckpt_compat.get("dump_cv_names") or ()),
            )
            new_names = stored_replica0_cv_names(
                composite_cv_names_for_bias(cfg.bias),
                self.aux_names,
                cfg.study.fes.dump_cvs,
            )
            first = (state.all_replica_samples or state.replica0_samples or [None])[0]
            if old_names != new_names and first is not None and len(first.cv) == len(old_names):
                state, _ = align_run_state_cv_columns(state, old_names=old_names, new_names=new_names)

        attach_pcn_controller(state, pcn_prob=cfg.study.pcn_prob, pcn_config=cfg.study.pcn_config)
        validate_resume_target(completed_round=state.completed_round, target_rounds=self.target_rounds)
        if self.stacks.explore_biases is not None:
            explore_biases = [rep.explore_bias for rep in state.replicas]
            aux_lists = [rep.auxiliary_biases for rep in state.replicas]
            self.stacks = replace(
                self.stacks,
                explore_biases=explore_biases,
                auxiliary_biases_list=aux_lists,
            )
            yaml_update_until = cfg.method.explore_params.get("update_until")
            if yaml_update_until is not None:
                apply_yaml_update_until_on_resume(
                    explore_biases,
                    update_until=int(yaml_update_until),
                    completed_round=state.completed_round,
                )
        if rng_snapshot is not None:
            restore_rng(rng_snapshot, self.driver_rng)
        if (
            cfg.study.pcn_config is not None
            and cfg.study.pcn_config.augmentation == "pcn"
        ):
            from tps_cofolding.diffusion.augmentation import sample_quat_gaussian_from_rotation
            from tps_cofolding.tps.replay import af3_core_uses_identity_augmentation

            if not af3_core_uses_identity_augmentation(self.kernel):
                for _rep in state.replicas:
                    if (
                        _rep.path.step_quat is None
                        and _rep.path.step_rot is not None
                        and not _rep.path.step_aug_identity
                    ):
                        _lifted = sample_quat_gaussian_from_rotation(
                            _rep.path.step_rot, rng=self.driver_rng,
                        ).to(dtype=_rep.path.step_rot.dtype)
                        _rep.path = replace(_rep.path, step_quat=_lifted)
        apply_deposit_weight_config(
            state,
            deposit_weight_mode=cfg.method.deposit_weight_mode,
            local_explore=cfg.method.local_explore,
            replica_ladder=cfg.method.replica_ladder,
            fes_cfg=dict(cfg.study.fes.raw),
        )
        return state, gen_dir.name

    def _make_fresh_state(self) -> Any:
        cfg = self.cfg
        state = init_run_state(
            self.kernel,
            self.cv_fn,
            cfg.method.slot_configs,
            explore_bias=self.stacks.explore_bias,
            explore_biases=self.stacks.explore_biases,
            auxiliary_biases_list=self.stacks.auxiliary_biases_list,
            shared_explore=self.stacks.shared_explore,
            score_tempering=cfg.method.score_tempering,
            noise_tempering=cfg.method.noise_tempering,
            slot_groups=cfg.method.slot_groups,
            move_schedule=self.round_settings.move_schedule,
            exchange_prob=self.round_settings.exchange_prob,
            deposit_timing=self.round_settings.deposit_timing,
        )
        attach_pcn_controller(state, pcn_prob=cfg.study.pcn_prob, pcn_config=cfg.study.pcn_config)
        apply_deposit_weight_config(
            state,
            deposit_weight_mode=cfg.method.deposit_weight_mode,
            local_explore=cfg.method.local_explore,
            replica_ladder=cfg.method.replica_ladder,
            fes_cfg=dict(cfg.study.fes.raw),
        )
        return state

    def init_state_and_hooks(self) -> None:
        """Restore or prepare initial state, validate round schedule, and wire dumper + hooks."""
        cfg, opts = self.cfg, self.opts
        initial_state, self.resumed_from = self._restore_if_resuming()
        freeze = build_freeze_rules(
            cfg,
            out=self.out,
            initial_state=initial_state,
            explore_biases=self.stacks.explore_biases,
        )
        schedule = validate_round_schedule(
            cfg.study.raw,
            cfg.replicas,
            n_walkers=opts.n_walkers,
            auxiliary_biases_list=self.stacks.auxiliary_biases_list,
            explore_biases=self.stacks.explore_biases,
        )
        self.additional_rounds = max(
            0,
            self.target_rounds - (initial_state.completed_round if initial_state else 0),
        )
        dump_settings = cfg.study.structure_dump
        sparse_collector = None
        if int(cfg.study.sparse_confidence_interval) > 0:
            from tps_cofolding.backends.boltz2.confidence import build_sparse_confidence_collector

            sparse_collector = build_sparse_confidence_collector(
                (self.kernel_context or {}).get("session"),
                interval=int(cfg.study.sparse_confidence_interval),
                recycling_steps=int(cfg.rollout.recycling_steps),
            )
        self.round_settings = RoundSettings(
            exchange_interval=cfg.replicas.exchange_interval,
            explore_bias=self.stacks.explore_bias,
            shared_explore=self.stacks.shared_explore if self.stacks.explore_biases is not None else False,
            leading_ndim=self.leading_ndim,
            aux_cv_names=self.aux_names,
            collect_replica0_interval=self.collect_interval,
            sparse_confidence_collector=sparse_collector,
            structure_dump=StructureDumpRuntime(
                settings=replace(
                    dump_settings,
                    formats=(
                        dump_settings.formats
                        if self.dump_topology is not None
                        else tuple(fmt for fmt in dump_settings.formats if fmt != "mmcif")
                    ),
                ),
                checkpoint_root=self.out / "checkpoints",
                topology=self.dump_topology,
                n_struct=self.dump_n_struct,
            ),
            reshuffle_prob=float(cfg.study.reshuffle_prob),
            pcn_prob=float(cfg.study.pcn_prob),
            pcn_config=cfg.study.pcn_config,
            shoot_min_frac=float(cfg.study.shoot_min_frac),
            shoot_index_config=cfg.study.shoot_index_config,
            n_walkers_per_replica=int(opts.n_walkers) if int(opts.n_walkers) > 1 else 1,
            score_tempering=bool(cfg.method.score_tempering),
            tempering_mode=cfg.method.tempering_mode,
            terminal_reshoot_dgamma=schedule.terminal_reshoot_dgamma,
            move_schedule=schedule.move_schedule,
            exchange_prob=schedule.exchange_prob,
            deposit_timing=schedule.deposit_timing,
        )
        self.dumper = RunDumper(
            out=self.out,
            campaign_yaml_path=self.campaign_yaml_path,
            ckpt_settings=cfg.study.checkpoint,
            bias_cfg=cfg.bias,
            replica_cfg=cfg.replicas,
            explore_params=cfg.method.explore_params,
            aux_names=self.aux_names,
            dump_cvs=cfg.study.fes.dump_cvs,
            fes_cfg=cfg.study.fes.raw,
            path_tempering=cfg.method.path_tempering,
            tempering_mode=cfg.method.tempering_mode,
            replica_ladder=cfg.method.replica_ladder,
            target_rounds=self.target_rounds,
            master_seed=self.master_seed,
            rank_seed=self.rank_seed,
            tempering_settings=self.tempering_settings,
        )
        self.hook_chain: HookChain = build_round_hooks(
            cfg,
            out=self.out,
            dumper=self.dumper,
            checkpoint_manager=self.checkpoint_manager,
            do_resume=self.do_resume,
            initial_state=initial_state,
            explore_biases=self.stacks.explore_biases,
            shared_explore=self.stacks.shared_explore,
            freeze=freeze,
            driver_rng=self.driver_rng,
            master_seed=self.master_seed,
            rank_seed=self.rank_seed,
            target_rounds=self.target_rounds,
            rank=opts.rank,
            world_size=opts.world_size,
            make_fresh_state=self._make_fresh_state,
        )

    def _execute_rounds(self) -> Any:
        """Run the replica-exchange loop and flush pending async checkpoints."""
        ckpt_hooks = self.hook_chain.checkpoint_hooks
        runner_ok = False
        try:
            result = run_replica_exchange(
                settings=self.round_settings,
                initial_state=self.hook_chain.initial_state,
                hooks=self.hook_chain.hooks,
                kernel=self.kernel,
                cv_fn=self.cv_fn,
                replica_configs=self.cfg.method.slot_configs,
                n_rounds=self.additional_rounds,
                rng=self.driver_rng,
                explore_biases=self.stacks.explore_biases,
                auxiliary_biases_list=self.stacks.auxiliary_biases_list,
                noise_tempering=bool(self.cfg.method.noise_tempering),
                slot_groups=self.cfg.method.slot_groups,
            )
            runner_ok = True
        finally:
            if isinstance(ckpt_hooks, CheckpointRoundHooks):
                try:
                    ckpt_hooks.close()
                except BaseException:
                    if runner_ok:
                        raise
                    logger.exception("final checkpoint save failed after the runner failed")
        return result

    def run(self) -> dict[str, Any]:
        """Execute remaining outer rounds and write final diagnostic products."""
        result = self._execute_rounds()
        return self.dumper.write_final_products(
            result,
            resumed_from=self.resumed_from,
            compatibility_fingerprint=self.compatibility.fingerprint(),
        )


@_in_campaign_files
def run_study(
    campaign: Mapping[str, Any] | CampaignConfig,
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
    """Run a campaign from either a raw YAML mapping or a parsed :class:`CampaignConfig`."""
    del root  # handled by @_in_campaign_files context manager
    overrides = CLIStudyOverrides(
        model_id=model_id,
        reshuffle_prob=reshuffle_prob,
        integrator=integrator,
        n_walkers=n_walkers,
        seed=seed,
        checkpoint_interval=checkpoint_interval,
        checkpoint_keep_last=checkpoint_keep_last,
        structure_dump_interval=structure_dump_interval,
        resume=resume,
        collect_replica0_interval=collect_replica0_interval,
    )
    cfg = (
        campaign
        if isinstance(campaign, CampaignConfig)
        else CampaignConfig.from_dict(campaign, overrides=overrides)
    )
    runner = CampaignRunner(
        cfg,
        options=RunnerOptions(
            kernel=kernel,
            cv_fn=cv_fn,
            n_rounds=n_rounds,
            output_dir=output_dir,
            device=device,
            yaml_path=yaml_path,
            n_sde_steps=n_sde_steps,
            n_walkers=n_walkers,
            mpi_comm=mpi_comm,
            resume_from=resume_from,
            rank=rank,
            world_size=world_size,
        ),
    )
    return runner.run()


run_oneopes_study = run_study


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for ``python -m tps_cofolding.campaign.driver``."""
    return run_cli(argv, run_fn=run_study)

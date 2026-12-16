"""Freeze rules and per-round hook chain assembly for campaign runs."""

from __future__ import annotations

import logging
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tps_cofolding.enhanced.opes.convergence_freeze import (
    OpesConvergenceFreezeHooks,
    parse_opes_convergence_freeze_config,
    sync_opes_convergence_freeze,
)
from tps_cofolding.enhanced.opes.live_heights import (
    MbarLiveRefreshHooks,
    resolve_deposit_weight_mode,
)
from tps_cofolding.enhanced.opes.occupancy_freeze import (
    OccupancyFreezeHooks,
    current_update_until,
    parse_occupancy_freeze_config,
    sync_occupancy_freeze,
)
from tps_cofolding.io.checkpoint.hooks import CheckpointRoundHooks
from tps_cofolding.io.checkpoint.manager import CheckpointManager, CheckpointRuntime

if TYPE_CHECKING:
    from tps_cofolding.campaign.config import CampaignConfig
    from tps_cofolding.campaign.dumper import RunDumper

logger = logging.getLogger(__name__)

__all__ = [
    "FreezeRules",
    "HookChain",
    "build_freeze_rules",
    "build_round_hooks",
]


@dataclass(frozen=True)
class FreezeRules:
    """Occupancy and OPES-convergence freeze configs evaluated on resume."""

    occupancy_cfg: Any | None
    convergence_cfg: Any | None


@dataclass(frozen=True)
class HookChain:
    """Composed per-round hook stack and initial RunState."""

    hooks: Any | None
    checkpoint_hooks: CheckpointRoundHooks | None
    initial_state: Any | None


def build_freeze_rules(
    cfg: CampaignConfig,
    *,
    out: Path,
    initial_state: Any | None,
    explore_biases: Sequence[Any] | None,
) -> FreezeRules:
    """Parse occupancy and OPES-convergence freeze rules and sync them on resume."""
    raw_campaign = cfg.as_raw_dict()
    occupancy_cfg = parse_occupancy_freeze_config(raw_campaign)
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
    convergence_cfg = parse_opes_convergence_freeze_config(raw_campaign)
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


def build_round_hooks(
    cfg: CampaignConfig,
    *,
    out: Path,
    dumper: RunDumper,
    checkpoint_manager: CheckpointManager | None,
    do_resume: bool,
    initial_state: Any | None,
    explore_biases: Sequence[Any] | None,
    shared_explore: bool,
    freeze: FreezeRules,
    driver_rng: random.Random,
    master_seed: int,
    rank_seed: int,
    target_rounds: int,
    rank: int,
    world_size: int,
    make_fresh_state: Callable[[], Any],
) -> HookChain:
    """Assemble checkpoint, freeze, and live-MBAR hooks and write generation 0 if fresh."""
    ckpt_settings = cfg.study.checkpoint
    hooks: Any | None = None
    checkpoint_hooks: CheckpointRoundHooks | None = None

    if checkpoint_manager is not None and ckpt_settings.enabled:
        runtime = CheckpointRuntime(
            driver_rng=driver_rng,
            rank=int(rank),
            world_size=int(world_size),
            master_seed=master_seed,
            rank_seed=rank_seed,
            target_rounds=target_rounds,
            exact_runtime=ckpt_settings.exact,
        )
        interval = (
            ckpt_settings.interval_rounds
            if ckpt_settings.interval_rounds > 0
            else max(1, target_rounds)
        )
        on_checkpoint = dumper.build_checkpoint_products(
            explore_biases=explore_biases,
            occupancy_cfg=freeze.occupancy_cfg,
            convergence_cfg=freeze.convergence_cfg,
        )
        checkpoint_hooks = CheckpointRoundHooks(
            checkpoint_manager,
            runtime,
            interval_rounds=interval,
            target_rounds=target_rounds,
            on_checkpoint=on_checkpoint,
        )
        hooks = checkpoint_hooks

        if not do_resume:
            fresh_state = make_fresh_state()
            gen0 = checkpoint_manager.save_generation(
                fresh_state,
                CheckpointRuntime(
                    driver_rng=driver_rng,
                    rank=int(rank),
                    world_size=int(world_size),
                    master_seed=master_seed,
                    rank_seed=rank_seed,
                    target_rounds=target_rounds,
                    exact_runtime=ckpt_settings.exact,
                ),
            )
            if cfg.study.fes.dump_cvs:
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

    effective_deposit_mode = resolve_deposit_weight_mode(
        cfg.method.deposit_weight_mode,
        local_explore=cfg.method.local_explore,
    )
    if (
        effective_deposit_mode == "mbar_live"
        and shared_explore
        and not cfg.method.local_explore
        and not isinstance(hooks, MbarLiveRefreshHooks)
    ):
        default_refresh = 2000
        if checkpoint_manager is not None and ckpt_settings.enabled:
            default_refresh = (
                ckpt_settings.interval_rounds
                if ckpt_settings.interval_rounds > 0
                else max(1, target_rounds)
            )
        refresh_interval = (
            cfg.study.fes.mbar_live_refresh_interval
            if cfg.study.fes.mbar_live_refresh_interval is not None
            else default_refresh
        )
        hooks = MbarLiveRefreshHooks(
            ladder=cfg.method.replica_ladder,
            refresh_interval=max(1, int(refresh_interval)),
            burnin_fraction=float(cfg.study.fes.burnin_fraction),
            inner=hooks,
        )
        logger.info(
            "MBAR-live deposit refresh every %d MC rounds (fallback path_weight until ready)",
            max(1, int(refresh_interval)),
        )

    if shared_explore and initial_state is None:
        initial_state = make_fresh_state()
    return HookChain(
        hooks=hooks,
        checkpoint_hooks=checkpoint_hooks,
        initial_state=initial_state,
    )

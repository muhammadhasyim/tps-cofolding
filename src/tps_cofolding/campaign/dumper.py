"""Output and checkpoint diagnostic dumper for campaign runs (RunDumper).

Isolates all checkpoint-generation diagnostics (freeze synchronization, 2D CV
dumps, pooled reweighted landscapes, bias saturation and epoch snapshots, ESS
control-rule logging, partial terminal ensemble export) and end-of-run product
writing (terminal ensemble, pooled landscapes, CV dumps, compute_cost.json, and
oneopes_summary.json) from the round execution lifecycle.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tps_cofolding.campaign.schema import (
    _fes_sigma_fallback,
    _resolve_reweight_cv_index,
    resolve_numeric_bias_sigma,
)
from tps_cofolding.enhanced.from_campaign import composite_cv_names_for_bias
from tps_cofolding.enhanced.opes.bias_epochs import BIAS_EPOCH_DIRNAME, write_bias_epoch_snapshot
from tps_cofolding.enhanced.opes.convergence_freeze import sync_opes_convergence_freeze
from tps_cofolding.enhanced.opes.occupancy_freeze import sync_occupancy_freeze
from tps_cofolding.io.atomic_json import atomic_write_json
from tps_cofolding.io.cv_dump import (
    stored_replica0_cv_names,
    try_write_all_replicas_cv_dump,
    try_write_replica0_cv_dump,
)
from tps_cofolding.io.landscape_files import (
    _composite_fes_kwargs,
    _estimator_fes_filename,
    _write_pooled_fes_estimators,
)

logger = logging.getLogger(__name__)

__all__ = [
    "CheckpointProducts",
    "RunDumper",
    "_checkpoint_terminal_export",
    "_maybe_write_bias_epoch",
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
    """Write partial ``tps_terminal_ensemble.npz`` from the live in-memory state.

    Runs at every checkpoint so an interrupted campaign still leaves an
    analysis-ready terminal ensemble without re-reading ``state.pt`` from disk.
    Failures are logged as warnings without aborting the checkpoint save.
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
    except Exception as exc:  # noqa: BLE001 - checkpoint save must not fail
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
    """Archive a frozen bias snapshot when a checkpoint opens a new bias epoch.

    Disabled unless ``fes.bias_epoch_stride > 0`` (used by coupled epoch-MBAR,
    Paper: Eqs. (20)-(21) [eq:main-mbar]). Snapshots live under the run root
    rather than inside pruned checkpoint generation directories.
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
    """Per-generation diagnostic callback invoked after a checkpoint completes."""

    out: Path
    campaign_yaml_path: Path | None
    ckpt_settings: Any
    bias_cfg: Any
    replica_cfg: Any
    explore_params: Mapping[str, Any]
    explore_biases: Sequence[Any] | None
    occupancy_cfg: Any | None
    convergence_cfg: Any | None
    dump_cvs: tuple[str, ...]
    stored_cv_names: Sequence[str]
    fes_cfg: Any
    bias_epoch_stride: int
    path_tempering: bool
    tempering_mode: str | None
    replica_ladder: Any

    @property
    def _fes(self) -> dict[str, Any]:
        return dict(self.fes_cfg) if isinstance(self.fes_cfg, Mapping) else {}

    def prepare_async_context(self, state: Any) -> dict[str, Any]:
        """Synchronously freeze/snapshot mutable OPES bias state on the main thread."""
        ctx: dict[str, Any] = {}
        completed = int(getattr(state, "completed_round", 0) or 0)
        if self.occupancy_cfg is not None:
            try:
                from tps_cofolding.enhanced.opes.occupancy_freeze import current_update_until

                occ_report = sync_occupancy_freeze(
                    r0_samples=getattr(state, "replica0_samples", ()) or (),
                    all_samples=getattr(state, "all_replica_samples", ()) or (),
                    explore_biases=self.explore_biases,
                    completed_round=completed,
                    config=self.occupancy_cfg,
                    output_dir=self.out,
                    checkpoint_dir=None,
                )
                ctx["occ_report"] = occ_report
                ctx["occ_update_until"] = current_update_until(self.explore_biases)
            except Exception as exc:  # noqa: BLE001 - diagnostic only
                logger.warning("Checkpoint occupancy freeze failed: %s", exc)
        if self.convergence_cfg is not None:
            try:
                conv_report = sync_opes_convergence_freeze(
                    explore_biases=self.explore_biases,
                    completed_round=completed,
                    config=self.convergence_cfg,
                    output_dir=self.out,
                    checkpoint_dir=None,
                )
                ctx["conv_report"] = conv_report
            except Exception as exc:  # noqa: BLE001 - diagnostic only
                logger.warning("Checkpoint OPES convergence freeze failed: %s", exc)
        try:
            from tps_cofolding.enhanced.opes.scaled_explore import _unwrap_opes_bias

            if self.explore_biases:
                probe = _unwrap_opes_bias(self.explore_biases[0])
                if probe is not None:
                    ctx["probe_update_until"] = getattr(probe, "update_until", None)
                    if hasattr(probe, "state_dict") and hasattr(probe.__class__, "from_state_dict"):
                        probe_cpu = probe.__class__.from_state_dict(probe.state_dict(), device="cpu")
                        probe_cpu.update_until = getattr(probe, "update_until", None)
                        ctx["probe_cpu"] = probe_cpu
                    elif hasattr(probe, "snapshot"):
                        ctx["probe_cpu"] = probe.snapshot()
        except Exception as exc:  # noqa: BLE001 - diagnostic only
            logger.debug("async probe snapshot skipped: %s", exc)
        ctx["has_async_context"] = True
        return ctx

    def __call__(
        self,
        gen_dir: Path,
        state: Any,
        *,
        should_stop: Callable[[], bool] | None = None,
        async_context: Mapping[str, Any] | None = None,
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

        if async_context is not None and async_context.get("has_async_context"):
            completed = int(getattr(state, "completed_round", 0) or 0)
            if self.occupancy_cfg is not None and "occ_report" in async_context:
                from tps_cofolding.enhanced.opes.occupancy_freeze import write_occupancy_json

                write_occupancy_json(
                    Path(gen_dir) / "occupancy.json",
                    async_context["occ_report"],
                    completed_round=completed,
                    config=self.occupancy_cfg,
                    update_until=async_context.get("occ_update_until"),
                )
            if self.convergence_cfg is not None and "conv_report" in async_context:
                from tps_cofolding.enhanced.opes.convergence_freeze import CONVERGENCE_JSON, write_convergence_json

                write_convergence_json(
                    Path(gen_dir) / CONVERGENCE_JSON,
                    async_context["conv_report"],
                    completed_round=completed,
                    config=self.convergence_cfg,
                )
        else:
            self.sync_freeze_status(gen_dir, state)
        self.write_cv_dumps(gen_dir, state)
        if _stopped("pooled landscape estimators"):
            return
        skip_interm_fes = os.environ.get("TPS_SKIP_INTERMEDIATE_LANDSCAPES", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        if not skip_interm_fes:
            self.write_landscapes(gen_dir, state, should_stop=should_stop)
        if _stopped("bias saturation check"):
            return
        if async_context is not None and async_context.get("has_async_context"):
            self.check_bias(
                gen_dir,
                state,
                probe_override=async_context.get("probe_cpu"),
                update_until_override=async_context.get("probe_update_until"),
            )
        else:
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
        """Evaluate occupancy and OPES-convergence freeze rules on ``state``."""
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
            except Exception as exc:  # noqa: BLE001 - diagnostic only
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
            except Exception as exc:  # noqa: BLE001 - diagnostic only
                logger.warning("Checkpoint OPES convergence freeze failed: %s", exc)

    def write_cv_dumps(self, gen_dir: Path, state: Any) -> None:
        """Write replica-0 and all-replica CV dumps when ``dump_cvs`` are configured."""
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
        """Write pooled reweighted 1D landscapes for configured estimators."""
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
        except Exception as exc:  # noqa: BLE001 - diagnostic only
            logger.warning("Checkpoint pooled landscape failed: %s", exc)

    def check_bias(
        self,
        gen_dir: Path,
        state: Any,
        *,
        probe_override: Any | None = None,
        update_until_override: int | None = None,
    ) -> None:
        """Check bias contrast, write frozen OPES snapshot if frozen, and archive bias epoch."""
        try:
            from tps_cofolding.enhanced.opes.saturation import bias_v_contrast_kbt, warn_if_bias_saturated
            from tps_cofolding.enhanced.opes.scaled_explore import _unwrap_opes_bias

            probe = probe_override
            if probe is None and self.explore_biases:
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
                update_until = (
                    update_until_override
                    if probe_override is not None
                    else getattr(probe, "update_until", None)
                )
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
        except Exception as exc:  # noqa: BLE001 - diagnostic only
            logger.debug("bias saturation check skipped: %s", exc)

    def report_ess(self, gen_dir: Path, state: Any) -> None:
        """Log effective sample size and operating window for pooled samples."""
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
                        "low ESS/n: bias likely too aggressive if transitions "
                        "are frequent; suspect CV if transitions are rare"
                    )
                elif ess_n > 0.7:
                    regime = (
                        "high ESS/n: target may be too close to unbiased; "
                        "check that transitions still occur"
                    )
                else:
                    regime = "ESS/n in useful 0.2-0.7 operating window"
                logger.info(
                    "ESS control rule (%s): ESS=%.2f ESS/n=%.4f "
                    "std(betaV)=%.3f max_w_ratio=%.3g (%s)",
                    Path(gen_dir).name,
                    float(diag["ess"]),
                    ess_n,
                    float(diag["std_bias_kbt"]),
                    float(diag["max_weight_ratio"]),
                    regime,
                )
        except Exception as exc:  # noqa: BLE001 - diagnostic only
            logger.debug("ESS control-rule report skipped: %s", exc)


@dataclass(frozen=True)
class RunDumper:
    """Protenix-style output dumper managing checkpoint and final run artifacts."""

    out: Path
    campaign_yaml_path: Path | None
    ckpt_settings: Any
    bias_cfg: Any
    replica_cfg: Any
    explore_params: Mapping[str, Any]
    aux_names: tuple[str, ...]
    dump_cvs: tuple[str, ...]
    fes_cfg: Mapping[str, Any]
    path_tempering: bool
    tempering_mode: str | None
    replica_ladder: Any
    target_rounds: int
    master_seed: int
    rank_seed: int
    tempering_settings: dict[str, Any]

    @property
    def stored_cv_names(self) -> list[str]:
        return stored_replica0_cv_names(
            composite_cv_names_for_bias(self.bias_cfg),
            self.aux_names,
            dump_cvs=self.dump_cvs,
        )

    def build_checkpoint_products(
        self,
        *,
        explore_biases: Sequence[Any] | None,
        occupancy_cfg: Any | None,
        convergence_cfg: Any | None,
    ) -> CheckpointProducts:
        """Create the per-generation diagnostic callback for ``CheckpointRoundHooks``."""
        stride = int(self.fes_cfg.get("bias_epoch_stride", 0) or 0)
        return CheckpointProducts(
            out=self.out,
            campaign_yaml_path=self.campaign_yaml_path,
            ckpt_settings=self.ckpt_settings,
            bias_cfg=self.bias_cfg,
            replica_cfg=self.replica_cfg,
            explore_params=self.explore_params,
            explore_biases=explore_biases,
            occupancy_cfg=occupancy_cfg,
            convergence_cfg=convergence_cfg,
            dump_cvs=self.dump_cvs,
            stored_cv_names=self.stored_cv_names,
            fes_cfg=dict(self.fes_cfg),
            bias_epoch_stride=stride,
            path_tempering=self.path_tempering,
            tempering_mode=self.tempering_mode,
            replica_ladder=self.replica_ladder,
        )

    def write_final_products(
        self,
        result: Any,
        *,
        resumed_from: str | None,
        compatibility_fingerprint: str,
    ) -> dict[str, Any]:
        """Write end-of-run terminal ensemble, landscapes, CV dumps, cost, and summary JSON."""
        try:
            from tps_cofolding.io.terminals import export_terminals_from_state

            export_terminals_from_state(
                result,
                checkpoint_dir=self.out / "checkpoints",
                generation=(self.out / "checkpoints" / "LATEST").read_text().strip(),
                output_dir=self.out,
                campaign_yaml=self.campaign_yaml_path,
                kbt0=float(self.bias_cfg.kbt),
                tempering_mode=self.tempering_mode,
                partial=False,
                compress=True,
            )
        except Exception as exc:  # noqa: BLE001 - run summary still written
            logger.warning("terminal ensemble export failed: %s", exc)

        fes_summary: dict[str, Any] | None = None
        fes_failure: str | None = None
        cv_dump_summary: dict[str, Any] | None = None
        all_cv_dump_summary: dict[str, Any] | None = None
        fes_samples = (
            result.all_replica_samples
            if self.path_tempering and result.all_replica_samples
            else result.replica0_samples
        )
        if fes_samples:
            fes_dict = dict(self.fes_cfg)
            reweight_cv = str(fes_dict.get("reweight_cv", "phi"))
            stored_names = self.stored_cv_names
            sample_cv_len = len(fes_samples[0].cv)
            cv_index = _resolve_reweight_cv_index(
                reweight_cv,
                stored_cv_names=stored_names,
                sample_cv_len=sample_cv_len,
            )
            sigma = resolve_numeric_bias_sigma(
                self.explore_params.get("sigma", 0.2),
                cv_index=cv_index,
                fallback=_fes_sigma_fallback(fes_dict),
            )
            try:
                estimator_summaries = _write_pooled_fes_estimators(
                    fes_samples,
                    out_dir=self.out,
                    fes_cfg=fes_dict,
                    cv_index=cv_index,
                    kbt=float(self.bias_cfg.kbt),
                    sigma=sigma,
                    tempering_mode=self.tempering_mode,
                    replica_ladder=self.replica_ladder,
                    run_root=self.out,
                    bias_sharing=self.replica_cfg.bias_sharing,
                    **_composite_fes_kwargs(result),
                )
                fes_summary = estimator_summaries.get("per_replica") or next(
                    (v for v in estimator_summaries.values() if v is not None),
                    None,
                )
                if fes_summary is not None:
                    logger.info(
                        "%s reweighted landscape: n_samples=%s ess=%.2f ess/n_r0=%.3f cv_index=%s",
                        f"All-replica {self.tempering_mode}" if self.path_tempering else "Replica-0",
                        fes_summary.get("n_samples"),
                        fes_summary.get("effective_sample_size", 0.0),
                        float(fes_summary.get("ess_over_n_replica0", float("nan"))),
                        cv_index,
                    )
            except Exception as exc:  # noqa: BLE001 - sampling already complete
                fes_failure = f"{type(exc).__name__}: {exc}"
                logger.warning("Landscape reweighting failed: %s", exc)

            if self.dump_cvs:
                dump_payload = try_write_replica0_cv_dump(
                    result.replica0_samples if result.replica0_samples else fes_samples,
                    out_json=self.out / "replica0_cv_dump.json",
                    out_png=self.out / "replica0_cv_dump.png",
                    dump_cvs=self.dump_cvs,
                    stored_cv_names=stored_names,
                    fes_cfg=fes_dict,
                    bias_sigma=self.explore_params.get("sigma", 0.2),
                )
                if dump_payload is not None:
                    cv_dump_summary = {
                        "n_samples": dump_payload.get("n_samples"),
                        "effective_sample_size": dump_payload.get("effective_sample_size"),
                        "dump_cvs": dump_payload.get("dump_cvs"),
                    }
                all_dump_payload = try_write_all_replicas_cv_dump(
                    result.all_replica_samples,
                    out_json=self.out / "all_replicas_cv_dump.json",
                    dump_cvs=self.dump_cvs,
                    stored_cv_names=stored_names,
                    fes_cfg=fes_dict,
                    bias_sigma=self.explore_params.get("sigma", 0.2),
                    tempering_mode=self.tempering_mode,
                    kbt0=float(self.bias_cfg.kbt),
                    replica_ladder=self.replica_ladder,
                    bias_sharing=self.replica_cfg.bias_sharing,
                )
                if all_dump_payload is not None:
                    all_cv_dump_summary = {
                        "n_replicas": all_dump_payload.get("n_replicas"),
                        "n_samples_pooled": all_dump_payload.get("n_samples_pooled"),
                        "per_replica_n_samples": all_dump_payload.get("per_replica_n_samples"),
                        "dump_cvs": all_dump_payload.get("dump_cvs"),
                    }

        progress = result.progress
        summary: dict[str, Any] = {
            "n_replicas": len(self.replica_cfg.replicas),
            "n_rounds": self.target_rounds,
            "completed_round": self.target_rounds,
            "exchange_interval": self.replica_cfg.exchange_interval,
            "n_replica0_terminals": len(result.replica0_terminals),
            "n_replica0_samples": len(result.replica0_samples),
            "n_all_replica_samples": len(result.all_replica_samples),
            "seed": self.master_seed,
            "tempering": self.tempering_settings,
            "rank_seed": self.rank_seed,
            "resumed_from": resumed_from,
            "compatibility_fingerprint": compatibility_fingerprint,
            "checkpoint_enabled": self.ckpt_settings.enabled,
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
            "tps_opes_pt" if len(self.replica_cfg.replicas) > 1 else "tps_opes"
        )
        cost = snapshot_nfe(
            method=sampler_method,
            n_samples=len(result.replica0_samples),
            n_mc_rounds=int(self.target_rounds),
            n_replicas=len(self.replica_cfg.replicas),
        )
        write_compute_cost_json(self.out / "compute_cost.json", cost)
        summary["compute_cost"] = cost.to_dict()
        atomic_write_json(self.out / "oneopes_summary.json", summary)
        logger.info("Run complete: %s", summary)
        return summary

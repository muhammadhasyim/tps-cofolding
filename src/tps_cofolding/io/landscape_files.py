"""The landscape files a run writes at each checkpoint."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence
import numpy as np
import torch

from tps_cofolding.reweighting.landscape import effective_sample_size_np
from tps_cofolding.campaign.replicas import PATH_TEMPERING_MODES
from tps_cofolding.io.atomic_json import atomic_write_json
from tps_cofolding.tps.samples import Replica0Sample, ReplicaCVSample, filter_replica_samples
from tps_cofolding.reweighting.snis import (
    _resolve_tempering_mode,
    resolve_pooling_policy,
    reweight_ess_summary,
    reweight_log_weights_for_samples,
    reweight_log_weights_pooled,
)
from tps_cofolding.reweighting.pooled_mbar import _mbar_pooled_weights
from tps_cofolding.reweighting.landscape import compute_replica0_reweight_fes
from tps_cofolding.enhanced.composite.multithermal import TorchOPESExpanded
from tps_cofolding.enhanced.opes.bias import TorchOPESBias
from tps_cofolding.io.journal import DepositRecord, MultithermalObservationRecord
from tps_cofolding.reweighting.composite import composite_reference_log_weights
import logging
from typing import Callable
from tps_cofolding.reweighting.pooled_mbar import per_replica_composite_bias_kbt_fn
from tps_cofolding.reweighting.snis import should_normalize_per_replica
from tps_cofolding.enhanced.opes.bias_epochs import epoch_reweight_inputs
from tps_cofolding.enhanced.unwrap import as_composite_bias

logger = logging.getLogger(__name__)

__all__ = [
    "pooled_fes_filename",
    "pooled_fes_out_path",
    "resolve_fes_estimators",
    "write_pooled_reweight_fes",
    "write_composite_reweight_fes",
]


#: Pooled reweighted-landscape filename per resolved preset. Aliases keep old dumps
#: loading: ``fdt_tempering`` is the same input distribution as ``noise``.
_POOLED_FES_FILENAMES: dict[str, str] = {
    "score": "all_replicas_score_reweight_fes.json",
    "score_tempering": "all_replicas_score_reweight_fes.json",
    "noise": "all_replicas_noise_reweight_fes.json",
    "noise_tempering_edm": "all_replicas_noise_reweight_fes.json",
    "fdt_tempering": "all_replicas_noise_reweight_fes.json",
    "joint": "all_replicas_joint_reweight_fes.json",
    "joint_tempering": "all_replicas_joint_reweight_fes.json",
    "mw": "all_replicas_mw_reweight_fes.json",
}


#: Written when replicas differ only through the bias, so there is no pooled
#: multi-replica ensemble to reconstruct.
REPLICA0_FES_FILENAME = "replica0_reweight_fes.json"


def pooled_fes_filename(tempering_mode: str | None) -> str:
    """Canonical reweighted-landscape filename for a replica mode.

    Bias-only modes get :data:`REPLICA0_FES_FILENAME` because they have no
    pooled multi-replica ensemble to write.
    """
    return _POOLED_FES_FILENAMES.get(str(tempering_mode), REPLICA0_FES_FILENAME)


def resolve_fes_estimators(fes_cfg: Mapping[str, Any] | None) -> list[str]:
    """Return ordered landscape estimators from ``study.fes`` (default per-replica only)."""
    cfg = dict(fes_cfg or {})
    if "estimators" in cfg:
        raw = cfg["estimators"]
        if isinstance(raw, str):
            return [raw.strip()]
        return [str(item).strip() for item in raw]
    return [str(cfg.get("estimator", "per_replica")).strip()]


def pooled_fes_out_path(
    tempering_mode: str | None,
    estimator: str = "per_replica",
) -> str:
    """Checkpoint/run-root filename for a pooled reweighted landscape JSON."""
    base = pooled_fes_filename(tempering_mode)
    if estimator == "per_replica":
        return base
    if estimator in ("mbar", "opes"):
        stem, ext = base.rsplit(".", 1)
        return f"{stem}_{estimator}.{ext}"
    raise ValueError(
        f"pooled_fes_out_path supports 'per_replica', 'mbar', or 'opes'; got {estimator!r}",
    )


def write_pooled_reweight_fes(
    samples: Sequence[ReplicaCVSample | Replica0Sample | dict[str, Any]],
    *,
    out_path: Path | str,
    cv_index: int,
    kbt: float,
    sigma: float | np.ndarray,
    grid_min: float,
    grid_max: float,
    n_bins: int = 100,
    burnin_fraction: float = 0.1,
    period: float | None = None,
    tempering_mode: str | None = None,
    normalize_per_replica: bool = True,
    estimator: str = "per_replica",
    replica_ladder: Sequence[Mapping[str, Any]] | None = None,
    sample_epochs: Sequence[int] | None = None,
    bias_kbt_fn: Any = None,
    per_replica_bias_kbt_fn: Any = None,
    adiabaticity: Mapping[str, Any] | None = None,
    bias_sharing: str = "global",
    backend: str = "auto",
    device: str | torch.device | None = "auto",
) -> dict[str, Any] | None:
    """Write canonical pooled (or replica-0) 1-D reweighted landscape JSON.

    Used both at study end and from the checkpoint hook so live runs expose
    ``all_replicas_*_reweight_fes.json`` without waiting for completion.

    Parameters
    ----------
    estimator :
        ``"per_replica"`` (default; primary) is per-walker SNIS: each walker
        is self-normalized, then the walker estimates are averaged. The
        walker-pooled sum is reported alongside as a head-mixing check.
        ``"opes"`` picks the *statistically valid* direct SNIS policy for
        ``bias_sharing`` via :func:`resolve_pooling_policy` (``opes_global``
        for a shared kernel set, ``opes_r0`` for independent per-group
        kernels).
        ``"mbar"`` solves the multi-state estimator over ``(replica, epoch)``
        states instead; see
        :mod:`tps_cofolding.reweighting.pooled_mbar`.
    replica_ladder, sample_epochs, bias_kbt_fn, per_replica_bias_kbt_fn :
        MBAR inputs; see
        :func:`~tps_cofolding.reweighting.pooled_mbar.build_reduced_potential_matrix`.
        Use ``per_replica_bias_kbt_fn`` instead of ``bias_kbt_fn`` for an
        ``mw`` ladder with independent per-group kernels.
        ``replica_ladder`` also supplies each replica's ``bias_scale`` for the
        ``"opes"`` estimator's Girsanov correction. Ignored under the
        per-replica estimator.
    bias_sharing :
        ``"global"`` (default) or ``"per_group"``; only consulted by the
        ``"opes"`` estimator, see :func:`resolve_pooling_policy`.
    adiabaticity :
        Report from
        :func:`~tps_cofolding.enhanced.opes.bias_epochs.adiabaticity_report`,
        recorded verbatim so epoch-MBAR results carry their own validity check.

    Notes
    -----
    When ``estimator="mbar"`` cannot be honoured -- no ladder, or samples that
    predate the persisted path statistics -- the writer falls back to the
    per-replica estimator and records ``estimator_fallback_reason`` rather than
    failing the run or silently producing a different surface.
    """
    if estimator not in ("per_replica", "mbar", "opes"):
        raise ValueError(
            f"estimator must be 'per_replica', 'mbar', or 'opes'; got {estimator!r}",
        )
    rows = filter_replica_samples(samples)
    if not rows:
        return None
    mode = tempering_mode or _resolve_tempering_mode(rows)

    extra: dict[str, Any] = {}
    fallback_reason: str | None = None
    path_log_w: np.ndarray | None = None
    apply_burnin = True
    if estimator == "mbar":
        path_log_w, extra, fallback_reason = _mbar_pooled_weights(
            rows,
            burnin_fraction=float(burnin_fraction),
            replica_ladder=replica_ladder,
            sample_epochs=sample_epochs,
            bias_kbt_fn=bias_kbt_fn,
            per_replica_bias_kbt_fn=per_replica_bias_kbt_fn,
            backend=backend,
            device=None if device is None else str(device),
        )
    elif estimator == "opes":
        policy = resolve_pooling_policy(mode, bias_sharing=bias_sharing)
        bias_scale_map = (
            {
                int(replica["replica_idx"]): float(replica.get("bias_scale", 1.0))
                for replica in replica_ladder
            }
            if replica_ladder
            else None
        )
        path_log_w = reweight_log_weights_pooled(
            rows,
            kbt0=float(kbt),
            policy=policy,
            tempering_mode=mode,
            bias_scale_by_replica=bias_scale_map,
            burnin_fraction=float(burnin_fraction),
        )
        finite = np.isfinite(path_log_w)
        n_finite = int(np.count_nonzero(finite))
        extra["opes_pooling_policy"] = policy
        extra["opes_n_used"] = n_finite
        extra["opes_ess_over_n"] = (
            float(
                effective_sample_size_np(
                    np.exp(
                        np.clip(
                            path_log_w[finite] - float(np.max(path_log_w[finite])),
                            -700.0,
                            0.0,
                        ),
                    ),
                )
                / float(n_finite),
            )
            if n_finite > 0
            else float("nan")
        )
        apply_burnin = False
    if path_log_w is None:
        path_log_w = reweight_log_weights_for_samples(
            rows,
            kbt0=float(kbt),
            tempering_mode=mode,
            normalize_per_replica=(
                bool(normalize_per_replica) and mode in PATH_TEMPERING_MODES
            ),
        )

    fes_summary = compute_replica0_reweight_fes(
        rows,
        cv_index=int(cv_index),
        kbt=float(kbt),
        sigma=sigma,
        grid_min=float(grid_min),
        grid_max=float(grid_max),
        n_bins=int(n_bins),
        burnin_fraction=float(burnin_fraction),
        period=float(period) if period is not None else None,
        log_weights=path_log_w,
        apply_burnin=apply_burnin,
        device=device,
    )
    try:
        fes_summary.update(
            reweight_ess_summary(
                rows,
                kbt0=float(kbt),
                tempering_mode=mode,
                normalize_per_replica=bool(normalize_per_replica),
            ),
        )
    except ValueError:
        # MBAR rebuilds each replica's weight from the persisted path statistics,
        # so it does not need the collapsed log_path_weight that the
        # per-replica summary insists on. Losing the side-by-side ESS
        # comparison is not a reason to lose the surface.
        if not (estimator in ("mbar", "opes") and fallback_reason is None):
            raise
    fes_summary["tempering_mode"] = mode
    fes_summary["normalize_per_replica"] = bool(normalize_per_replica)
    fes_summary["estimator"] = "per_replica" if fallback_reason else estimator
    if fallback_reason is not None:
        fes_summary["estimator_fallback_reason"] = fallback_reason
    fes_summary.update(extra)
    if adiabaticity is not None:
        fes_summary["adiabaticity"] = dict(adiabaticity)
    path = Path(out_path)
    atomic_write_json(
        path,
        {
            k: v.tolist() if hasattr(v, "tolist") else v
            for k, v in fes_summary.items()
        },
    )
    return fes_summary


def write_composite_reweight_fes(
    deposit_records: Sequence[DepositRecord],
    multithermal_records: Sequence[MultithermalObservationRecord],
    *,
    kernels: Mapping[int, TorchOPESBias],
    multithermals: Mapping[int, TorchOPESExpanded | None],
    out_path: Path | str,
    cv_index: int,
    kbt: float,
    sigma: float | np.ndarray,
    grid_min: float,
    grid_max: float,
    n_bins: int = 100,
    burnin_fraction: float = 0.1,
    period: float | None = None,
) -> dict[str, Any] | None:
    """Write the composite reference-landscape for local kernel + path-weight V_mt."""
    if not deposit_records:
        return None
    rows = [
        ReplicaCVSample(
            replica_idx=int(rec.replica_idx),
            mc_step=int(rec.mc_step),
            cv=tuple(float(v) for v in rec.cv),
            explore_bias_kbt=0.0,
            walker_idx=int(rec.walker_idx),
        )
        for rec in deposit_records
    ]
    log_w = composite_reference_log_weights(
        deposit_records,
        multithermal_records,
        kernels=kernels,
        multithermals=multithermals,
    )
    fes_summary = compute_replica0_reweight_fes(
        rows,
        cv_index=int(cv_index),
        kbt=float(kbt),
        sigma=sigma,
        grid_min=float(grid_min),
        grid_max=float(grid_max),
        n_bins=int(n_bins),
        burnin_fraction=float(burnin_fraction),
        period=float(period) if period is not None else None,
        log_weights=log_w,
        apply_burnin=True,
    )
    finite = np.isfinite(log_w)
    n_finite = int(np.count_nonzero(finite))
    fes_summary["estimator"] = "opes_composite_score_pt"
    fes_summary["opes_composite_score_pt_n_used"] = n_finite
    atomic_write_json(
        Path(out_path),
        {k: v.tolist() if hasattr(v, "tolist") else v for k, v in fes_summary.items()},
    )
    return fes_summary


def _mbar_fes_kwargs(
    samples: Sequence[Any],
    root: Path,
    *,
    estimator: str,
    replica_ladder: Sequence[dict[str, Any]],
    per_replica_bias_kbt_fn: Any | None = None,
) -> dict[str, Any]:
    """Extra arguments the pooled landscape writer needs under the MBAR estimator.

    Empty under the default estimator, so the per-replica path does no work it
    did not do before. Diagnostics that fail to assemble are dropped rather
    than raised: the writer falls back on its own and records why.
    """
    if estimator != "mbar":
        return {}
    kwargs: dict[str, Any] = {"replica_ladder": list(replica_ladder)}
    if per_replica_bias_kbt_fn is not None:
        kwargs["per_replica_bias_kbt_fn"] = per_replica_bias_kbt_fn
    try:
        kwargs.update(epoch_reweight_inputs(samples, root))
    except Exception as exc:  # noqa: BLE001 — optional diagnostic
        logger.warning("bias epoch inputs unavailable for MBAR landscape: %s", exc)
    return kwargs


#: Journal-replay composite landscape that :func:`_write_pooled_fes_estimators`
#: returns under the key ``"composite"`` next to the pooled estimators.
COMPOSITE_JOURNAL_FES_FILENAME = "composite_journal_reweight_fes.json"


def _estimator_fes_filename(tempering_mode: str | None, estimator: str) -> str:
    """Filename for every key :func:`_write_pooled_fes_estimators` returns.

    ``"composite"`` is not a pooled estimator, so
    :func:`~tps_cofolding.io.landscape_files.pooled_fes_out_path`
    rejects it; resolving it through that function in the checkpoint log loop
    raised and was reported as "Checkpoint pooled landscape failed" even though the
    file had been written.
    """
    if estimator == "composite":
        return COMPOSITE_JOURNAL_FES_FILENAME
    return pooled_fes_out_path(tempering_mode, estimator)


def _write_pooled_fes_estimators(
    samples: Sequence[Any],
    *,
    out_dir: Path,
    fes_cfg: dict[str, Any],
    cv_index: int,
    kbt: float,
    sigma: float,
    tempering_mode: str | None,
    replica_ladder: Sequence[dict[str, Any]],
    run_root: Path,
    bias_sharing: str = "global",
    deposit_journal: Sequence[Any] | None = None,
    multithermal_journal: Sequence[Any] | None = None,
    composite_kernels: Mapping[int, Any] | None = None,
    composite_multithermals: Mapping[int, Any] | None = None,
    per_replica_bias_kbt_fn: Any | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> dict[str, dict[str, Any] | None]:
    """Write one pooled reweighted landscape JSON per configured estimator.

    ``should_stop`` is polled between estimators; once it returns true the
    remaining ones are skipped (and reported as ``None``) so a stop signal is
    not held up by diagnostics the checkpoint itself does not need.
    """
    written: dict[str, dict[str, Any] | None] = {}
    grid_min = float(fes_cfg.get("grid_min", -3.14))
    grid_max = float(fes_cfg.get("grid_max", 3.14))
    period = float(fes_cfg["period"]) if fes_cfg.get("period") is not None else None
    for estimator in resolve_fes_estimators(fes_cfg):
        if should_stop is not None and should_stop():
            logger.info("Stop signal: skipping pooled landscape estimator %s", estimator)
            written[estimator] = None
            continue
        fes_name = pooled_fes_out_path(tempering_mode, estimator)
        try:
            summary = write_pooled_reweight_fes(
                samples,
                out_path=out_dir / fes_name,
                cv_index=cv_index,
                kbt=float(kbt),
                sigma=sigma,
                grid_min=grid_min,
                grid_max=grid_max,
                n_bins=int(fes_cfg.get("n_bins", 100)),
                burnin_fraction=float(fes_cfg.get("burnin_fraction", 0.1)),
                period=period,
                tempering_mode=tempering_mode,
                normalize_per_replica=should_normalize_per_replica(tempering_mode),
                estimator=estimator,
                bias_sharing=bias_sharing,
                **_mbar_fes_kwargs(
                    samples,
                    run_root,
                    estimator=estimator,
                    replica_ladder=replica_ladder,
                    per_replica_bias_kbt_fn=per_replica_bias_kbt_fn,
                ),
            )
        except Exception as exc:  # noqa: BLE001 — diagnostic only
            logger.warning("Pooled landscape (%s) failed: %s", estimator, exc)
            summary = None
        written[estimator] = summary
    if should_stop is not None and should_stop():
        return written
    if deposit_journal and composite_kernels:
        try:
            period = float(fes_cfg["period"]) if fes_cfg.get("period") is not None else None
            written["composite"] = write_composite_reweight_fes(
                list(deposit_journal),
                list(multithermal_journal or ()),
                kernels=composite_kernels,
                multithermals=composite_multithermals or {},
                out_path=out_dir / COMPOSITE_JOURNAL_FES_FILENAME,
                cv_index=cv_index,
                kbt=float(kbt),
                sigma=sigma,
                grid_min=float(fes_cfg.get("grid_min", -3.14)),
                grid_max=float(fes_cfg.get("grid_max", 3.14)),
                n_bins=int(fes_cfg.get("n_bins", 100)),
                burnin_fraction=float(fes_cfg.get("burnin_fraction", 0.1)),
                period=period,
            )
        except Exception as exc:  # noqa: BLE001 — diagnostic only
            logger.warning("Composite journal landscape failed: %s", exc)
            written["composite"] = None
    return written


def _composite_fes_kwargs(state: Any) -> dict[str, Any]:
    """Journal + per-replica composite leaves for checkpoint/end landscape writers."""
    kernels: dict[int, Any] = {}
    multithermals: dict[int, Any] = {}
    composites: dict[int, Any] = {}
    for slot, rep in enumerate(getattr(state, "replicas", ())):
        composite = as_composite_bias(getattr(rep, "explore_bias", None))
        if composite is None:
            continue
        rid = int(rep.group_idx) if getattr(rep, "group_idx", None) is not None else slot
        composites[rid] = composite
        kernels[rid] = composite.kernel
        multithermals[rid] = composite.multithermal
    kwargs: dict[str, Any] = {
        "deposit_journal": getattr(state, "deposit_journal", None),
        "multithermal_journal": getattr(state, "multithermal_journal", None),
        "composite_kernels": kernels or None,
        "composite_multithermals": multithermals,
    }
    samples = getattr(state, "all_replica_samples", None) or getattr(state, "replica0_samples", None)
    if composites and samples:
        kwargs["per_replica_bias_kbt_fn"] = per_replica_composite_bias_kbt_fn(
            composites,
            samples,
        )
    return kwargs

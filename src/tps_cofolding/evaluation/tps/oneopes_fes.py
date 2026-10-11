"""Replica-0 reweighted FES helpers for replica-exchange studies."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from tps_cofolding.physics.bias.opes_postprocess.fes_reweight import (
    delta_f_between_basins_1d,
    effective_sample_size_np,
    fes_reweight_block_average,
    fes_reweight_grid,
    fes_reweight_grid_kbt,
)
from tps_cofolding.physics.mbar import resolve_mbar_device
from tps_cofolding.evaluation.tps.replica_config import PATH_TEMPERING_MODES
from tps_cofolding.physics.bias.opes_postprocess.fes_state import meshgrid_2d
from tps_cofolding.physics.tilt import PathStatSums
from tps_cofolding.utils.atomic_json import atomic_write_json

__all__ = [
    "Replica0Sample",
    "PathStatArrays",
    "ReplicaCVSample",
    "path_stat_arrays",
    "compute_replica0_reweight_fes",
    "compute_samples_reweight_fes_2d",
    "filter_replica_samples",
    "has_noise_tempering_metadata",
    "has_score_tempering_metadata",
    "mbar_analysis_log_weights",
    "normalize_log_weights_per_replica",
    "per_replica_composite_bias_kbt_fn",
    "OPES_POOLING_POLICIES",
    "pooled_fes_filename",
    "pooled_fes_out_path",
    "resolve_fes_estimators",
    "resolve_pooling_policy",
    "CompositeReplicaEssCut",
    "choose_replica_max_from_ess_curve",
    "max_replica_idx_for_pooled_ess",
    "pooled_ess_curve_over_replica_prefix",
    "pooled_ess_curve_over_walker_prefix",
    "pooled_ess_over_n_from_log_weights",
    "reweight_ess_summary",
    "reweight_log_weights_for_samples",
    "reweight_log_weights_pooled",
    "samples_to_arrays",
    "should_normalize_per_replica",
    "write_pooled_reweight_fes",
]

#: Pooled reweight-FES filename per resolved preset. Aliases keep old dumps
#: loading: ``fdt_tempering`` is the same seed law as ``noise``.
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
#: multi-rung ensemble to reconstruct.
REPLICA0_FES_FILENAME = "replica0_reweight_fes.json"


#: Path-summed joint-tempering statistics carried on a sample. Present only
#: for runs started after these were persisted; ``None`` on older data.
PATH_STAT_FIELDS = (
    "path_eps_quadratic",
    "path_score_linear",
    "path_score_quadratic",
    "path_noise_dof",
)


@dataclass(frozen=True)
class ReplicaCVSample:
    """One replica terminal-CV observation (any replica index).

    ``replica_idx`` is a *ladder rung*, never a walker. Under
    ``replicas.mode: mw`` a rung carries several walkers that all sample the
    identical target, so they must land on one MBAR state: giving each walker
    its own state would hand the solver duplicate reduced-potential rows and a
    singular objective. ``walker_idx`` records which walker produced the row,
    for provenance only.
    """

    replica_idx: int
    mc_step: int
    cv: tuple[float, ...]
    explore_bias_kbt: float
    log_path_weight: float | None = None
    replica_score_scale: float | None = None
    tempering_mode: str | None = None
    frozen_bias_kbt: float | None = None
    clash_count: float | None = None
    mean_plddt: float | None = None
    ligand_iptm: float | None = None
    path_eps_quadratic: float | None = None
    path_score_linear: float | None = None
    path_score_quadratic: float | None = None
    path_noise_dof: float | None = None
    walker_idx: int = 0
    multithermal_bias_kbt: float | None = None
    kernel_bias_kbt: float | None = None
    frozen_total_bias_kbt: float | None = None

    @property
    def stat_sums(self) -> PathStatSums | None:
        """Sufficient statistics for rescoring this sample at any rung."""
        if self.path_score_linear is None or self.path_score_quadratic is None:
            return None
        return PathStatSums(
            eps_quadratic=float(self.path_eps_quadratic or 0.0),
            linear=float(self.path_score_linear),
            quadratic=float(self.path_score_quadratic),
            noise_dof=float(self.path_noise_dof or 0.0),
        )


@dataclass(frozen=True)
class Replica0Sample:
    """One base-rung observation for paper-style reweighting.

    Under ``replicas.mode: mw`` the base rung has several walkers, and every one
    of them samples the base law, so all of them belong in this stream.
    ``walker_idx`` says which one this row came from.
    """

    mc_step: int
    cv: tuple[float, ...]
    explore_bias_kbt: float
    log_path_weight: float | None = None
    replica_score_scale: float | None = None
    tempering_mode: str | None = None
    frozen_bias_kbt: float | None = None
    clash_count: float | None = None
    mean_plddt: float | None = None
    ligand_iptm: float | None = None
    path_eps_quadratic: float | None = None
    path_score_linear: float | None = None
    path_score_quadratic: float | None = None
    path_noise_dof: float | None = None
    walker_idx: int = 0
    multithermal_bias_kbt: float | None = None
    kernel_bias_kbt: float | None = None
    frozen_total_bias_kbt: float | None = None


def _opt_float(value: Any) -> float | None:
    return None if value is None else float(value)


@dataclass(frozen=True)
class PathStatArrays:
    """Column-major path statistics ``(E, L, Q, D)`` of many samples.

    ``valid`` is true where the row has the two drift statistics, exactly the
    condition under which its ``stat_sums`` property is not ``None``; the
    other rows hold zeros so vectorised rescoring can run over the whole
    array and mask afterwards.
    """

    eps_quadratic: np.ndarray
    linear: np.ndarray
    quadratic: np.ndarray
    noise_dof: np.ndarray
    valid: np.ndarray


def path_stat_arrays(rows: Sequence[Any]) -> PathStatArrays:
    """Stack the ``path_*`` fields of ``rows`` into arrays (``None`` -> 0).

    Works for any record carrying :data:`PATH_STAT_FIELDS`
    (:class:`ReplicaCVSample`, journal deposit records).
    """
    n = len(rows)
    cols = {name: np.zeros(n, dtype=np.float64) for name in PATH_STAT_FIELDS}
    valid = np.zeros(n, dtype=bool)
    for i, row in enumerate(rows):
        lin = row.path_score_linear
        quad = row.path_score_quadratic
        if lin is None or quad is None:
            continue
        valid[i] = True
        cols["path_score_linear"][i] = float(lin)
        cols["path_score_quadratic"][i] = float(quad)
        eps = row.path_eps_quadratic
        if eps is not None:
            cols["path_eps_quadratic"][i] = float(eps)
        dof = row.path_noise_dof
        if dof is not None:
            cols["path_noise_dof"][i] = float(dof)
    return PathStatArrays(
        eps_quadratic=cols["path_eps_quadratic"],
        linear=cols["path_score_linear"],
        quadratic=cols["path_score_quadratic"],
        noise_dof=cols["path_noise_dof"],
        valid=valid,
    )


def filter_replica_samples(
    samples: Sequence[ReplicaCVSample | Replica0Sample | dict[str, Any]],
    *,
    replica_idx: int | None = None,
) -> list[ReplicaCVSample]:
    """Return :class:`ReplicaCVSample` rows, optionally filtered by replica."""
    out: list[ReplicaCVSample] = []
    for item in samples:
        if isinstance(item, ReplicaCVSample):
            row = item
        elif isinstance(item, Replica0Sample):
            row = ReplicaCVSample(
                replica_idx=0,
                mc_step=item.mc_step,
                cv=item.cv,
                explore_bias_kbt=item.explore_bias_kbt,
                log_path_weight=item.log_path_weight,
                replica_score_scale=item.replica_score_scale,
                tempering_mode=item.tempering_mode,
                frozen_bias_kbt=item.frozen_bias_kbt,
                clash_count=item.clash_count,
                mean_plddt=item.mean_plddt,
                ligand_iptm=item.ligand_iptm,
                walker_idx=int(item.walker_idx),
                multithermal_bias_kbt=item.multithermal_bias_kbt,
                kernel_bias_kbt=item.kernel_bias_kbt,
                frozen_total_bias_kbt=item.frozen_total_bias_kbt,
                **{name: getattr(item, name) for name in PATH_STAT_FIELDS},
            )
        elif isinstance(item, dict):
            lpw = item.get("log_path_weight")
            rss = item.get("replica_score_scale")
            tm = item.get("tempering_mode")
            fb = item.get("frozen_bias_kbt")
            cc = item.get("clash_count")
            mp = item.get("mean_plddt")
            li = item.get("ligand_iptm")
            row = ReplicaCVSample(
                replica_idx=int(item.get("replica_idx", 0)),
                mc_step=int(item["mc_step"]),
                cv=tuple(float(v) for v in item["cv"]),
                explore_bias_kbt=float(item["explore_bias_kbt"]),
                log_path_weight=float(lpw) if lpw is not None else None,
                replica_score_scale=float(rss) if rss is not None else None,
                tempering_mode=str(tm) if tm is not None else None,
                frozen_bias_kbt=float(fb) if fb is not None else None,
                clash_count=float(cc) if cc is not None else None,
                mean_plddt=float(mp) if mp is not None else None,
                ligand_iptm=float(li) if li is not None else None,
                walker_idx=int(item.get("walker_idx", 0)),
                multithermal_bias_kbt=_opt_float(item.get("multithermal_bias_kbt")),
                kernel_bias_kbt=_opt_float(item.get("kernel_bias_kbt")),
                frozen_total_bias_kbt=_opt_float(item.get("frozen_total_bias_kbt")),
                **{name: _opt_float(item.get(name)) for name in PATH_STAT_FIELDS},
            )
        else:
            continue
        if replica_idx is None or row.replica_idx == replica_idx:
            out.append(row)
    return out


def samples_to_arrays(
    samples: (
        tuple[Replica0Sample | ReplicaCVSample, ...]
        | list[Replica0Sample | ReplicaCVSample]
        | Sequence[ReplicaCVSample | Replica0Sample | dict[str, Any]]
    ),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(times, cv, bias_kbt)`` arrays from replica CV samples."""
    rows = filter_replica_samples(list(samples))
    if not rows:
        return (
            np.empty(0, dtype=np.float64),
            np.empty((0, 0), dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )
    times = np.asarray([s.mc_step for s in rows], dtype=np.float64)
    cv = np.asarray([s.cv for s in rows], dtype=np.float64)
    if cv.ndim == 1:
        cv = cv.reshape(-1, 1)
    bias = np.asarray([s.explore_bias_kbt for s in rows], dtype=np.float64)
    return times, cv, bias


def has_score_tempering_metadata(
    samples: Sequence[ReplicaCVSample | Replica0Sample | dict[str, Any]],
) -> bool:
    """True when every sample is tagged as score tempering with path weights."""
    rows = filter_replica_samples(samples)
    if not rows:
        return False
    return all(
        row.tempering_mode == "score_tempering"
        and row.log_path_weight is not None
        and row.replica_score_scale is not None
        for row in rows
    )


def has_noise_tempering_metadata(
    samples: Sequence[ReplicaCVSample | Replica0Sample | dict[str, Any]],
) -> bool:
    """True when every sample is tagged as noise tempering with path weights."""
    rows = filter_replica_samples(samples)
    if not rows:
        return False
    return all(
        row.tempering_mode == "noise_tempering_edm"
        and row.log_path_weight is not None
        for row in rows
    )


def _resolve_tempering_mode(
    rows: Sequence[ReplicaCVSample],
) -> str | None:
    modes = {row.tempering_mode for row in rows if row.tempering_mode}
    if len(modes) > 1:
        raise ValueError(f"mixed tempering modes in samples: {sorted(modes)}")
    return next(iter(modes)) if modes else None


def _reweight_mode_label(rows: Sequence[ReplicaCVSample]) -> str:
    """Mode name to report in FES metadata for a set of samples."""
    if has_score_tempering_metadata(rows):
        return "score_tempering"
    if has_noise_tempering_metadata(rows):
        return "noise_tempering_edm"
    mode = _resolve_tempering_mode(rows)
    if mode in PATH_TEMPERING_MODES and all(
        row.log_path_weight is not None for row in rows
    ):
        return str(mode)
    return "cv_tempering"


def should_normalize_per_replica(tempering_mode: str | None) -> bool:
    """Whether pooling across rungs needs each replica's mass equalized.

    Per-walker (per-replica) SNIS is the primary FES estimator: it is
    consistent on the frozen-head timescale. The pooled number is kept as a
    head-mixing diagnostic. True for every mode in
    :data:`PATH_TEMPERING_MODES`. Those rungs sample different path laws, so
    their weights carry rung-specific normalization offsets that would
    otherwise let one rung own the pooled estimate. Modes that differ only
    through the bias share a single law and must not be renormalized, which
    would discard their real relative weights.
    """
    return tempering_mode in PATH_TEMPERING_MODES


#: Explicit direct-reweighting pooling policies. ``"opes_global"`` and
#: ``"opes_r0"`` are the statistically valid self-normalized-importance-
#: sampling (SNIS) readings for, respectively, a shared-bias and a per-group
#: ladder; ``"equal_rung_legacy"`` is the old default, retained only as a
#: clearly labeled diagnostic (see :func:`resolve_pooling_policy`).
OPES_POOLING_POLICIES = ("opes_global", "opes_r0", "equal_rung_legacy")


def resolve_pooling_policy(
    tempering_mode: str | None,
    *,
    bias_sharing: str = "global",
) -> str:
    """Return the statistically valid SNIS pooling policy for a ladder.

    Every :data:`PATH_TEMPERING_MODES` ladder with ``bias_sharing="global"``
    runs one shared OPES kernel set across the whole ladder -- rungs differ
    only through their ``(gamma, c, bias_scale)`` -- so a single global
    self-normalization over every rung's raw Girsanov weight is a valid
    direct estimator: ``"opes_global"``. Independent per-group kernels
    (``bias_sharing="per_group"``, including paper OneOPES with
    ``preset: score`` plus walker multiplicity) have no such common
    normalizer across rungs (only within a group), so pooling naively there
    just hands whichever rung sampled the least-visited region the same
    total mass as the rung that carried the run -- the "equal-rung prior"
    this module used to apply everywhere. The correct direct estimator in
    that case restricts to the untempered group's own samples:
    ``"opes_r0"``, textbook single-state OPES SNIS. Bias-only modes (not in
    :data:`PATH_TEMPERING_MODES`) never pool across rungs at all, so they
    get ``"none"``.
    """
    if tempering_mode not in PATH_TEMPERING_MODES:
        return "none"
    if str(bias_sharing).strip().lower() == "per_group":
        return "opes_r0"
    return "opes_global"


def _post_burnin_indices(
    rows: Sequence[ReplicaCVSample],
    *,
    burnin_fraction: float,
) -> list[int]:
    """Indices surviving each rung's own ``mc_step``-ordered burn-in cut.

    Positional slicing of the pooled sequence is only correct when storage
    order happens to lay out one rung's full trajectory after another.
    Interleaved collection order (round-major, rung-minor) is the common case
    and would otherwise burn the wrong fraction of a given rung's history.
    """
    by_replica: dict[int, list[int]] = {}
    for i, row in enumerate(rows):
        by_replica.setdefault(int(row.replica_idx), []).append(i)
    kept: list[int] = []
    for indices in by_replica.values():
        ordered = sorted(indices, key=lambda i: rows[i].mc_step)
        n = len(ordered)
        start = min(n, max(0, int(math.ceil(float(burnin_fraction) * n))))
        kept.extend(ordered[start:])
    kept.sort()
    return kept


def reweight_log_weights_pooled(
    samples: Sequence[ReplicaCVSample | Replica0Sample | dict[str, Any]],
    *,
    kbt0: float,
    policy: str,
    tempering_mode: str | None = None,
    bias_scale_by_replica: Mapping[int, float] | None = None,
    burnin_fraction: float = 0.0,
) -> np.ndarray:
    """Full-length pooled log-weights under an explicit, named policy.

    ``policy`` must be one of :data:`OPES_POOLING_POLICIES`; use
    :func:`resolve_pooling_policy` to pick the statistically valid one for a
    ladder's bias topology rather than guessing. Every burned-in or
    (under ``"opes_r0"``) non-base-rung sample gets ``-inf``, not a small
    finite weight, so it is excluded from any downstream ``logsumexp`` or ESS
    rather than merely down-weighted.

    Burn-in is applied by each rung's own ``mc_step`` order (see
    :func:`_post_burnin_indices`), not by position in ``samples``.
    """
    rows = filter_replica_samples(samples)
    n = len(rows)
    log_w = np.full(n, -np.inf, dtype=np.float64)
    if n == 0:
        return log_w
    mode = tempering_mode or _resolve_tempering_mode(rows)
    kept_idx = _post_burnin_indices(rows, burnin_fraction=burnin_fraction)
    kept_rows = [rows[i] for i in kept_idx]
    if not kept_rows:
        return log_w
    raw = reweight_log_weights_for_samples(
        kept_rows,
        kbt0=float(kbt0),
        tempering_mode=mode,
        normalize_per_replica=False,
        bias_scale_by_replica=bias_scale_by_replica,
    )
    if policy == "opes_global":
        for i, value in zip(kept_idx, raw):
            log_w[i] = value
    elif policy == "opes_r0":
        for i, row, value in zip(kept_idx, kept_rows, raw):
            if int(row.replica_idx) == 0:
                log_w[i] = value
    elif policy == "equal_rung_legacy":
        ridx = np.asarray([int(r.replica_idx) for r in kept_rows], dtype=np.int64)
        normalized = normalize_log_weights_per_replica(raw, ridx)
        for i, value in zip(kept_idx, normalized):
            log_w[i] = value
    else:
        raise ValueError(
            f"policy must be one of {OPES_POOLING_POLICIES}; got {policy!r}",
        )
    return log_w


def pooled_fes_filename(tempering_mode: str | None) -> str:
    """Canonical reweight-FES filename for a replica mode.

    Bias-only modes get :data:`REPLICA0_FES_FILENAME` because they have no
    pooled multi-rung ensemble to write.
    """
    return _POOLED_FES_FILENAMES.get(str(tempering_mode), REPLICA0_FES_FILENAME)


def resolve_fes_estimators(fes_cfg: Mapping[str, Any] | None) -> list[str]:
    """Return ordered FES estimators from ``study.fes`` (default per-replica only)."""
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
    """Checkpoint/run-root filename for a pooled reweight FES JSON."""
    base = pooled_fes_filename(tempering_mode)
    if estimator == "per_replica":
        return base
    if estimator in ("mbar", "opes"):
        stem, ext = base.rsplit(".", 1)
        return f"{stem}_{estimator}.{ext}"
    raise ValueError(
        f"pooled_fes_out_path supports 'per_replica', 'mbar', or 'opes'; got {estimator!r}",
    )


def normalize_log_weights_per_replica(
    log_weights: np.ndarray,
    replica_indices: np.ndarray | Sequence[int],
) -> np.ndarray:
    """Subtract per-replica ``logsumexp`` so each replica has unit total weight.

    Naive concatenation of tempered replicas multiplies independent weight
    variances. Equalizing replica mass recovers a pooled estimator that does
    not let one rung dominate via an absolute free-energy offset.
    """
    log_w = np.asarray(log_weights, dtype=np.float64).reshape(-1)
    ridx = np.asarray(replica_indices, dtype=np.int64).reshape(-1)
    if log_w.shape[0] != ridx.shape[0]:
        raise ValueError(
            f"log_weights length {log_w.shape[0]} != replica_indices {ridx.shape[0]}",
        )
    if log_w.size == 0:
        return log_w.copy()
    out = log_w.copy()
    for rid in np.unique(ridx):
        mask = ridx == rid
        block = out[mask]
        out[mask] = block - float(np.logaddexp.reduce(block))
    return out


def reweight_log_weights_for_samples(
    samples: Sequence[ReplicaCVSample | Replica0Sample | dict[str, Any]],
    *,
    kbt0: float,
    tempering_mode: str | None = None,
    normalize_per_replica: bool = False,
    bias_scale_by_replica: Mapping[int, float] | None = None,
) -> np.ndarray:
    """Log-weights for unbiased sampling at base temperature ``kbt0``.

    Score/noise path reweighting uses ``explore_bias_kbt + log_path_weight``;
    ``kbt0`` is retained for call-site compatibility.

    ``explore_bias_kbt``/``frozen_bias_kbt`` are recorded *unscaled* -- a rung
    with ``bias_scale = s`` actually sampled under ``e^{-beta s V}``, so
    undoing it needs ``+beta s V``, not ``+beta V`` (see
    :mod:`tests.test_bias_scale_reweighting`). Pass ``bias_scale_by_replica``
    (``replica_idx -> s``, from
    :func:`~tps_cofolding.evaluation.tps.replica_config.resolved_replica_ladder`)
    to apply that correction; omitting it reproduces the legacy (uncorrected)
    weights for call sites that have not opted in.

    When ``normalize_per_replica`` is true (recommended for pooled score/noise
    FES), each replica's weights are shifted by ``-logsumexp`` so every rung
    contributes unit total mass before pooling.
    """
    if float(kbt0) <= 0.0:
        raise ValueError(f"kbt0 must be positive; got {kbt0}")
    rows = filter_replica_samples(samples)
    if not rows:
        return np.empty(0, dtype=np.float64)
    mode = tempering_mode or _resolve_tempering_mode(rows)
    scale_by_replica = bias_scale_by_replica or {}

    def _scale(replica_idx: int) -> float:
        return float(scale_by_replica.get(int(replica_idx), 1.0))

    if mode in PATH_TEMPERING_MODES:
        weights: list[float] = []
        for row in rows:
            if row.log_path_weight is None:
                # An untempered base rung legitimately carries no weight; every
                # other tempered rung must.
                scale = row.replica_score_scale
                base_rung = mode in {"score", "score_tempering", "mw"} and (
                    scale is None or abs(float(scale) - 1.0) <= 1e-12
                )
                if not base_rung:
                    raise ValueError(
                        f"{mode} sample missing log_path_weight"
                        + (f" for non-base replica (score_scale={scale})" if scale is not None else ""),
                    )
            path_w = 0.0 if row.log_path_weight is None else float(row.log_path_weight)
            # Prefer static frozen bias for production reweighting when present.
            if row.frozen_total_bias_kbt is not None:
                bias_kbt = float(row.frozen_total_bias_kbt)
                mt_kbt = 0.0
            else:
                bias_kbt = (
                    float(row.frozen_bias_kbt)
                    if row.frozen_bias_kbt is not None
                    else float(row.explore_bias_kbt)
                )
                mt_kbt = float(row.multithermal_bias_kbt or 0.0)
            weights.append(_scale(row.replica_idx) * bias_kbt + mt_kbt + path_w)
        log_w = np.asarray(weights, dtype=np.float64)
    else:
        log_w = np.asarray(
            [
                _scale(row.replica_idx)
                * (
                    float(row.frozen_bias_kbt)
                    if row.frozen_bias_kbt is not None
                    else float(row.explore_bias_kbt)
                )
                for row in rows
            ],
            dtype=np.float64,
        )
    if normalize_per_replica and mode in PATH_TEMPERING_MODES:
        ridx = np.asarray([int(row.replica_idx) for row in rows], dtype=np.int64)
        log_w = normalize_log_weights_per_replica(log_w, ridx)
    return log_w


def reweight_ess_summary(
    samples: Sequence[ReplicaCVSample | Replica0Sample | dict[str, Any]],
    *,
    kbt0: float,
    tempering_mode: str | None = None,
    normalize_per_replica: bool = True,
) -> dict[str, float | int]:
    """Report pooled vs replica-0 ESS/n (raw and optionally normalized)."""
    rows = filter_replica_samples(samples)
    if not rows:
        return {
            "n_pooled": 0,
            "n_replica0": 0,
            "ess_over_n_pooled": float("nan"),
            "ess_over_n_pooled_raw": float("nan"),
            "ess_over_n_replica0": float("nan"),
        }
    raw = reweight_log_weights_for_samples(
        rows,
        kbt0=float(kbt0),
        tempering_mode=tempering_mode,
        normalize_per_replica=False,
    )
    pooled = (
        normalize_log_weights_per_replica(
            raw,
            np.asarray([int(r.replica_idx) for r in rows], dtype=np.int64),
        )
        if normalize_per_replica
        else raw
    )
    r0_mask = np.asarray([int(r.replica_idx) == 0 for r in rows], dtype=bool)
    r0 = raw[r0_mask]

    def _ess_over_n(log_w: np.ndarray) -> float:
        if log_w.size == 0:
            return float("nan")
        shifted = log_w - float(np.max(log_w))
        w = np.exp(np.clip(shifted, -700.0, 0.0))
        ess = effective_sample_size_np(w)
        return float(ess / float(log_w.size))

    return {
        "n_pooled": int(len(rows)),
        "n_replica0": int(np.count_nonzero(r0_mask)),
        "ess_over_n_pooled": _ess_over_n(pooled),
        "ess_over_n_pooled_raw": _ess_over_n(raw),
        "ess_over_n_replica0": _ess_over_n(r0),
    }


def pooled_ess_over_n_from_log_weights(log_weights: np.ndarray) -> float:
    """ESS/N on finite pooled SNIS log-weights (``-inf`` rows excluded)."""
    logw = np.asarray(log_weights, dtype=np.float64).reshape(-1)
    finite = np.isfinite(logw) & (logw > -1e300)
    kept = logw[finite]
    if kept.size == 0:
        return float("nan")
    shifted = kept - float(np.max(kept))
    weights = np.exp(np.clip(shifted, -700.0, 0.0))
    ess = effective_sample_size_np(weights)
    return float(ess / float(kept.size))


def choose_replica_max_from_ess_curve(
    curve: Sequence[tuple[int, float]],
    *,
    ess_min: float,
) -> int:
    """Largest replica index ``k`` with ``ess_over_n >= ess_min`` on prefix r0..k."""
    floor = float(ess_min)
    best = 0
    for replica_max, ess_over_n in curve:
        if np.isfinite(ess_over_n) and float(ess_over_n) >= floor:
            best = int(replica_max)
    return best


@dataclass(frozen=True)
class CompositeReplicaEssCut:
    """Inclusive replica cap chosen by pooled ESS/N on ladder prefixes."""

    replica_idx_max: int
    ess_over_n: float
    ess_min: float
    hard_max_replica_idx: int | None
    curve: tuple[tuple[int, float, int], ...]  # k, ess/n, n_finite_weights


def pooled_ess_curve_over_replica_prefix(
    samples: Sequence[ReplicaCVSample | Replica0Sample | dict[str, Any]],
    *,
    kbt0: float,
    policy: str,
    tempering_mode: str | None = None,
    bias_scale_by_replica: Mapping[int, float] | None = None,
    burnin_fraction: float = 0.0,
    hard_max_replica_idx: int | None = None,
    stride: int = 1,
) -> tuple[tuple[int, float, int], ...]:
    """Pooled SNIS ``ESS/N`` after including rungs ``r0`` through ``r_k`` (inclusive).

    Each point is ``(max_replica_idx, ess_over_n, n_finite_weights)``. ``stride``
    subsamples the ladder for cheaper sweeps (always includes the final rung).
    """
    rows = filter_replica_samples(samples)
    if not rows:
        return ()
    ladder_max = max(int(row.replica_idx) for row in rows)
    search_max = ladder_max
    if hard_max_replica_idx is not None:
        search_max = min(search_max, int(hard_max_replica_idx))
    step = max(1, int(stride))
    ks = list(range(0, search_max + 1, step))
    if ks[-1] != search_max:
        ks.append(search_max)

    curve_points: list[tuple[int, float, int]] = []
    for k in ks:
        prefix = [row for row in rows if int(row.replica_idx) <= k]
        if not prefix:
            continue
        log_w = reweight_log_weights_pooled(
            prefix,
            kbt0=float(kbt0),
            policy=str(policy),
            tempering_mode=tempering_mode,
            bias_scale_by_replica=bias_scale_by_replica,
            burnin_fraction=float(burnin_fraction),
        )
        finite = np.isfinite(log_w) & (log_w > -1e300)
        n_fin = int(np.count_nonzero(finite))
        ess_n = pooled_ess_over_n_from_log_weights(log_w)
        curve_points.append((k, ess_n, n_fin))
    return tuple(curve_points)


def pooled_ess_curve_over_walker_prefix(
    samples: Sequence[ReplicaCVSample | Replica0Sample | dict[str, Any]],
    *,
    kbt0: float,
    policy: str,
    tempering_mode: str | None = None,
    bias_scale_by_replica: Mapping[int, float] | None = None,
    burnin_fraction: float = 0.0,
    stride: int = 1,
) -> tuple[tuple[int, float, int], ...]:
    """Pooled ``ESS/N`` vs inclusive max ``walker_idx`` (i.i.d. / single-rung parity).

    Points are ``(max_walker_idx, ess_over_n, n_finite_weights)``.
    """
    rows = filter_replica_samples(samples)
    if not rows:
        return ()
    walker_max = max(int(row.walker_idx) for row in rows)
    step = max(1, int(stride))
    ws = list(range(0, walker_max + 1, step))
    if ws[-1] != walker_max:
        ws.append(walker_max)

    curve_points: list[tuple[int, float, int]] = []
    for w_max in ws:
        prefix = [row for row in rows if int(row.walker_idx) <= w_max]
        if not prefix:
            continue
        log_w = reweight_log_weights_pooled(
            prefix,
            kbt0=float(kbt0),
            policy=str(policy),
            tempering_mode=tempering_mode,
            bias_scale_by_replica=bias_scale_by_replica,
            burnin_fraction=float(burnin_fraction),
        )
        finite = np.isfinite(log_w) & (log_w > -1e300)
        n_fin = int(np.count_nonzero(finite))
        ess_n = pooled_ess_over_n_from_log_weights(log_w)
        curve_points.append((w_max, ess_n, n_fin))
    return tuple(curve_points)


def max_replica_idx_for_pooled_ess(
    samples: Sequence[ReplicaCVSample | Replica0Sample | dict[str, Any]],
    *,
    kbt0: float,
    policy: str,
    tempering_mode: str | None = None,
    bias_scale_by_replica: Mapping[int, float] | None = None,
    burnin_fraction: float = 0.0,
    ess_min: float = 0.1,
    hard_max_replica_idx: int | None = None,
) -> CompositeReplicaEssCut:
    """Grow r0..k until adding the next rung would drop pooled ESS/N below ``ess_min``.

    Returns the **largest** prefix index with ``ESS/N >= ess_min`` (always at least
    r0). ``hard_max_replica_idx`` caps the search (plot boards default r9).
    """
    curve_points = list(
        pooled_ess_curve_over_replica_prefix(
            samples,
            kbt0=float(kbt0),
            policy=str(policy),
            tempering_mode=tempering_mode,
            bias_scale_by_replica=bias_scale_by_replica,
            burnin_fraction=float(burnin_fraction),
            hard_max_replica_idx=hard_max_replica_idx,
            stride=1,
        ),
    )
    if not curve_points:
        return CompositeReplicaEssCut(
            replica_idx_max=0,
            ess_over_n=float("nan"),
            ess_min=float(ess_min),
            hard_max_replica_idx=hard_max_replica_idx,
            curve=(),
        )

    ess_curve = [(k, e) for k, e, _n in curve_points]
    chosen = choose_replica_max_from_ess_curve(ess_curve, ess_min=float(ess_min))
    chosen_ess = float("nan")
    for k, ess_n, _n in curve_points:
        if k == chosen:
            chosen_ess = ess_n
            break
    return CompositeReplicaEssCut(
        replica_idx_max=int(chosen),
        ess_over_n=chosen_ess,
        ess_min=float(ess_min),
        hard_max_replica_idx=hard_max_replica_idx,
        curve=tuple(curve_points),
    )


def compute_samples_reweight_fes_2d(
    samples: Sequence[ReplicaCVSample | Replica0Sample | dict[str, Any]],
    *,
    kbt0: float,
    n_bins: int = 100,
    sigma: float | Sequence[float] = 0.2,
    burnin_fraction: float = 0.1,
    mintozero: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Build a 2D reweighted FES over the first two CV dimensions."""
    rows = filter_replica_samples(samples)
    n_total = len(rows)
    if n_total == 0:
        raise ValueError("no samples for 2D reweighting")
    start = min(n_total, max(0, int(math.ceil(float(burnin_fraction) * n_total))))
    rows = rows[start:]
    if not rows:
        raise ValueError(f"burn-in ({burnin_fraction:.0%}) discards all {n_total} samples")

    _, cv, _ = samples_to_arrays(rows)
    if cv.shape[1] < 2:
        raise ValueError("need φ and ψ (or two CVs) for 2D reweighting")

    log_w = reweight_log_weights_for_samples(rows, kbt0=float(kbt0))
    axis = np.linspace(-math.pi, math.pi, int(n_bins))
    flat, shape = meshgrid_2d(axis, axis)
    grid_t = torch.as_tensor(flat, dtype=torch.float64)
    sample_t = torch.as_tensor(cv[:, :2], dtype=torch.float64)
    bias_t = torch.as_tensor(log_w, dtype=torch.float64)
    sig = np.asarray(sigma, dtype=np.float64).reshape(-1)
    if sig.size == 1:
        sig_arr = np.repeat(sig, 2)
    else:
        sig_arr = sig[:2] if sig.size >= 2 else np.repeat(sig[:1], 2)
    sigma_t = torch.as_tensor(sig_arr, dtype=torch.float64)
    period_t = torch.tensor([2.0 * math.pi, 2.0 * math.pi], dtype=torch.float64)
    fes_flat = fes_reweight_grid_kbt(
        grid_t,
        sample_t,
        bias_t,
        sigma_t,
        period=period_t,
        mintozero=mintozero,
    )
    fes = fes_flat.detach().cpu().numpy().reshape(shape)
    w = np.exp(np.clip(log_w, -700.0, 700.0))
    ess = effective_sample_size_np(w)
    return axis, axis, fes, {
        "n_used": int(cv.shape[0]),
        "n_total": n_total,
        "ess": ess,
        "reweight_mode": _reweight_mode_label(rows),
        "kbt0": float(kbt0),
    }


def compute_replica0_reweight_fes(
    samples: tuple[Replica0Sample, ...] | list[Replica0Sample] | Sequence[ReplicaCVSample],
    *,
    cv_index: int,
    kbt: float,
    sigma: float | np.ndarray,
    grid_min: float,
    grid_max: float,
    n_bins: int = 100,
    burnin_fraction: float = 0.1,
    period: float | None = None,
    mintozero: bool = True,
    delta_f_at: float | None = None,
    n_blocks: int | None = None,
    log_weights: np.ndarray | None = None,
    apply_burnin: bool = True,
    device: str | torch.device | None = "auto",
) -> dict[str, Any]:
    """Build 1D reweighted FES over ``cv_index`` (paper replica-0 analysis).

    When ``log_weights`` is provided, it replaces ``explore_bias_kbt`` as the
    reweighting log-factor. Set ``apply_burnin=False`` when ``log_weights``
    already encodes its own (e.g. per-rung ``mc_step``) burn-in cut as
    ``-inf`` entries, so this function does not re-burn a second, positional
    fraction on top of it; ``burnin_fraction`` is still recorded in the
    output either way.
    """
    _, cv, bias_kbt = samples_to_arrays(samples)
    n = cv.shape[0]
    if n == 0:
        raise ValueError("no replica-0 samples for reweighting")
    start = (
        min(n, max(0, int(math.ceil(float(burnin_fraction) * n))))
        if apply_burnin
        else 0
    )
    cv = cv[start:]
    bias_kbt = bias_kbt[start:]
    if log_weights is not None:
        lw = np.asarray(log_weights, dtype=np.float64).ravel()
        if lw.shape[0] != n:
            raise ValueError(
                f"log_weights length {lw.shape[0]} != n_samples {n}",
            )
        bias_kbt = lw[start:]
    if cv.shape[0] == 0:
        raise ValueError(f"burn-in ({burnin_fraction:.0%}) discards all {n} samples")

    col = int(cv_index)
    sample_1d = cv[:, col : col + 1]
    grid = np.linspace(float(grid_min), float(grid_max), int(n_bins))
    torch_device = resolve_mbar_device(device)
    grid_t = torch.as_tensor(grid.reshape(-1, 1), dtype=torch.float64, device=torch_device)
    sample_t = torch.as_tensor(sample_1d, dtype=torch.float64, device=torch_device)
    bias_t = torch.as_tensor(bias_kbt, dtype=torch.float64, device=torch_device)
    sig = np.asarray(sigma, dtype=np.float64).reshape(-1)
    if sig.size == 1:
        sig_arr = sig
    else:
        sig_arr = sig[col : col + 1] if col < sig.size else sig[:1]
    sigma_t = torch.as_tensor(sig_arr, dtype=torch.float64, device=torch_device)
    period_t = None
    if period is not None:
        period_t = torch.as_tensor([float(period)], dtype=torch.float64, device=torch_device)

    fes = fes_reweight_grid(
        grid_t,
        sample_t,
        bias_t,
        sigma_t,
        float(kbt),
        period=period_t,
        mintozero=mintozero,
    )
    fes_kbt = fes_reweight_grid_kbt(
        grid_t,
        sample_t,
        bias_t,
        sigma_t,
        period=period_t,
        mintozero=mintozero,
    )
    w = np.exp(np.clip(bias_kbt, -700.0, 700.0))
    ess = effective_sample_size_np(w)

    out: dict[str, Any] = {
        "grid_cv": grid,
        "fes_kj_mol": fes.detach().cpu().numpy(),
        "fes_kbt": fes_kbt.detach().cpu().numpy(),
        "n_samples": int(cv.shape[0]),
        "n_total": n,
        "burnin_fraction": float(burnin_fraction),
        "effective_sample_size": ess,
        "cv_index": col,
    }
    if delta_f_at is not None:
        out["delta_f_kj_mol"] = delta_f_between_basins_1d(
            grid,
            out["fes_kj_mol"],
            split_at=float(delta_f_at),
            kbt=float(kbt),
        )
    if n_blocks is not None and int(n_blocks) >= 2:
        fes_blk, fes_err, blk_n, blk_ess = fes_reweight_block_average(
            grid_t,
            sample_t,
            bias_t,
            sigma_t,
            float(kbt),
            n_blocks=int(n_blocks),
            period=period_t,
            mintozero=mintozero,
        )
        out["fes_block_avg_kj_mol"] = fes_blk.detach().cpu().numpy()
        out["fes_block_err_kj_mol"] = fes_err.detach().cpu().numpy()
        out["block_n_samples"] = blk_n
        out["block_effective_sample_size"] = blk_ess
        out["n_blocks"] = int(n_blocks)
    return out


def _mbar_pooled_weights(
    rows: Sequence[ReplicaCVSample],
    *,
    burnin_fraction: float,
    replica_ladder: Sequence[Mapping[str, Any]] | None,
    sample_epochs: Sequence[int] | None,
    bias_kbt_fn: Any,
    per_replica_bias_kbt_fn: Any = None,
    backend: str = "auto",
    device: str | None = "auto",
) -> tuple[np.ndarray | None, dict[str, Any], str | None]:
    """Solve MBAR over the retained rows, or explain why it could not be done.

    Burn-in is applied *before* the solve rather than after: MBAR's state
    occupancies ``N_k`` are part of the estimator, so discarded samples must
    not be counted into them.

    Returns
    -------
    tuple
        Full-length log weights (``-inf`` through the burn-in), the diagnostic
        keys to merge into the FES payload, and a fallback reason when the
        solve was not possible.
    """
    # Deferred: mbar_states imports the sample types from this module, so a
    # top-level import here would close the cycle.
    from tps_cofolding.evaluation.tps.mbar_states import (
        MissingPathStatistics,
        solve_pooled_mbar,
    )

    if not replica_ladder:
        return None, {}, "no resolved replica ladder available for MBAR states"

    n = len(rows)
    start = min(n, max(0, int(math.ceil(float(burnin_fraction) * n))))
    kept = rows[start:]
    if not kept:
        return None, {}, f"burn-in ({burnin_fraction:.0%}) discards all {n} samples"
    epochs = None if sample_epochs is None else list(sample_epochs)[start:]

    try:
        result = solve_pooled_mbar(
            kept,
            ladder=replica_ladder,
            sample_epochs=epochs,
            bias_kbt_fn=bias_kbt_fn,
            per_replica_bias_kbt_fn=per_replica_bias_kbt_fn,
            backend=backend,
            device=device,
        )
    except (MissingPathStatistics, ValueError) as exc:
        return None, {}, str(exc)

    log_w = np.full(n, -np.inf, dtype=np.float64)
    log_w[start:] = result.log_weights
    diagnostics = {
        "mbar_free_energies_kbt": result.free_energies.tolist(),
        "mbar_ess_over_n": float(result.ess_over_n),
        "mbar_overlap_min": float(result.overlap_min),
        "mbar_n_states": int(result.states.n_states),
        "mbar_n_samples_per_state": result.states.n_k.astype(int).tolist(),
        "mbar_converged": bool(result.solution.converged),
        "mbar_gradient_norm": float(result.solution.gradient_norm),
    }
    return log_w, diagnostics, None


def mbar_analysis_log_weights(
    rows: Sequence[ReplicaCVSample],
    *,
    replica_ladder: Sequence[Mapping[str, Any]],
    burnin_fraction: float = 0.1,
    sample_epochs: Sequence[int] | None = None,
    bias_kbt_fn: Any = None,
    per_replica_bias_kbt_fn: Any = None,
    backend: str = "auto",
    device: str | None = "auto",
) -> tuple[np.ndarray | None, dict[str, Any], str | None]:
    """Base-measure log weights from the expanded-ensemble / MBAR kernel.

    Uses every rung in ``replica_ladder``. A path-penalty (Q-legal) cut is the
    caller's job: this function does not drop hot rungs. The returned weights
    are the same log-sum-exp kernel used for live deposits.

    Pass ``per_replica_bias_kbt_fn`` (see
    :data:`~tps_cofolding.evaluation.tps.mbar_states.PerReplicaBiasKbtFn`) for
    an ``mw`` ladder with independent per-group kernels; ``bias_kbt_fn`` alone
    assumes one bias shared across every rung and cross-evaluates every state
    at a sample using that sample's own recorded bias, which is only correct
    when the kernels really are shared.
    """
    return _mbar_pooled_weights(
        rows,
        burnin_fraction=float(burnin_fraction),
        replica_ladder=replica_ladder,
        sample_epochs=sample_epochs,
        bias_kbt_fn=bias_kbt_fn,
        per_replica_bias_kbt_fn=per_replica_bias_kbt_fn,
        backend=backend,
        device=device,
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
    """Write canonical pooled (or replica-0) 1-D reweight FES JSON.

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
        ``"mbar"`` solves the multi-state estimator over ``(rung, epoch)``
        states instead; see
        :mod:`tps_cofolding.evaluation.tps.mbar_states`.
    replica_ladder, sample_epochs, bias_kbt_fn, per_replica_bias_kbt_fn :
        MBAR inputs; see
        :func:`~tps_cofolding.evaluation.tps.mbar_states.build_reduced_potential_matrix`.
        Use ``per_replica_bias_kbt_fn`` instead of ``bias_kbt_fn`` for an
        ``mw`` ladder with independent per-group kernels.
        ``replica_ladder`` also supplies each rung's ``bias_scale`` for the
        ``"opes"`` estimator's Girsanov correction. Ignored under the
        per-replica estimator.
    bias_sharing :
        ``"global"`` (default) or ``"per_group"``; only consulted by the
        ``"opes"`` estimator, see :func:`resolve_pooling_policy`.
    adiabaticity :
        Report from
        :func:`~tps_cofolding.evaluation.tps.bias_epochs.adiabaticity_report`,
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
                int(rung["replica_idx"]): float(rung.get("bias_scale", 1.0))
                for rung in replica_ladder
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
        # MBAR rebuilds each rung's weight from the persisted path statistics,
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


def per_replica_composite_bias_kbt_fn(
    composites: Mapping[int, Any],
    samples: Sequence[ReplicaCVSample],
):
    """Cross-evaluate each rung's local kernel + multithermal at every sample.

    ``composites`` is ``replica_idx -> CompositeOpesBias``. The multithermal
    term rescored each row's path sums under that rung's ``(gamma, c)``, so
    every CV row must be paired with *its own* sample. MBAR passes the rows it
    actually used (after filtering and burn-in) as ``rows``; ``samples`` is
    only the fallback for a direct call. Signature matches
    :data:`PerReplicaBiasKbtFn`.
    """

    def _fn(
        replica_idx: int,
        epoch: int,
        cv: np.ndarray,
        rows: Sequence[ReplicaCVSample] | None = None,
    ) -> np.ndarray:
        del epoch
        bias = composites[int(replica_idx)]
        used = samples if rows is None else rows
        # ``cv`` is the (n_samples, n_cv) matrix build_reduced_potential_matrix
        # assembles; the composite's CVValue contract is float | Tensor, so a
        # bare numpy row would otherwise read as a scalar and fail on any
        # multi-CV kernel.
        cv_rows = np.asarray(cv, dtype=np.float64)
        if cv_rows.ndim == 1:
            cv_rows = cv_rows.reshape(-1, 1)
        if int(cv_rows.shape[0]) != len(used):
            raise ValueError(
                f"composite bias callback got {int(cv_rows.shape[0])} CV rows but "
                f"{len(used)} samples; the rows behind the CV matrix must be passed",
            )
        # Batched: one KDE pass per rung and one closed-form path-weight pass,
        # instead of 2N scalar torch calls. A per-row loop here was the
        # multi-hour post-checkpoint stall of every composite cell (MBAR calls
        # this once per rung over every retained sample).
        stats = path_stat_arrays(used)
        kernel = bias.evaluate_kernel_kbt_batch(cv_rows)
        mt = bias.evaluate_multithermal_kbt_from_sums(
            stats.eps_quadratic,
            stats.linear,
            stats.quadratic,
            stats.noise_dof,
            valid=stats.valid,
        )
        return kernel + mt

    return _fn

"""Self-normalised importance sampling (SNIS) log weights, per replica and pooled.

Paper: Eq. (5) [eq:main-target], Eq. (15) [eq:main-path-weight];
SI Alg. S7 [alg:fes-state-reweight].
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence
import numpy as np

from tps_cofolding.reweighting.landscape import effective_sample_size_np
from tps_cofolding.campaign.replicas import PATH_TEMPERING_MODES
from tps_cofolding.tps.samples import Replica0Sample, ReplicaCVSample, filter_replica_samples

__all__ = [
    "normalize_log_weights_per_replica",
    "OPES_POOLING_POLICIES",
    "resolve_pooling_policy",
    "reweight_ess_summary",
    "reweight_log_weights_for_samples",
    "reweight_log_weights_pooled",
    "should_normalize_per_replica",
]


def _resolve_tempering_mode(
    rows: Sequence[ReplicaCVSample],
) -> str | None:
    modes = {row.tempering_mode for row in rows if row.tempering_mode}
    if len(modes) > 1:
        raise ValueError(f"mixed tempering modes in samples: {sorted(modes)}")
    return next(iter(modes)) if modes else None


def should_normalize_per_replica(tempering_mode: str | None) -> bool:
    """Whether pooling across replicas needs each replica's mass equalized.

    Per-walker (per-replica) SNIS is the primary landscape estimator: it is
    consistent on the frozen-head timescale. The pooled number is kept as a
    head-mixing diagnostic. True for every mode in
    :data:`PATH_TEMPERING_MODES`. Those replicas sample different path distributions, so
    their weights carry replica-specific normalization offsets that would
    otherwise let one replica own the pooled estimate. Modes that differ only
    through the bias share a single distribution and must not be renormalized, which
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
    runs one shared OPES kernel set across the whole ladder -- replicas differ
    only through their ``(gamma, c, bias_scale)`` -- so a single global
    self-normalization over every replica's raw Girsanov weight is a valid
    direct estimator: ``"opes_global"``. Independent per-group kernels
    (``bias_sharing="per_group"``, including the per-replica OPES stacks with
    ``preset: score`` plus walker multiplicity) have no such common
    normalizer across replicas (only within a group), so pooling naively there
    just hands whichever replica sampled the least-visited region the same
    total mass as the replica that carried the run -- the "equal-replica prior"
    this module used to apply everywhere. The correct direct estimator in
    that case restricts to the untempered group's own samples:
    ``"opes_r0"``, textbook single-state OPES SNIS. Bias-only modes (not in
    :data:`PATH_TEMPERING_MODES`) never pool across replicas at all, so they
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
    """Indices surviving each replica's own ``mc_step``-ordered burn-in cut.

    Positional slicing of the pooled sequence is only correct when storage
    order happens to lay out one replica's full trajectory after another.
    Interleaved collection order (round-major, replica-minor) is the common case
    and would otherwise burn the wrong fraction of a given replica's history.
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
    (under ``"opes_r0"``) non-base-replica sample gets ``-inf``, not a small
    finite weight, so it is excluded from any downstream ``logsumexp`` or ESS
    rather than merely down-weighted.

    Burn-in is applied by each replica's own ``mc_step`` order (see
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


def normalize_log_weights_per_replica(
    log_weights: np.ndarray,
    replica_indices: np.ndarray | Sequence[int],
) -> np.ndarray:
    """Subtract per-replica ``logsumexp`` so each replica has unit total weight.

    Naive concatenation of tempered replicas multiplies independent weight
    variances. Equalizing replica mass recovers a pooled estimator that does
    not let one replica dominate via an absolute offset of its log normaliser.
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
    """Log importance weights ``beta a_i V_i(s_L) + beta V_{mt,i} + l_i(Omega)`` to the base model.

    Paper: Eq. (5) [eq:main-target], Eq. (15) [eq:main-path-weight], Eq. (19) [eq:main-bias-total];
    SI Alg. S7 [alg:fes-state-reweight].

    Score/noise path reweighting uses ``explore_bias_kbt + log_path_weight``;
    ``kbt0`` is retained for call-site compatibility.

    ``explore_bias_kbt``/``frozen_bias_kbt`` are recorded *unscaled* -- a replica
    with ``bias_scale = s`` actually sampled under ``e^{-beta s V}``, so
    undoing it needs ``+beta s V``, not ``+beta V`` (see
    :mod:`tests.test_bias_scale_reweighting`). Pass ``bias_scale_by_replica``
    (``replica_idx -> s``, from
    :func:`~tps_cofolding.campaign.replicas.resolved_replica_ladder`)
    to apply that correction; omitting it reproduces the legacy (uncorrected)
    weights for call sites that have not opted in.

    When ``normalize_per_replica`` is true (recommended for pooled score/noise
    landscape), each replica's weights are shifted by ``-logsumexp`` so every replica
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
                # An untempered base replica legitimately carries no weight; every
                # other tempered replica must.
                scale = row.replica_score_scale
                base_replica = mode in {"score", "score_tempering", "mw"} and (
                    scale is None or abs(float(scale) - 1.0) <= 1e-12
                )
                if not base_replica:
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

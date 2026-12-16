"""Deposit-height rules on journal records.

Paper: Eq. (12) [eq:main-opes-kde], Eq. (15) [eq:main-path-weight];
SI Alg. S3 [alg:opes-deposit].
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any
import numpy as np

from tps_cofolding.tps.samples import ReplicaCVSample
from tps_cofolding.reweighting.pooled_mbar import mbar_analysis_log_weights
from tps_cofolding.reweighting.snis import normalize_log_weights_per_replica
from tps_cofolding.enhanced.composite.multithermal import TorchOPESExpanded
from tps_cofolding.enhanced.opes.bias import TorchOPESBias
from tps_cofolding.enhanced.tempering.path_weight import joint_tempering_log_weight_from_sums
from tps_cofolding.io.journal import DepositRecord, MultithermalObservationRecord, journal_is_live_bank
from tps_cofolding.reweighting.composite import composite_reference_log_weights

__all__ = [
    "HEIGHT_RULES",
    "journal_height_scales",
]


HEIGHT_RULES = ("vanilla", "path_weight", "snis", "mbar", "equal_rung")


UNBIASED_HEIGHT_RULES = frozenset({"snis", "mbar", "equal_rung"})


_LOG_CLIP = 2000.0


def journal_height_scales(
    records: Sequence[DepositRecord],
    rule: str,
    *,
    multithermal_records: Sequence[MultithermalObservationRecord] | None = None,
    kernels: Mapping[int, TorchOPESBias] | None = None,
    multithermals: Mapping[int, TorchOPESExpanded | None] | None = None,
) -> np.ndarray:
    """Recompute per-deposit heights under ``rule`` without mutating the live bank.

    Paper: Eq. (12) [eq:main-opes-kde], Eq. (15) [eq:main-path-weight];
    SI Alg. S3 [alg:opes-deposit].

    Live-bank snapshots store OPES heights in ``height_scale_live``. Those are
    the vanilla / path-weight values. Unbiased rules (SNIS / MBAR / equal-replica)
    need raw per-deposit path weights and raise on a live-bank journal.

    When ``rule='snis'`` and both ``kernels`` and a multithermal journal are
    given, heights use :func:`composite_reference_log_weights`
    (``a_r βV_kernel + βV_mt + log W``).
    """
    name = str(rule).strip().lower()
    if name not in HEIGHT_RULES:
        raise ValueError(f"unknown height rule {rule!r}; expected one of {HEIGHT_RULES}")
    n = len(records)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if journal_is_live_bank(records):
        if name in UNBIASED_HEIGHT_RULES:
            raise ValueError(
                f"height rule {name!r} cannot reconstruct SNIS/MBAR/equal-replica "
                "weights from a live_bank journal; persist a raw deposit journal"
            )
        return np.asarray(
            [float(rec.height_scale_live or 0.0) for rec in records],
            dtype=np.float64,
        )
    if name == "vanilla":
        return np.ones(n, dtype=np.float64)
    if name == "path_weight":
        return _path_weight_heights(records)
    if name == "snis":
        if kernels is not None and multithermal_records:
            rids = {int(rec.replica_idx) for rec in records}
            if rids <= {int(key) for key in kernels}:
                return _softmax(
                    composite_reference_log_weights(
                        records,
                        multithermal_records,
                        kernels=kernels,
                        multithermals=multithermals or {},
                    ),
                )
        return _softmax(_snis_logits(records))
    if name == "equal_rung":
        return _equal_replica_heights(records)
    return _mbar_heights(records)


def _path_log_weight(rec: DepositRecord) -> float:
    if rec.log_path_weight is not None:
        return float(rec.log_path_weight)
    sums = rec.stat_sums
    if sums is None:
        return float("-inf")
    return float(
        joint_tempering_log_weight_from_sums(
            sums,
            score_scale=float(rec.score_scale),
            noise_scale=float(rec.noise_scale),
        ),
    )


def _stable_exp(logits: np.ndarray) -> np.ndarray:
    finite = np.isfinite(logits)
    out = np.zeros_like(logits)
    if not finite.any():
        return out
    shifted = logits.astype(np.float64, copy=True)
    shifted[finite] = shifted[finite] - float(np.max(shifted[finite]))
    shifted = np.clip(shifted, -_LOG_CLIP, _LOG_CLIP)
    out[finite] = np.exp(shifted[finite])
    return out


def _softmax(logits: np.ndarray) -> np.ndarray:
    weights = _stable_exp(logits)
    total = float(weights.sum())
    if total <= 0.0:
        return np.zeros_like(weights)
    return weights / total


def _path_weight_heights(records: Sequence[DepositRecord]) -> np.ndarray:
    heights = np.zeros(len(records), dtype=np.float64)
    by_step: dict[int, list[int]] = {}
    for idx, rec in enumerate(records):
        by_step.setdefault(int(rec.mc_step), []).append(idx)
    for idxs in by_step.values():
        logits = np.asarray([_path_log_weight(records[i]) for i in idxs], dtype=np.float64)
        heights[idxs] = _stable_exp(logits)
    return heights


def _equal_replica_heights(records: Sequence[DepositRecord]) -> np.ndarray:
    """SNIS logits, then per-replica unit mass, then one global softmax."""
    ridx = np.asarray([int(rec.replica_idx) for rec in records], dtype=np.int64)
    return _softmax(normalize_log_weights_per_replica(_snis_logits(records), ridx))


def _snis_logits(records: Sequence[DepositRecord]) -> np.ndarray:
    """Path-Girsanov + scaled explore bias + V_mt."""
    return np.asarray(
        [
            _path_log_weight(rec)
            + float(rec.bias_scale) * float(rec.explore_bias_kbt)
            + float(rec.multithermal_bias_kbt or 0.0)
            for rec in records
        ],
        dtype=np.float64,
    )


def _record_to_sample(rec: DepositRecord) -> ReplicaCVSample:
    return ReplicaCVSample(
        replica_idx=int(rec.replica_idx),
        mc_step=int(rec.mc_step),
        cv=tuple(float(v) for v in rec.cv),
        explore_bias_kbt=float(rec.explore_bias_kbt),
        log_path_weight=rec.log_path_weight,
        replica_score_scale=float(rec.score_scale),
        path_eps_quadratic=rec.path_eps_quadratic,
        path_score_linear=rec.path_score_linear,
        path_score_quadratic=rec.path_score_quadratic,
        path_noise_dof=rec.path_noise_dof,
        walker_idx=int(rec.walker_idx),
        multithermal_bias_kbt=rec.multithermal_bias_kbt,
        kernel_bias_kbt=rec.kernel_bias_kbt,
    )


def _ladder_from_records(records: Sequence[DepositRecord]) -> list[dict[str, Any]]:
    seen: dict[int, dict[str, Any]] = {}
    for rec in records:
        idx = int(rec.replica_idx)
        if idx in seen:
            continue
        seen[idx] = {
            "replica_idx": idx,
            "gamma": float(rec.score_scale),
            "c": float(rec.noise_scale),
            "bias_scale": float(rec.bias_scale),
        }
    return [seen[idx] for idx in sorted(seen)]


def _mbar_heights(records: Sequence[DepositRecord]) -> np.ndarray:
    log_w, _diag, fallback = mbar_analysis_log_weights(
        [_record_to_sample(rec) for rec in records],
        replica_ladder=_ladder_from_records(records),
        burnin_fraction=0.0,
    )
    if log_w is None or fallback:
        return _softmax(_snis_logits(records))
    return _softmax(np.asarray(log_w, dtype=np.float64))

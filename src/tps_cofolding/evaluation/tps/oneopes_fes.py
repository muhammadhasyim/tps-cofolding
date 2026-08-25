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
from tps_cofolding.evaluation.tps.replica_config import PATH_TEMPERING_MODES
from tps_cofolding.physics.bias.opes_postprocess.fes_state import meshgrid_2d
from tps_cofolding.physics.tilt import PathStatSums
from tps_cofolding.utils.atomic_json import atomic_write_json

__all__ = [
    "Replica0Sample",
    "ReplicaCVSample",
    "compute_replica0_reweight_fes",
    "compute_samples_reweight_fes_2d",
    "filter_replica_samples",
    "has_noise_tempering_metadata",
    "has_score_tempering_metadata",
    "normalize_log_weights_per_replica",
    "pooled_fes_filename",
    "pooled_fes_out_path",
    "resolve_fes_estimators",
    "reweight_ess_summary",
    "reweight_log_weights_for_samples",
    "samples_to_arrays",
    "should_normalize_per_replica",
    "write_pooled_reweight_fes",
]

#: Pooled reweight-FES filename per replica mode. Every path-tempered ladder
#: pools across rungs; ``fdt_tempering`` is a variance ladder and so shares the
#: noise consumer's filename.
_POOLED_FES_FILENAMES: dict[str, str] = {
    "score_tempering": "all_replicas_score_reweight_fes.json",
    "noise_tempering_edm": "all_replicas_noise_reweight_fes.json",
    "fdt_tempering": "all_replicas_noise_reweight_fes.json",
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


def _opt_float(value: Any) -> float | None:
    return None if value is None else float(value)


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

    True for every mode in :data:`PATH_TEMPERING_MODES`. Those rungs sample
    different path laws, so their weights carry rung-specific normalization
    offsets that would otherwise let one rung own the pooled estimate. Modes
    that differ only through the bias share a single law and must not be
    renormalized, which would discard their real relative weights.
    """
    return tempering_mode in PATH_TEMPERING_MODES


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
    if estimator == "mbar":
        stem, ext = base.rsplit(".", 1)
        return f"{stem}_mbar.{ext}"
    raise ValueError(
        f"pooled_fes_out_path supports 'per_replica' or 'mbar'; got {estimator!r}",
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
) -> np.ndarray:
    """Log-weights for unbiased sampling at base temperature ``kbt0``.

    Score/noise path reweighting uses ``explore_bias_kbt + log_path_weight``;
    ``kbt0`` is retained for call-site compatibility.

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
    if mode in PATH_TEMPERING_MODES:
        weights: list[float] = []
        for row in rows:
            if row.log_path_weight is None:
                # An untempered base rung legitimately carries no weight; every
                # other tempered rung must.
                scale = row.replica_score_scale
                base_rung = mode in {"score_tempering", "mw"} and (
                    scale is None or abs(float(scale) - 1.0) <= 1e-12
                )
                if not base_rung:
                    raise ValueError(
                        f"{mode} sample missing log_path_weight"
                        + (f" for non-base replica (score_scale={scale})" if scale is not None else ""),
                    )
            path_w = 0.0 if row.log_path_weight is None else float(row.log_path_weight)
            # Prefer static frozen bias for production reweighting when present.
            bias_kbt = (
                float(row.frozen_bias_kbt)
                if row.frozen_bias_kbt is not None
                else float(row.explore_bias_kbt)
            )
            weights.append(bias_kbt + path_w)
        log_w = np.asarray(weights, dtype=np.float64)
    else:
        log_w = np.asarray(
            [
                float(row.frozen_bias_kbt)
                if row.frozen_bias_kbt is not None
                else float(row.explore_bias_kbt)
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
) -> dict[str, Any]:
    """Build 1D reweighted FES over ``cv_index`` (paper replica-0 analysis).

    When ``log_weights`` is provided, it replaces ``explore_bias_kbt`` as the
    reweighting log-factor.
    """
    _, cv, bias_kbt = samples_to_arrays(samples)
    n = cv.shape[0]
    if n == 0:
        raise ValueError("no replica-0 samples for reweighting")
    start = min(n, max(0, int(math.ceil(float(burnin_fraction) * n))))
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
    grid_t = torch.as_tensor(grid.reshape(-1, 1), dtype=torch.float64)
    sample_t = torch.as_tensor(sample_1d, dtype=torch.float64)
    bias_t = torch.as_tensor(bias_kbt, dtype=torch.float64)
    sig = np.asarray(sigma, dtype=np.float64).reshape(-1)
    if sig.size == 1:
        sig_arr = sig
    else:
        sig_arr = sig[col : col + 1] if col < sig.size else sig[:1]
    sigma_t = torch.as_tensor(sig_arr, dtype=torch.float64)
    period_t = None
    if period is not None:
        period_t = torch.as_tensor([float(period)], dtype=torch.float64)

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
    adiabaticity: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Write canonical pooled (or replica-0) 1-D reweight FES JSON.

    Used both at study end and from the checkpoint hook so live runs expose
    ``all_replicas_*_reweight_fes.json`` without waiting for completion.

    Parameters
    ----------
    estimator :
        ``"per_replica"`` (default) gives every rung equal total weight.
        ``"mbar"`` solves the multi-state estimator over ``(rung, epoch)``
        states instead; see
        :mod:`tps_cofolding.evaluation.tps.mbar_states`. The default is
        deliberately unchanged so runs already in flight keep their outputs.
    replica_ladder, sample_epochs, bias_kbt_fn :
        MBAR inputs; see
        :func:`~tps_cofolding.evaluation.tps.mbar_states.build_reduced_potential_matrix`.
        Ignored under the per-replica estimator.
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
    if estimator not in ("per_replica", "mbar"):
        raise ValueError(
            f"estimator must be 'per_replica' or 'mbar'; got {estimator!r}",
        )
    rows = filter_replica_samples(samples)
    if not rows:
        return None
    mode = tempering_mode or _resolve_tempering_mode(rows)

    extra: dict[str, Any] = {}
    fallback_reason: str | None = None
    path_log_w: np.ndarray | None = None
    if estimator == "mbar":
        path_log_w, extra, fallback_reason = _mbar_pooled_weights(
            rows,
            burnin_fraction=float(burnin_fraction),
            replica_ladder=replica_ladder,
            sample_epochs=sample_epochs,
            bias_kbt_fn=bias_kbt_fn,
        )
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
        if not (estimator == "mbar" and fallback_reason is None):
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

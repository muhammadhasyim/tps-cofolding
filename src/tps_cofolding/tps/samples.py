"""The sample records a run keeps for each replica, and their arrays."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence
import numpy as np

from tps_cofolding.enhanced.tempering.path_weight import PathStatSums

__all__ = [
    "Replica0Sample",
    "PathStatArrays",
    "ReplicaCVSample",
    "path_stat_arrays",
    "filter_replica_samples",
    "has_noise_tempering_metadata",
    "has_score_tempering_metadata",
    "samples_to_arrays",
]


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

    ``replica_idx`` is a *ladder replica*, never a walker. Under
    ``replicas.mode: mw`` a replica carries several walkers that all sample the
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
        """Sufficient statistics for rescoring this sample at any replica."""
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
    """One base-replica observation for paper-style reweighting.

    Under ``replicas.mode: mw`` the base replica has several walkers, and every one
    of them samples the base distribution, so all of them belong in this stream.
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

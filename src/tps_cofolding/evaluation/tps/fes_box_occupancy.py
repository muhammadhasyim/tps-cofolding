"""1D FES-box bin occupancy and occupancy-triggered OPES freeze.

``grid_coverage_fraction`` is the fraction of samples *inside* the box.
This module measures the fraction of the declared FES interval that has
been visited: ``n_bins`` equal-width bins on ``[grid_min, grid_max]``,
occupancy = mean(count > 0). Out-of-box samples do not occupy a bin.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

logger = logging.getLogger(__name__)

DEFAULT_N_BINS = 20
DEFAULT_R0_THRESHOLD = 0.50
DEFAULT_CHECK_INTERVAL = 10


@dataclass(frozen=True)
class OccupancyReport:
    """r0 and all-rung 1D occupancy of the declared FES box."""

    r0_occupancy: float
    all_rung_occupancy: float
    n_bins: int
    n_r0: int
    n_all: int
    grid_min: float
    grid_max: float


@dataclass(frozen=True)
class OccupancyFreezeConfig:
    """In-process freeze when r0 occupancy crosses ``r0_threshold``."""

    enabled: bool
    grid_min: float
    grid_max: float
    n_bins: int = DEFAULT_N_BINS
    r0_threshold: float = DEFAULT_R0_THRESHOLD
    check_interval: int = DEFAULT_CHECK_INTERVAL
    cv_index: int = 0
    # When set, also require ``all_rung_occupancy >= all_rung_threshold`` before
    # latching static-V. Prevents freezing on a narrow r0-only box visit before
    # the ladder has actually mixed into the target basin.
    all_rung_threshold: float | None = None


def fes_box_bin_occupancy(
    cv: Sequence[float] | np.ndarray | torch.Tensor,
    *,
    grid_min: float,
    grid_max: float,
    n_bins: int = DEFAULT_N_BINS,
) -> float:
    """Fraction of 1D FES-box bins that contain at least one sample."""
    n = int(n_bins)
    if n < 1:
        raise ValueError(f"n_bins must be >= 1; got {n_bins!r}")
    lo = float(grid_min)
    hi = float(grid_max)
    if hi <= lo:
        raise ValueError(f"grid_max must be > grid_min; got [{lo}, {hi}]")
    if isinstance(cv, torch.Tensor):
        arr = cv.detach().reshape(-1).to(dtype=torch.float64)
    else:
        arr = torch.as_tensor(np.asarray(cv, dtype=np.float64).reshape(-1), dtype=torch.float64)
    if arr.numel() == 0:
        return 0.0
    counts = torch.histc(arr, bins=n, min=lo, max=hi)
    return float((counts > 0).to(dtype=torch.float64).mean())


def _cv_column(samples: Sequence[Any], cv_index: int) -> list[float]:
    vals: list[float] = []
    idx = int(cv_index)
    for sample in samples:
        cv = getattr(sample, "cv", None)
        if cv is None and isinstance(sample, Mapping):
            cv = sample.get("cv")
        if cv is None:
            continue
        if len(cv) <= idx:
            continue
        vals.append(float(cv[idx]))
    return vals


def occupancy_from_samples(
    r0_samples: Sequence[Any],
    all_samples: Sequence[Any] | None = None,
    *,
    grid_min: float,
    grid_max: float,
    n_bins: int = DEFAULT_N_BINS,
    cv_index: int = 0,
) -> OccupancyReport:
    """Compute r0 and all-rung occupancy from collected replica samples."""
    r0_cv = _cv_column(r0_samples, cv_index)
    all_cv = _cv_column(all_samples or (), cv_index)
    r0_occ = fes_box_bin_occupancy(
        r0_cv, grid_min=grid_min, grid_max=grid_max, n_bins=n_bins
    )
    if all_cv:
        all_occ = fes_box_bin_occupancy(
            all_cv, grid_min=grid_min, grid_max=grid_max, n_bins=n_bins
        )
        n_all = len(all_cv)
    else:
        all_occ = r0_occ
        n_all = len(r0_cv)
    return OccupancyReport(
        r0_occupancy=float(r0_occ),
        all_rung_occupancy=float(all_occ),
        n_bins=int(n_bins),
        n_r0=len(r0_cv),
        n_all=int(n_all),
        grid_min=float(grid_min),
        grid_max=float(grid_max),
    )


def parse_occupancy_freeze_config(
    campaign: Mapping[str, Any],
    *,
    environ: Mapping[str, str] | None = None,
) -> OccupancyFreezeConfig | None:
    """Read ``study.occupancy_freeze``; ``OCCUPANCY_R0_THRESHOLD`` overrides."""
    study = campaign.get("study") or {}
    raw = study.get("occupancy_freeze") or {}
    if not raw or not bool(raw.get("enabled", False)):
        return None
    fes = study.get("fes") or {}
    if fes.get("grid_min") is None or fes.get("grid_max") is None:
        raise ValueError("occupancy_freeze requires study.fes.grid_min and grid_max")
    env = os.environ if environ is None else environ
    threshold = float(raw.get("r0_threshold", DEFAULT_R0_THRESHOLD))
    override = env.get("OCCUPANCY_R0_THRESHOLD")
    if override is not None and str(override).strip() != "":
        threshold = float(override)
    return OccupancyFreezeConfig(
        enabled=True,
        grid_min=float(fes["grid_min"]),
        grid_max=float(fes["grid_max"]),
        n_bins=int(raw.get("n_bins", DEFAULT_N_BINS)),
        r0_threshold=float(threshold),
        check_interval=max(1, int(raw.get("check_interval", DEFAULT_CHECK_INTERVAL))),
        cv_index=int(raw.get("cv_index", 0)),
        all_rung_threshold=(
            None
            if raw.get("all_rung_threshold") is None
            else float(raw["all_rung_threshold"])
        ),
    )


def iter_torch_opes(explore_biases: Sequence[Any] | None) -> list[Any]:
    """Unique ``TorchOPESBias`` instances under a replica explore stack."""
    return _iter_torch_opes(explore_biases)


def _iter_torch_opes(explore_biases: Sequence[Any] | None) -> list[Any]:
    if not explore_biases:
        return []
    from tps_cofolding.evaluation.tps.replica_exchange import ScaledExploreBias
    from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
    from tps_cofolding.physics.bias.walls import CompositeBias

    found: list[Any] = []
    seen: set[int] = set()

    def _walk(bias: Any) -> None:
        if isinstance(bias, TorchOPESBias):
            oid = id(bias)
            if oid not in seen:
                seen.add(oid)
                found.append(bias)
        elif isinstance(bias, ScaledExploreBias):
            _walk(bias.inner)
        elif isinstance(bias, CompositeBias):
            _walk(bias.main)

    for bias in explore_biases:
        _walk(bias)
    return found


def current_update_until(explore_biases: Sequence[Any] | None) -> int | None:
    """Return the latched ``update_until`` if any OPES is already frozen."""
    values = [
        int(opes.update_until)
        for opes in _iter_torch_opes(explore_biases)
        if getattr(opes, "update_until", None) is not None
    ]
    return values[0] if values else None


def is_shared_explore_stack(explore_biases: Sequence[Any] | None) -> bool:
    """True when every replica wraps the same Torch OPES instance."""
    return _is_shared_explore_stack(explore_biases)


def _is_shared_explore_stack(explore_biases: Sequence[Any] | None) -> bool:
    """True when every replica wraps the same Torch OPES instance."""
    found = _iter_torch_opes(explore_biases)
    return len(found) <= 1


def latch_explore_update_until(
    explore_biases: Sequence[Any] | None,
    *,
    update_until: int,
    replica_indices: Sequence[int] | None = None,
) -> int:
    """Set ``update_until`` on selected Torch OPES. Never clears a freeze."""
    if not explore_biases:
        return 0
    if replica_indices is None:
        selected = list(explore_biases)
    else:
        selected = [explore_biases[int(i)] for i in replica_indices if 0 <= int(i) < len(explore_biases)]
    freeze_at = int(update_until)
    patched = 0
    for opes in _iter_torch_opes(selected):
        existing = getattr(opes, "update_until", None)
        if existing is not None:
            continue
        opes.update_until = freeze_at
        patched += 1
    return patched


def apply_occupancy_freeze_if_ready(
    explore_biases: Sequence[Any] | None,
    *,
    completed_round: int,
    report: OccupancyReport,
    config: OccupancyFreezeConfig,
) -> bool:
    """Latch freeze when r0 occupancy crosses the threshold. Never unfreezes."""
    freeze_stack = (
        explore_biases
        if _is_shared_explore_stack(explore_biases)
        else (explore_biases[:1] if explore_biases else None)
    )
    if current_update_until(freeze_stack) is not None:
        return False
    if float(report.r0_occupancy) < float(config.r0_threshold):
        return False
    if config.all_rung_threshold is not None and float(report.all_rung_occupancy) < float(
        config.all_rung_threshold
    ):
        return False
    n_patched = latch_explore_update_until(
        explore_biases,
        update_until=int(completed_round),
        replica_indices=None if _is_shared_explore_stack(explore_biases) else (0,),
    )
    if n_patched:
        logger.info(
            "Occupancy freeze: r0_occupancy=%.3f >= %.3f at round=%s "
            "(all_rung=%.3f n_bins=%s); set update_until=%s",
            float(report.r0_occupancy),
            float(config.r0_threshold),
            int(completed_round),
            float(report.all_rung_occupancy),
            int(report.n_bins),
            int(completed_round),
        )
    return n_patched > 0


def occupancy_payload(
    report: OccupancyReport,
    *,
    completed_round: int,
    config: OccupancyFreezeConfig,
    update_until: int | None,
) -> dict[str, Any]:
    return {
        "completed_round": int(completed_round),
        "n_bins": int(report.n_bins),
        "grid_min": float(report.grid_min),
        "grid_max": float(report.grid_max),
        "r0_occupancy": float(report.r0_occupancy),
        "all_rung_occupancy": float(report.all_rung_occupancy),
        "n_r0": int(report.n_r0),
        "n_all": int(report.n_all),
        "r0_threshold": float(config.r0_threshold),
        "frozen": update_until is not None,
        "update_until": None if update_until is None else int(update_until),
    }


def write_occupancy_json(
    path: Path | str,
    report: OccupancyReport,
    *,
    completed_round: int,
    config: OccupancyFreezeConfig,
    update_until: int | None,
) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        json.dumps(
            occupancy_payload(
                report,
                completed_round=completed_round,
                config=config,
                update_until=update_until,
            ),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return dest


def sync_occupancy_freeze(
    *,
    r0_samples: Sequence[Any],
    all_samples: Sequence[Any] | None,
    explore_biases: Sequence[Any] | None,
    completed_round: int,
    config: OccupancyFreezeConfig,
    output_dir: Path | str | None = None,
    checkpoint_dir: Path | str | None = None,
) -> OccupancyReport:
    """Compute occupancy, maybe freeze, and persist ``occupancy.json``."""
    report = occupancy_from_samples(
        r0_samples,
        all_samples,
        grid_min=config.grid_min,
        grid_max=config.grid_max,
        n_bins=config.n_bins,
        cv_index=config.cv_index,
    )
    apply_occupancy_freeze_if_ready(
        explore_biases,
        completed_round=int(completed_round),
        report=report,
        config=config,
    )
    update_until = current_update_until(explore_biases)
    if output_dir is not None:
        write_occupancy_json(
            Path(output_dir) / "occupancy.json",
            report,
            completed_round=int(completed_round),
            config=config,
            update_until=update_until,
        )
    if checkpoint_dir is not None:
        write_occupancy_json(
            Path(checkpoint_dir) / "occupancy.json",
            report,
            completed_round=int(completed_round),
            config=config,
            update_until=update_until,
        )
    return report


class OccupancyFreezeHooks:
    """Round hook: track occupancy and latch freeze; optionally wrap another hook."""

    def __init__(
        self,
        config: OccupancyFreezeConfig,
        explore_biases: Sequence[Any] | None,
        output_dir: Path | str,
        *,
        inner: Any | None = None,
    ) -> None:
        self.config = config
        self.explore_biases = explore_biases
        self.output_dir = Path(output_dir)
        self.inner = inner

    def before_round(self, mc_step: int, is_final: bool) -> None:
        if self.inner is not None:
            self.inner.before_round(mc_step, is_final)

    def after_round(self, state: Any, rng: Any) -> None:
        completed = int(getattr(state, "completed_round", 0) or 0)
        interval = int(self.config.check_interval)
        if completed > 0 and completed % interval == 0:
            report = sync_occupancy_freeze(
                r0_samples=getattr(state, "replica0_samples", ()) or (),
                all_samples=getattr(state, "all_replica_samples", ()) or (),
                explore_biases=self.explore_biases,
                completed_round=completed,
                config=self.config,
                output_dir=self.output_dir,
            )
            logger.info(
                "Occupancy round=%s r0=%.3f all_rung=%.3f n_bins=%s frozen=%s",
                completed,
                report.r0_occupancy,
                report.all_rung_occupancy,
                report.n_bins,
                current_update_until(self.explore_biases) is not None,
            )
        if self.inner is not None:
            self.inner.after_round(state, rng)

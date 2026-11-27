"""Deposits stopped once the normalisation and the reweighting constant of OPES are flat.

PLUMED prints both as convergence diagnostics: ``zed`` flattens once no new
CV-space is explored, ``rct`` (``c(t)``) flattens as the bias becomes
quasi-static. The default ``combine: all`` waits for both. ``any`` latches on
the first plateau, which can freeze at ``min_rounds`` while replica 0 is still
in the starting basin. This module latches the same ``update_until`` used by
occupancy freeze. It does not change deposit-height weighting; path-weighted
Explore deposits stay aimed at the base-replica distribution.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from tps_cofolding.enhanced.opes.occupancy_freeze import (
    current_update_until,
    is_shared_explore_stack,
    iter_torch_opes,
    latch_explore_update_until,
)

logger = logging.getLogger(__name__)

DEFAULT_WINDOW = 20
DEFAULT_REL_TOL = 0.05
DEFAULT_ZED_LOG_TOL = 0.05
DEFAULT_RCT_ABS_TOL_KBT = 0.25
DEFAULT_MIN_ROUNDS = 400
DEFAULT_MIN_KERNELS = 20
DEFAULT_CHECK_INTERVAL = 10
DEFAULT_HISTORY_CAP = 256
CONVERGENCE_JSON = "opes_convergence.json"

CombineMode = Literal["any", "all"]
PlateauMode = Literal["relative", "log10", "absolute"]


@dataclass(frozen=True)
class ConvergenceSample:
    """One recorded ``(zed, rct)`` reading at a completed round."""

    round: int
    zed: float
    rct: float
    n_kernels: int


@dataclass(frozen=True)
class OpesConvergenceFreezeConfig:
    """In-process freeze when the configured observables stop moving."""

    enabled: bool
    observables: tuple[str, ...] = ("zed", "rct")
    combine: CombineMode = "all"
    window: int = DEFAULT_WINDOW
    rel_tol: float = DEFAULT_REL_TOL
    zed_log_tol: float = DEFAULT_ZED_LOG_TOL
    rct_abs_tol_kbt: float = DEFAULT_RCT_ABS_TOL_KBT
    min_rounds: int = DEFAULT_MIN_ROUNDS
    min_kernels: int = DEFAULT_MIN_KERNELS
    check_interval: int = DEFAULT_CHECK_INTERVAL


@dataclass(frozen=True)
class ConvergenceFreezeReport:
    """Latest reading plus whether the bias is now static."""

    sample: ConvergenceSample | None
    frozen: bool
    update_until: int | None
    zed_plateau: bool
    rct_plateau: bool
    history: tuple[ConvergenceSample, ...] = field(default_factory=tuple)


def series_is_plateau(
    values: Sequence[float],
    *,
    min_points: int,
    tol: float,
    mode: PlateauMode = "relative",
    floor: float = 1e-300,
) -> bool:
    """True when the window has ``min_points`` and its span is within ``tol``."""
    xs = [float(v) for v in values]
    if len(xs) < int(min_points):
        return False
    if mode == "log10":
        logs = [math.log10(max(abs(x), floor)) for x in xs]
        return (max(logs) - min(logs)) <= float(tol)
    lo = min(xs)
    hi = max(xs)
    if mode == "absolute":
        return (hi - lo) <= float(tol)
    scale = max(abs(lo), abs(hi), floor)
    return (hi - lo) <= float(tol) * scale


def parse_opes_convergence_freeze_config(
    campaign: Mapping[str, Any],
) -> OpesConvergenceFreezeConfig | None:
    """Read ``study.opes_convergence_freeze``; ``None`` when disabled."""
    study = campaign.get("study") or {}
    raw = study.get("opes_convergence_freeze") or {}
    if not raw or not bool(raw.get("enabled", False)):
        return None
    observables = tuple(str(x) for x in raw.get("observables", ("zed", "rct")))
    if not observables:
        observables = ("zed", "rct")
    unknown = [name for name in observables if name not in {"zed", "rct"}]
    if unknown:
        raise ValueError(
            f"opes_convergence_freeze.observables must be zed and/or rct; got {unknown}"
        )
    combine = str(raw.get("combine", "all")).strip().lower()
    if combine not in {"any", "all"}:
        raise ValueError(f"opes_convergence_freeze.combine must be 'any' or 'all'; got {combine!r}")
    return OpesConvergenceFreezeConfig(
        enabled=True,
        observables=observables,
        combine=combine,  # type: ignore[arg-type]
        window=max(2, int(raw.get("window", DEFAULT_WINDOW))),
        rel_tol=float(raw.get("rel_tol", DEFAULT_REL_TOL)),
        zed_log_tol=float(raw.get("zed_log_tol", DEFAULT_ZED_LOG_TOL)),
        rct_abs_tol_kbt=float(raw.get("rct_abs_tol_kbt", DEFAULT_RCT_ABS_TOL_KBT)),
        min_rounds=max(0, int(raw.get("min_rounds", DEFAULT_MIN_ROUNDS))),
        min_kernels=max(0, int(raw.get("min_kernels", DEFAULT_MIN_KERNELS))),
        check_interval=max(1, int(raw.get("check_interval", DEFAULT_CHECK_INTERVAL))),
    )


def _primary_opes(explore_biases: Sequence[Any] | None) -> Any | None:
    found = iter_torch_opes(explore_biases)
    return found[0] if found else None


def snapshot_convergence_sample(
    explore_biases: Sequence[Any] | None,
    *,
    completed_round: int,
) -> ConvergenceSample | None:
    """Read ``zed``, ``rct``, and kernel count from the primary Explore bias."""
    opes = _primary_opes(explore_biases)
    if opes is None:
        return None
    zed = getattr(opes, "zed", None)
    rct = getattr(opes, "rct", None)
    if zed is None or rct is None:
        return None
    zed_f = float(zed.item()) if hasattr(zed, "item") else float(zed)
    rct_f = float(rct.item()) if hasattr(rct, "item") else float(rct)
    return ConvergenceSample(
        round=int(completed_round),
        zed=zed_f,
        rct=rct_f,
        n_kernels=int(getattr(opes, "n_kernels", 0) or 0),
    )


def _window(history: Sequence[ConvergenceSample], *, n: int) -> list[ConvergenceSample]:
    rows = list(history)
    if len(rows) <= n:
        return rows
    return rows[-n:]


def _zed_plateau(history: Sequence[ConvergenceSample], config: OpesConvergenceFreezeConfig) -> bool:
    if "zed" not in config.observables:
        return False
    values = [row.zed for row in history]
    return series_is_plateau(
        values,
        min_points=int(config.window),
        tol=float(config.zed_log_tol),
        mode="log10",
    )


def _rct_plateau(
    history: Sequence[ConvergenceSample],
    config: OpesConvergenceFreezeConfig,
    *,
    kbt: float,
) -> bool:
    if "rct" not in config.observables:
        return False
    values = [row.rct for row in history]
    if series_is_plateau(
        values,
        min_points=int(config.window),
        tol=float(config.rel_tol),
        mode="relative",
    ):
        return True
    return series_is_plateau(
        values,
        min_points=int(config.window),
        tol=float(config.rct_abs_tol_kbt) * max(float(kbt), 1e-12),
        mode="absolute",
    )


def apply_convergence_freeze_if_ready(
    explore_biases: Sequence[Any] | None,
    *,
    completed_round: int,
    history: Sequence[ConvergenceSample],
    config: OpesConvergenceFreezeConfig,
) -> bool:
    """Latch freeze when the configured observables have plateaued. Never unfreezes."""
    freeze_stack = (
        explore_biases
        if is_shared_explore_stack(explore_biases)
        else (explore_biases[:1] if explore_biases else None)
    )
    if current_update_until(freeze_stack) is not None:
        return False
    if int(completed_round) < int(config.min_rounds):
        return False
    window = _window(history, n=int(config.window))
    if len(window) < int(config.window):
        return False
    latest = window[-1]
    live = snapshot_convergence_sample(explore_biases, completed_round=completed_round)
    n_kernels = max(int(latest.n_kernels), int(live.n_kernels) if live is not None else 0)
    if n_kernels < int(config.min_kernels):
        return False
    opes = _primary_opes(explore_biases)
    kbt = float(getattr(opes, "kbt", 1.0) or 1.0)
    zed_ok = _zed_plateau(window, config)
    rct_ok = _rct_plateau(window, config, kbt=kbt)
    if config.combine == "all":
        ready = zed_ok and rct_ok
    else:
        ready = zed_ok or rct_ok
    if not ready:
        return False
    n_patched = latch_explore_update_until(
        explore_biases,
        update_until=int(completed_round),
        replica_indices=None if is_shared_explore_stack(explore_biases) else (0,),
    )
    if n_patched:
        logger.info(
            "OPES convergence freeze: zed_plateau=%s rct_plateau=%s at round=%s "
            "(window=%s combine=%s); set update_until=%s",
            zed_ok,
            rct_ok,
            int(completed_round),
            int(config.window),
            config.combine,
            int(completed_round),
        )
    return n_patched > 0


def append_convergence_sample(
    history: Sequence[ConvergenceSample],
    sample: ConvergenceSample | None,
    *,
    cap: int = DEFAULT_HISTORY_CAP,
) -> list[ConvergenceSample]:
    """Append ``sample``, replacing a duplicate round, and cap the list."""
    rows = list(history)
    if sample is None:
        return rows[-cap:]
    if rows and int(rows[-1].round) == int(sample.round):
        rows[-1] = sample
    else:
        rows.append(sample)
    return rows[-int(cap) :]


def _sample_to_dict(sample: ConvergenceSample) -> dict[str, Any]:
    return {
        "round": int(sample.round),
        "zed": float(sample.zed),
        "rct": float(sample.rct),
        "n_kernels": int(sample.n_kernels),
    }


def _sample_from_dict(raw: Mapping[str, Any]) -> ConvergenceSample:
    return ConvergenceSample(
        round=int(raw["round"]),
        zed=float(raw["zed"]),
        rct=float(raw["rct"]),
        n_kernels=int(raw.get("n_kernels", 0)),
    )


def load_convergence_history(path: Path | str) -> list[ConvergenceSample]:
    dest = Path(path)
    if not dest.is_file():
        return []
    try:
        payload = json.loads(dest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    rows = payload.get("history") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        return []
    out: list[ConvergenceSample] = []
    for item in rows:
        if isinstance(item, Mapping):
            out.append(_sample_from_dict(item))
    return out


def convergence_payload(
    report: ConvergenceFreezeReport,
    *,
    completed_round: int,
    config: OpesConvergenceFreezeConfig,
) -> dict[str, Any]:
    sample = report.sample
    return {
        "completed_round": int(completed_round),
        "frozen": bool(report.frozen),
        "update_until": None if report.update_until is None else int(report.update_until),
        "zed": None if sample is None else float(sample.zed),
        "rct": None if sample is None else float(sample.rct),
        "n_kernels": None if sample is None else int(sample.n_kernels),
        "zed_plateau": bool(report.zed_plateau),
        "rct_plateau": bool(report.rct_plateau),
        "window": int(config.window),
        "combine": config.combine,
        "observables": list(config.observables),
        "history": [_sample_to_dict(row) for row in report.history],
    }


def write_convergence_json(
    path: Path | str,
    report: ConvergenceFreezeReport,
    *,
    completed_round: int,
    config: OpesConvergenceFreezeConfig,
) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        json.dumps(
            convergence_payload(report, completed_round=completed_round, config=config),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return dest


def sync_opes_convergence_freeze(
    *,
    explore_biases: Sequence[Any] | None,
    completed_round: int,
    config: OpesConvergenceFreezeConfig,
    history: Sequence[ConvergenceSample] | None = None,
    output_dir: Path | str | None = None,
    checkpoint_dir: Path | str | None = None,
) -> ConvergenceFreezeReport:
    """Record a sample, maybe freeze, and persist ``opes_convergence.json``."""
    rows = list(history or ())
    if output_dir is not None and not rows:
        rows = load_convergence_history(Path(output_dir) / CONVERGENCE_JSON)
    sample = snapshot_convergence_sample(explore_biases, completed_round=int(completed_round))
    rows = append_convergence_sample(rows, sample)
    apply_convergence_freeze_if_ready(
        explore_biases,
        completed_round=int(completed_round),
        history=rows,
        config=config,
    )
    window = _window(rows, n=int(config.window))
    opes = _primary_opes(explore_biases)
    kbt = float(getattr(opes, "kbt", 1.0) or 1.0)
    update_until = current_update_until(explore_biases)
    report = ConvergenceFreezeReport(
        sample=sample,
        frozen=update_until is not None,
        update_until=update_until,
        zed_plateau=_zed_plateau(window, config),
        rct_plateau=_rct_plateau(window, config, kbt=kbt),
        history=tuple(rows),
    )
    if output_dir is not None:
        write_convergence_json(
            Path(output_dir) / CONVERGENCE_JSON,
            report,
            completed_round=int(completed_round),
            config=config,
        )
    if checkpoint_dir is not None:
        write_convergence_json(
            Path(checkpoint_dir) / CONVERGENCE_JSON,
            report,
            completed_round=int(completed_round),
            config=config,
        )
    return report


class OpesConvergenceFreezeHooks:
    """Round hook: track zed/rct and latch freeze; optionally wrap another hook."""

    def __init__(
        self,
        config: OpesConvergenceFreezeConfig,
        explore_biases: Sequence[Any] | None,
        output_dir: Path | str,
        *,
        inner: Any | None = None,
    ) -> None:
        self.config = config
        self.explore_biases = explore_biases
        self.output_dir = Path(output_dir)
        self.inner = inner
        self.history = load_convergence_history(self.output_dir / CONVERGENCE_JSON)

    def before_round(self, mc_step: int, is_final: bool) -> None:
        if self.inner is not None:
            self.inner.before_round(mc_step, is_final)

    def after_round(self, state: Any, rng: Any) -> None:
        completed = int(getattr(state, "completed_round", 0) or 0)
        interval = int(self.config.check_interval)
        if completed > 0 and completed % interval == 0:
            report = sync_opes_convergence_freeze(
                explore_biases=self.explore_biases,
                completed_round=completed,
                config=self.config,
                history=self.history,
                output_dir=self.output_dir,
            )
            self.history = list(report.history)
            logger.info(
                "OPES convergence round=%s zed=%s rct=%s n_kernels=%s "
                "zed_plateau=%s rct_plateau=%s frozen=%s",
                completed,
                None if report.sample is None else f"{report.sample.zed:.3e}",
                None if report.sample is None else f"{report.sample.rct:.3f}",
                None if report.sample is None else report.sample.n_kernels,
                report.zed_plateau,
                report.rct_plateau,
                report.frozen,
            )
        if self.inner is not None:
            self.inner.after_round(state, rng)

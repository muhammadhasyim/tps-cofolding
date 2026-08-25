"""Per-phase CUDA-event timers and host-read counters for the OneOPES round.

Both instruments are inert unless switched on. With ``TPS_PHASE_TIMING`` unset,
:meth:`RoundPhaseTimer.phase` costs one boolean check per phase and records
nothing; the host-read counter only accumulates inside
:func:`counting_host_reads`.

CUDA events are recorded inline and read back once, in
:meth:`RoundPhaseTimer.finish_round`, so a timed run adds one device
synchronisation per round rather than one per phase. Wall time is recorded
alongside device time: the difference is the launch-gap / host-bound tail that
the GPU profile is trying to attribute.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import time
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: Stages of one OneOPES round, in execution order.
ROUND_PHASES: tuple[str, ...] = (
    "shoot",
    "exchange",
    "regrow",
    "deposit",
    "collect",
    "checkpoint",
)

#: Phases that run inside another phase. Their time is already counted in the
#: enclosing phase, so the round totals skip them to avoid double counting.
NESTED_PHASES: frozenset[str] = frozenset({"deposit"})

_ENV_ENABLE = "TPS_PHASE_TIMING"
_ENV_PATH = "TPS_PHASE_TIMING_PATH"

_TRUTHY = frozenset({"1", "true", "yes", "on"})


def _env_enabled() -> bool:
    return os.environ.get(_ENV_ENABLE, "").strip().lower() in _TRUTHY


@dataclass
class PhaseStats:
    """Accumulated device and wall time for one phase."""

    device_ms: float = 0.0
    wall_ms: float = 0.0
    calls: int = 0

    def as_dict(self) -> dict[str, float | int]:
        return {
            "device_ms": round(self.device_ms, 4),
            "wall_ms": round(self.wall_ms, 4),
            "calls": self.calls,
        }


@dataclass
class RoundPhaseTimer:
    """Times the stages of one round with CUDA events plus a wall-clock fallback.

    The timer is a long-lived singleton: :meth:`finish_round` drains the events
    recorded since the previous call, appends the per-round row to
    :attr:`rounds`, and optionally writes it as one JSONL record.
    """

    enabled: bool = False
    jsonl_path: Path | None = None
    rounds: list[dict[str, Any]] = field(default_factory=list)
    _pending: list[tuple[str, Any, Any, float]] = field(default_factory=list)
    _wall_only: dict[str, PhaseStats] = field(default_factory=dict)
    _counters: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    _notes: dict[str, Any] = field(default_factory=dict)

    def note(self, **kwargs: Any) -> None:
        """Attach per-round tags (``move``, etc.) folded into ``finish_round``."""
        if self.enabled:
            self._notes.update(kwargs)

    @contextlib.contextmanager
    def phase(self, name: str) -> Iterator[None]:
        """Time one stage. A no-op when the timer is off."""
        if not self.enabled:
            yield
            return
        start_ev, end_ev = _make_event_pair()
        t0 = time.perf_counter()
        if start_ev is not None:
            start_ev.record()
        try:
            yield
        finally:
            if end_ev is not None:
                end_ev.record()
            wall_ms = (time.perf_counter() - t0) * 1e3
            if start_ev is None:
                stats = self._wall_only.setdefault(name, PhaseStats())
                stats.wall_ms += wall_ms
                stats.calls += 1
            else:
                self._pending.append((name, start_ev, end_ev, wall_ms))

    def count(self, name: str, n: int = 1) -> None:
        """Add to a per-round integer counter (kernel launches, chunks, syncs)."""
        if self.enabled:
            self._counters[name] += int(n)

    def finish_round(self, mc_step: int, **extra: Any) -> dict[str, Any] | None:
        """Synchronise once, fold the round's events into a record, and reset."""
        if not self.enabled:
            return None
        stats: dict[str, PhaseStats] = {
            name: PhaseStats(s.device_ms, s.wall_ms, s.calls)
            for name, s in self._wall_only.items()
        }
        if self._pending:
            import torch

            torch.cuda.synchronize()
            for name, start_ev, end_ev, wall_ms in self._pending:
                entry = stats.setdefault(name, PhaseStats())
                entry.device_ms += float(start_ev.elapsed_time(end_ev))
                entry.wall_ms += wall_ms
                entry.calls += 1
        record: dict[str, Any] = {
            "mc_step": int(mc_step),
            "phases": {
                name: stats[name].as_dict()
                for name in ROUND_PHASES
                if name in stats
            },
            "counters": dict(self._counters),
        }
        for name, entry in stats.items():
            if name not in ROUND_PHASES:
                record["phases"][name] = entry.as_dict()
        top_level = [s for name, s in stats.items() if name not in NESTED_PHASES]
        record["round_device_ms"] = round(sum(s.device_ms for s in top_level), 4)
        record["round_wall_ms"] = round(sum(s.wall_ms for s in top_level), 4)
        record.update(self._notes)
        record.update(extra)
        self._pending.clear()
        self._wall_only.clear()
        self._counters.clear()
        self._notes.clear()
        self.rounds.append(record)
        self._append_jsonl(record)
        return record

    def _append_jsonl(self, record: dict[str, Any]) -> None:
        if self.jsonl_path is None:
            return
        try:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            with self.jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
        except OSError as exc:  # diagnostics must never kill a study
            logger.warning("phase timing: could not write %s: %s", self.jsonl_path, exc)
            self.jsonl_path = None

    def summary(self) -> dict[str, dict[str, float]]:
        """Mean device/wall ms per phase over every finished round."""
        if not self.rounds:
            return {}
        totals: dict[str, PhaseStats] = defaultdict(PhaseStats)
        for record in self.rounds:
            for name, payload in record["phases"].items():
                entry = totals[name]
                entry.device_ms += float(payload["device_ms"])
                entry.wall_ms += float(payload["wall_ms"])
                entry.calls += int(payload["calls"])
        n = len(self.rounds)
        return {
            name: {
                "device_ms_per_round": entry.device_ms / n,
                "wall_ms_per_round": entry.wall_ms / n,
                "calls_per_round": entry.calls / n,
            }
            for name, entry in totals.items()
        }


def _make_event_pair() -> tuple[Any, Any]:
    """A recording CUDA event pair, or ``(None, None)`` without a live device."""
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a hard dependency in practice
        return None, None
    if not torch.cuda.is_available():
        return None, None
    return (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )


_ROUND_TIMER: RoundPhaseTimer | None = None


def get_round_timer() -> RoundPhaseTimer:
    """Process-wide round timer, configured from the environment on first use."""
    global _ROUND_TIMER
    if _ROUND_TIMER is None:
        raw_path = os.environ.get(_ENV_PATH, "").strip()
        _ROUND_TIMER = RoundPhaseTimer(
            enabled=_env_enabled(),
            jsonl_path=Path(raw_path) if raw_path else None,
        )
        if _ROUND_TIMER.enabled:
            logger.info(
                "TPS_PHASE_TIMING active; per-round phase timings%s",
                f" -> {raw_path}" if raw_path else "",
            )
    return _ROUND_TIMER


def set_round_timer(timer: RoundPhaseTimer | None) -> None:
    """Install a timer (tests) or reset so the next read re-reads the environment."""
    global _ROUND_TIMER
    _ROUND_TIMER = timer


@contextlib.contextmanager
def phase_timing_enabled(path: Path | None = None) -> Iterator[RoundPhaseTimer]:
    """Enable round timing for the duration of the block."""
    previous = _ROUND_TIMER
    timer = RoundPhaseTimer(enabled=True, jsonl_path=path)
    set_round_timer(timer)
    try:
        yield timer
    finally:
        set_round_timer(previous)


# --------------------------------------------------------------------------
# Round observers
#
# One hook at the end of every round, so an external profiler can advance its
# schedule on round boundaries instead of guessing at wall-clock windows.
# --------------------------------------------------------------------------

_ROUND_OBSERVERS: list[Any] = []


def add_round_observer(fn: Any) -> None:
    """Call ``fn(mc_step)`` after each completed round."""
    _ROUND_OBSERVERS.append(fn)


def remove_round_observer(fn: Any) -> None:
    """Detach a previously added observer; silent when it is not registered."""
    with contextlib.suppress(ValueError):
        _ROUND_OBSERVERS.remove(fn)


def notify_round_complete(mc_step: int) -> None:
    """Fire every registered round observer. Never raises into the study loop."""
    for fn in list(_ROUND_OBSERVERS):
        try:
            fn(int(mc_step))
        except Exception:  # noqa: BLE001 - a broken probe must not kill a run
            logger.exception("round observer failed at mc_step=%d", mc_step)


# --------------------------------------------------------------------------
# Host-read counter
#
# The regression guard for this work is that per-round device->host syncs stay
# O(1) in replica and pair count. Counting them requires naming them, so the
# known sync sites call record_host_read; the counter is live only inside
# counting_host_reads so production runs pay a single global check.
# --------------------------------------------------------------------------

_HOST_READS: dict[str, int] | None = None


def record_host_read(tag: str, n: int = 1) -> None:
    """Note a device->host transfer at *tag* (``.item()``/``.cpu()``/``.tolist()``)."""
    if _HOST_READS is not None:
        _HOST_READS[tag] = _HOST_READS.get(tag, 0) + int(n)


@contextlib.contextmanager
def counting_host_reads() -> Iterator[dict[str, int]]:
    """Collect host reads recorded inside the block, keyed by tag."""
    global _HOST_READS
    previous = _HOST_READS
    counts: dict[str, int] = {}
    _HOST_READS = counts
    try:
        yield counts
    finally:
        _HOST_READS = previous


def total_host_reads(counts: dict[str, int]) -> int:
    """Sum of every tagged host read."""
    return sum(counts.values())


__all__ = [
    "NESTED_PHASES",
    "ROUND_PHASES",
    "PhaseStats",
    "RoundPhaseTimer",
    "add_round_observer",
    "counting_host_reads",
    "get_round_timer",
    "notify_round_complete",
    "phase_timing_enabled",
    "record_host_read",
    "remove_round_observer",
    "set_round_timer",
    "total_host_reads",
]

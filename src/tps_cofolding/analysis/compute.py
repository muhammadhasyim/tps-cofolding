"""Compute spent by a run, on a scale common to all methods.

The cost of a round differs between methods (a shooting move regenerates part of a path, a ladder runs many
replicas), so curves of different cells are compared at equal compute and not at equal rounds. Compute is counted
in device-hours and divided by the device-hours of one round of the target's independent generation,

    ``x(t) = G(t) / g_ind``,

so that ``x`` counts the rounds of independent generation affordable for the same compute
(:func:`equivalent_rounds`). ``G(t)`` is the sum of the wall times of rounds ``1..t`` (:func:`cumulative_hours`),
read from the lines a run logs after every round (:func:`round_times`, :func:`merge_round_times`). A round whose
time was not logged counts the median of the logged ones. Rounds that ran on another type of device are brought
to the reference type with a factor per device type (:func:`device_factors`, :func:`method_medians`).
"""
from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence

import numpy as np

__all__ = [
    "ROUND_LINE",
    "cumulative_hours",
    "device_factors",
    "equivalent_rounds",
    "merge_round_times",
    "method_medians",
    "round_times",
    "unit_hours",
]

#: The line a run logs after every round: the round and its wall time in seconds.
ROUND_LINE = re.compile(r"OneOPES MC round (\d+) done in ([0-9.]+)s")


def round_times(lines: Iterable[str]) -> list[tuple[int, float]]:
    """``(round, seconds)`` of every round a log reports, in the order of the log."""
    out = []
    for line in lines:
        if "done in" in line:
            m = ROUND_LINE.search(line)
            if m:
                out.append((int(m.group(1)), float(m.group(2))))
    return out


def device_factors(
    times_by_device: Mapping[str, Sequence[float]],
    method_medians: Mapping[str, Sequence[float]] | None = None,
    reference: str = "A100",
) -> dict[str, float]:
    """Factor per device type that brings a round time of one run to the reference type.

    ``times_by_device`` holds the round times of the run on each type of device. A type the run shares with the
    reference type gets the ratio of the run's own median round times, reference over other. Otherwise the ratio
    of the same method across targets is used: ``method_medians`` holds, per device type, the median round time
    of every run of that method. Failing both the factor is one.
    """
    out = {reference: 1.0}
    for device, ts in times_by_device.items():
        if device == reference or not len(ts):
            continue
        own = times_by_device.get(reference)
        if own is not None and len(own):
            out[device] = float(np.median(own) / np.median(ts))
        elif method_medians and len(method_medians.get(reference, ())) and len(method_medians.get(device, ())):
            out[device] = float(np.median(method_medians[reference]) / np.median(method_medians[device]))
        else:
            out[device] = 1.0
    return out


def merge_round_times(
    logs: Sequence[tuple[Sequence[tuple[int, float]], float]],
    restart_below: int = 10,
) -> dict[int, float]:
    """``round -> seconds`` of one run from its logs in the order they were written.

    ``logs`` holds ``(round times, factor)`` per log; every time is multiplied by the log's device factor. A log
    whose first round is at most ``restart_below`` restarted the run, and the times before it are dropped; a round
    logged twice keeps its last time.
    """
    times: dict[int, float] = {}
    for rounds, factor in logs:
        for i, (r, t) in enumerate(rounds):
            if i == 0 and r <= restart_below:
                times.clear()
            times[r] = t * factor
    return times


def cumulative_hours(times: Mapping[int, float], rounds: np.ndarray) -> tuple[np.ndarray, float]:
    """Hours spent up to each of ``rounds``, and the median round time in seconds.

    Rounds without a logged time, up to the largest of ``rounds``, count the median of the logged ones.
    """
    rounds = np.asarray(rounds)
    r_max = int(rounds.max()) if rounds.size else 0
    within = [t for r, t in times.items() if r <= r_max]
    med = float(np.median(within)) if within else float("nan")
    per = np.array([times.get(r, med) for r in range(1, r_max + 1)])
    cum = np.concatenate([[0.0], np.cumsum(per)]) / 3600.0
    return cum[rounds.astype(int)], med


def unit_hours(times: Mapping[int, float]) -> float:
    """Hours of one round of a run: the median of its round times (``nan`` without any)."""
    return float(np.median(list(times.values()))) / 3600.0 if times else float("nan")


def equivalent_rounds(hours: Sequence[float], unit: float) -> np.ndarray:
    """Compute in equivalent rounds: hours divided by the hours of one round of independent generation."""
    return np.asarray(hours, dtype=np.float64) / unit


def method_medians(
    times: Mapping[str, Mapping[str, Sequence[float]]],
    method_of: Mapping[str, str],
) -> dict[str, dict[str, list[float]]]:
    """Per method and device type, the median round time of every run of that method on that type.

    ``times`` maps a run to its round times by device type and ``method_of`` a run to its method. The entry of a
    run's method is what :func:`device_factors` takes as ``method_medians`` when the run itself never ran on the
    reference type.
    """
    out: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for run, by_device in times.items():
        for device, ts in by_device.items():
            if len(ts):
                out[method_of[run]][device].append(float(np.median(ts)))
    return {m: dict(d) for m, d in out.items()}

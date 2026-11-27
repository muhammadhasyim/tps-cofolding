"""Compute on a common scale: round times from the lines of a log, brought to one type of device, accumulated and
divided by the round of independent generation. The made-up logs of ``comparison_cases.py`` are compared with what
the original functions returned for them (``reference/comparison/compute.json``, exact)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from tests.analysis import comparison_cases as cases
from tps_cofolding.analysis.compute import (
    cumulative_hours,
    device_factors,
    equivalent_rounds,
    merge_round_times,
    method_medians,
    round_times,
    unit_hours,
)

REFERENCE = Path(__file__).parent / "reference" / "comparison" / "compute.json"


def test_round_times_are_read_from_the_lines_a_run_logs():
    log = ["starting", "OneOPES MC round 1 done in 12.5s (accept 0.4)", "a line done in a hurry",
           "[rank 0] OneOPES MC round 2 done in 7s", "OneOPES MC round 10 done in 0.25s"]
    assert round_times(log) == [(1, 12.5), (2, 7.0), (10, 0.25)]
    assert round_times([]) == []


def test_made_up_logs_against_the_original():
    ref = json.loads(REFERENCE.read_text())
    runs = list(dict.fromkeys(log[0] for log in cases.COMPUTE_LOGS))
    method_of = {log[0]: log[1] for log in cases.COMPUTE_LOGS}
    by_device: dict[str, dict[str, list[float]]] = {run: {} for run in runs}
    for run, _, device, _, rounds in cases.COMPUTE_LOGS:
        by_device[run].setdefault(device, []).extend(t for _, t in rounds)
    medians = method_medians(by_device, method_of)
    for run in runs:
        factors = device_factors(by_device[run], medians[method_of[run]])
        assert factors == ref[run]["factors"]
        logs = sorted((log for log in cases.COMPUTE_LOGS if log[0] == run), key=lambda log: log[3])
        times = merge_round_times([(rounds, factors.get(device, 1.0)) for _, _, device, _, rounds in logs])
        assert {str(r): t for r, t in sorted(times.items())} == ref[run]["times"]
        hours, median = cumulative_hours(times, np.array(sorted(times)))
        assert hours.tolist() == ref[run]["hours"] and median == ref[run]["median_seconds"]
    # the first run: its own ratio of medians between the two types; the second: the ratio over the runs of its
    # method; the fourth: no run of its method on the reference type, so one
    assert ref["t1/opes_metad"]["factors"]["L40S"] == pytest.approx(10.5 / 15.0)
    assert ref["t4/iid"]["factors"] == {"A100": 1.0, "H200": 1.0}
    # a log whose first round is at most 10 restarts the record: what was logged before it is dropped
    assert sorted(map(int, ref["t1/opes_metad"]["times"])) == [6, 7, 9]
    assert sorted(map(int, ref["t3/opes_metad"]["times"])) == [1, 2, 11, 12]


def test_hours_and_equivalent_rounds():
    times = {1: 3600.0, 2: 1800.0, 4: 1800.0}
    hours, median = cumulative_hours(times, np.array([1, 2, 3, 4]))
    assert median == 1800.0 and hours.tolist() == [1.0, 1.5, 2.0, 2.5]  # round 3 was not logged: the median
    assert np.isnan(cumulative_hours({}, np.array([2]))[0]).all()  # nothing logged: unknown
    assert unit_hours(times) == 0.5 and math.isnan(unit_hours({}))
    assert equivalent_rounds([1.0, 2.5], 0.5).tolist() == [2.0, 5.0]

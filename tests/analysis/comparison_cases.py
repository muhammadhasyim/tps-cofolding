"""Made-up inputs for the tests of the comparison of methods, from which the reference values were computed with
the original scripts of the research code. Everything here is deterministic.

``MOCK_*``            how the five golden mock runs (``mock_runs.py``) are scored as one target: a coarse grid over
                      the range their two CVs visit, thresholds that fit their 240 samples, a last round per cell,
                      made-up round times, and a basin map with three basins;
``synthetic_walkers`` three sets of walkers on a plane, one row per walker and round, with no, some and long memory;
``synthetic_target``  their histories on a scoring grid, as one target with three methods;
``MODEL_RUNS``        short runs of the Gaussian model of the shooting move.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from tps_cofolding.analysis.coverage import CellHistory, cell_history, grid_index
from tps_cofolding.analysis.settings import ComparisonSettings, WalkModelSettings, WalkSettings

# ------------------------------------------------------------------------------------------------ the mock runs
MOCK_PLANE = ("d01", "d02")
MOCK_X, MOCK_Y = (0.0, 4.0), (0.0, 3.7)
MOCK_SETTINGS = ComparisonSettings(n_bins=8, min_reference=3, min_cell=1)
#: the last round scored of each cell (two of them before the end of the run)
MOCK_LAST_ROUND = {"iid": 40, "opes_metad": 32, "opes_explore": 40, "composite_metad": 40, "composite_explore": 36}
MOCK_ROUNDS = 40
#: the basin map of the mock target: three basins on a 6 x 6 map, one column of the map in no basin
MOCK_MAP_BINS = 6
MOCK_BASINS = 3


def mock_round_seconds(position: int) -> dict[int, float]:
    """Made-up wall time of every round of the cell at ``position`` in the list of methods."""
    return {r: 10.0 + position + 0.01 * r for r in range(1, MOCK_ROUNDS + 1)}


def mock_basin_labels() -> np.ndarray:
    labels = np.zeros((MOCK_MAP_BINS, MOCK_MAP_BINS), dtype=int)
    labels[:3, :] = 1
    labels[3:5, 3:] = 2
    labels[3:5, :3] = 3
    return labels


#: the grid and the rounds of the first figure's stages on the mock runs
MOCK_FIGURE = {"grid_x": (0.0, 4.0, 21), "grid_y": (0.0, 3.7, 16), "bias_rounds": (5, 10, 20),
               "ladder_cell": "composite_explore", "bias_cell": "opes_explore",
               "landscape_cells": ("iid", "opes_explore"),
               "visit_cells": ("iid", "opes_metad", "opes_explore", "composite_explore")}

# ------------------------------------------------------------------------------------------------ made-up walkers
SYNTHETIC_PLANE = ("cx", "cy")
SYNTHETIC_RANGE = (-3.0, 3.0)
SYNTHETIC_SETTINGS = ComparisonSettings(n_bins=30, min_reference=6, min_cell=2)
SYNTHETIC_WALK = WalkSettings(max_lag=250, n_lags=30, lags_reported=(1, 10, 100), batch_lengths=(50, 200),
                              levels=(1.0, 2.0, 3.0))
#: method -> (correlation of a walker's position between rounds, cost of a round in rounds of the first method)
SYNTHETIC_METHODS = {"iid": (0.0, 1.0), "walk": (0.9, 0.5), "slow": (0.97, 0.4)}
SYNTHETIC_ROUNDS, SYNTHETIC_WALKERS = 900, 12


def synthetic_walkers(seed: int = 11) -> dict[str, dict[str, np.ndarray]]:
    """``method -> {mc_step, cx, cy}``: for every method ``SYNTHETIC_WALKERS`` walkers over ``SYNTHETIC_ROUNDS``
    rounds, each coordinate an autoregressive Gaussian process squashed into the grid, one row per walker and
    round with the walkers in the same order every round."""
    rng = np.random.default_rng(seed)
    out = {}
    for method, (rho, _) in SYNTHETIC_METHODS.items():
        z = np.empty((SYNTHETIC_ROUNDS, SYNTHETIC_WALKERS, 2))
        z[0] = rng.standard_normal((SYNTHETIC_WALKERS, 2))
        for t in range(1, SYNTHETIC_ROUNDS):
            z[t] = rho * z[t - 1] + np.sqrt(1 - rho ** 2) * rng.standard_normal((SYNTHETIC_WALKERS, 2))
        xy = 2.7 * np.tanh(z / 2.2)
        steps = np.repeat(np.arange(1, SYNTHETIC_ROUNDS + 1), SYNTHETIC_WALKERS)
        out[method] = {"mc_step": steps, "cx": xy[..., 0].ravel(), "cy": xy[..., 1].ravel()}
    return out


def synthetic_target(tables: dict[str, dict[str, np.ndarray]]) -> tuple[dict[str, CellHistory], float]:
    """The histories of the made-up walkers as one target (uniform weights, a burn-in of 40 %), and the compute of
    one round of its first method."""
    cells = {}
    for method, table in tables.items():
        cost = SYNTHETIC_METHODS[method][1]
        flat = grid_index(table["cx"], table["cy"], SYNTHETIC_RANGE, SYNTHETIC_RANGE, SYNTHETIC_SETTINGS.n_bins)
        n = len(flat)
        cells[method] = cell_history(
            flat, table["mc_step"], np.zeros(n, dtype=np.int64), np.ones(n, dtype=bool), lambda mask: np.zeros(int(mask.sum())),
            0.4, estimator="uniform", compute_of=lambda rounds, c=cost: c * np.asarray(rounds, dtype=float),
            settings=SYNTHETIC_SETTINGS)
    return cells, 1.0


# ------------------------------------------------------------------------------------------------ the model
_SMALL = WalkModelSettings(walkers=12, rounds=260, burn=60, n_levels=40, n_cells=300)
#: analysis -> name -> settings of a short run of the model
MODEL_RUNS: dict[str, dict[str, WalkModelSettings]] = {
    "coverage": {
        "edm_d2": replace(_SMALL, rounds=200),
        "single_d2": replace(_SMALL, rounds=200, mode="single"),
        "edm_d1": replace(_SMALL, rounds=200, dimensions=1, n_cells=60),
        "edm_d3": replace(_SMALL, rounds=120, dimensions=3, n_cells=900, seed=3),
    },
    "first_passage": {"plain": _SMALL, "wide": replace(_SMALL, cell_width=1.0, seed=1, biasfactor=30.0)},
    "levels": {"plain": replace(_SMALL, barrier=100.0), "gamma5": replace(_SMALL, biasfactor=5.0, barrier=100.0)},
    "memory": {"plain": _SMALL},
    "capture": {"plain": _SMALL, "wide": replace(_SMALL, cell_width=1.0, domain_height=6.0)},
}


# ------------------------------------------------------------------------------------------------ compute
#: made-up logs of four runs: (run, method, device type, time the log was written, [(round, seconds)]). The first
#: run ran on two types of device and was restarted once; the second ran on the other type only; the fourth has a
#: type that no run of its method shares with the reference type.
COMPUTE_LOGS = [
    ("t1/opes_metad", "opes_metad", "A100", 1.0, [(1, 10.0), (2, 11.0), (3, 12.0), (4, 30.0)]),
    ("t1/opes_metad", "opes_metad", "A100", 2.0, [(3, 9.0), (4, 9.5), (5, 10.5)]),  # restarts at round 3
    ("t1/opes_metad", "opes_metad", "L40S", 3.0, [(6, 14.0), (7, 15.0), (9, 16.0)]),
    ("t2/opes_metad", "opes_metad", "L40S", 1.0, [(1, 20.0), (2, 22.0), (3, 21.0)]),
    ("t3/opes_metad", "opes_metad", "A100", 1.0, [(1, 8.0), (2, 8.5)]),
    ("t3/opes_metad", "opes_metad", "A100", 2.0, [(11, 8.0), (12, 9.0)]),  # continues: its first round is beyond 10
    ("t4/iid", "iid", "H200", 1.0, [(1, 5.0), (2, 6.0)]),
]

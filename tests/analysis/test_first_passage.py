"""First-passage times, occupation numbers and memory on walks whose answers are known: periodic visits, independent
draws, a two-state Markov chain, and Gaussian autoregressive walkers."""
from __future__ import annotations

import numpy as np
import pytest

from tps_cofolding.analysis import first_passage as fp
from tps_cofolding.analysis.settings import WalkSettings


def test_a_table_of_walkers_becomes_rounds_by_walkers_and_other_layouts_are_refused():
    rounds = np.repeat(np.arange(1, 4), 2)
    (x,) = fp.walker_table(rounds, np.arange(6.0))
    assert x.tolist() == [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]]
    with pytest.raises(ValueError, match="same walkers"):
        fp.walker_table(np.array([1, 1, 2, 3, 3, 3]), np.arange(6.0))
    assert fp.walker_table(np.array([1, 1, 2, 3, 3, 3]), np.arange(6.0), check=False)[0].shape == (3, 2)


def test_blocks_of_grid_cells():
    assert fp.grid_position(np.array([2.0, 3.5]), (2.0, 4.0), 8).tolist() == [0.0, 6.0]
    gx = np.array([0.0, 1.9, 2.0, 7.99, 8.0, np.nan, -0.1])
    gy = np.array([0.0, 0.0, 3.5, 7.99, 1.0, 1.0, 1.0])
    assert fp.block_index(gx, gy, 8, 2).tolist() == [0, 0, 1 * 4 + 1, 3 * 4 + 3, -1, -1, -1]
    assert fp.block_index(gx, gy, 8, 1)[2] == 2 * 8 + 3
    domain = np.zeros((4, 4), dtype=bool)
    domain[:2, :2] = True  # the whole first block
    domain[2, 0] = domain[2, 1] = True  # half of the third
    domain[0, 2] = True  # a quarter of the second
    assert fp.domain_blocks(domain.ravel(), 4, 2).tolist() == [True, False, True, False]
    assert fp.lag_grid(100, 5).tolist() == [1, 3, 10, 32, 100]


def test_periodic_visits_have_an_exact_mean_first_passage_time():
    period, n_rounds = 7, 700
    visits = np.zeros((n_rounds, 3), dtype=bool)
    visits[::period, 0] = visits[3::period, 1] = True
    tau, censored = fp.first_passage_stationary(visits[:, :2])
    assert tau == pytest.approx((period - 1) / 2)  # waits 0, 6, 5, ..., 1 in every period
    assert censored == pytest.approx((6 + 3) / (2 * n_rounds))  # the starts after each walker's last visit
    # a walker that never visits counts the length of the record for every start
    assert fp.first_passage_stationary(visits[:, 2:])[0] == n_rounds and fp.first_passage_stationary(visits[:, 2:])[1] == 1.0


def test_crossings_of_a_level_by_a_square_wave():
    half, n_rounds = 5, 500
    heights = np.where((np.arange(n_rounds) // half) % 2 == 0, 0.0, 2.0)[:, None]
    tau, censored = fp.level_passage(heights, 1.0)
    # a crossing every five rounds from round 5 to round 495; a start on a crossing waits a whole gap, so a gap g
    # holds waits g, g - 1, ..., 1; the gap that closes the record is ten rounds long
    assert tau == pytest.approx((98 * 15 + 55) / n_rounds)
    assert censored == pytest.approx(half / n_rounds)
    assert fp.level_passage(heights, 5.0) == (n_rounds, 1.0)


def test_independent_draws_wait_one_over_p_and_obey_the_occupation_identity():
    rng = np.random.default_rng(0)
    n_rounds, n_walkers, n_blocks = 6000, 60, 9
    p = np.array([0.3, 0.2, 0.15, 0.1, 0.08, 0.07, 0.05, 0.03, 0.02])
    blocks = rng.choice(n_blocks, size=(n_rounds, n_walkers), p=p)
    summary, table = fp.occupation_walk(blocks, np.ones(n_blocks, dtype=bool), WalkSettings(batch_lengths=(100,)), start=0)
    assert table["b"].tolist() == list(range(n_blocks)) and summary["blocks_scored"] == n_blocks
    assert table["pi"] == pytest.approx(p, rel=0.05)
    assert table["E_tau"] == pytest.approx(1 / p - 1, rel=0.08)
    for side in ("v_fp", "v_walkers", "v_batch100"):
        assert table[side] == pytest.approx(1 / p - 1, rel=0.45)
    assert summary["ratio_fp_over_walkers_median"] == pytest.approx(1.0, abs=0.25)
    assert summary["move_share"] == pytest.approx(1 - (p ** 2).sum(), abs=0.01)
    assert summary["mean_censored"] < 0.02 and summary["mean_visiting"] == 1.0


def two_state_walk(a: float, b: float, n_rounds: int, n_walkers: int, seed: int) -> np.ndarray:
    """Walkers on two states: from 0 to 1 with probability ``a``, back with ``b``, started at stationarity."""
    rng = np.random.default_rng(seed)
    state = (rng.random(n_walkers) < a / (a + b)).astype(int)
    out = np.empty((n_rounds, n_walkers), dtype=int)
    for t in range(n_rounds):
        out[t] = state
        flip = rng.random(n_walkers) < np.where(state == 0, a, b)
        state = np.where(flip, 1 - state, state)
    return out


def test_a_two_state_chain_has_the_first_passage_time_and_the_occupation_variance_of_its_rates():
    a, b = 0.02, 0.06
    blocks = two_state_walk(a, b, 40000, 30, seed=1)
    pi1 = a / (a + b)
    tau1 = (1 - pi1) / a  # from stationarity: in state 0 with probability 1 - pi, then a geometric wait
    summary, table = fp.occupation_walk(blocks, np.array([False, True]), WalkSettings(batch_lengths=(2000,)), start=0)
    assert table["pi"][0] == pytest.approx(pi1, rel=0.05) and table["E_tau"][0] == pytest.approx(tau1, rel=0.06)
    exact = 2 * tau1 + 1 - 1 / pi1
    assert table["v_fp"][0] == pytest.approx(exact, rel=0.08)
    assert table["v_batch2000"][0] == pytest.approx(exact, rel=0.25) and table["v_walkers"][0] == pytest.approx(exact, rel=0.6)
    # memory: far more than the 1 / pi - 1 = 3 of independent draws
    assert exact > 20 * (1 / pi1 - 1)


def test_the_watched_walk_is_the_walk_when_every_round_is_watched():
    blocks = two_state_walk(0.1, 0.1, 3000, 5, seed=2)
    trace, total = fp.trace_first_passage([blocks[:, w] for w in range(5)], [0, 1])
    assert total == 15000
    for b in (0, 1):
        tau, _ = fp.first_passage_stationary(blocks == b)
        assert trace[b][1] == pytest.approx(tau) and trace[b][0] == pytest.approx((blocks == b).mean())
    assert fp.trace_first_passage([np.array([], dtype=int), np.array([3, 3])], [3, 4])[0] == {3: (1.0, 0.0)}


def test_the_error_of_a_memoryless_walk_is_its_shot_noise():
    rng = np.random.default_rng(3)
    n_rounds, n_walkers = 3000, 40
    p = np.full(8, 1 / 8)
    blocks = rng.choice(8, size=(n_rounds, n_walkers), p=p)
    in_domain = np.array([True] * 6 + [False] * 2)
    res = fp.error_from_walk(blocks, in_domain, [10, 100, 1000, 3000, 9000], [5.0, 50.0, 500.0, 1500.0, 4500.0],
                             [0.5, 0.2, 0.05, 0.03, 0.01], WalkSettings())
    assert [q["round"] for q in res["curve"]] == [100, 1000, 3000]  # below the first round and beyond the record: left out
    assert res["pi_domain"] == pytest.approx(0.75, abs=0.01) and res["n_blocks"] == 6
    assert res["A2_fp"] == pytest.approx(7.0, rel=0.1) and res["A2_memoryless"] == pytest.approx(7.0, rel=0.02)
    assert res["A2_trace"] == pytest.approx(5.0, rel=0.1)  # on the domain alone each bin holds a sixth
    for q in res["curve"]:
        assert q["N"] == n_walkers * (q["round"] - int(np.ceil(0.4 * q["round"])))
        assert q["eps_fp"] == pytest.approx(q["eps_memoryless"], rel=0.06)
        assert q["eps_var_raw"] == pytest.approx(q["eps_memoryless"], rel=0.3)
        assert q["eps_var_centred"] < q["eps_var_raw"] and q["blocks_seen"] == 6
    assert res["curve"][0]["eps_measured"] == 0.2 and res["curve"][0]["x"] == 50.0


def autoregressive(rho: float, n_rounds: int, n_walkers: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = np.empty((n_rounds, n_walkers, 2))
    z[0] = rng.standard_normal((n_walkers, 2))
    for t in range(1, n_rounds):
        z[t] = rho * z[t - 1] + np.sqrt(1 - rho ** 2) * rng.standard_normal((n_walkers, 2))
    return z


def test_the_memory_time_of_autoregressive_walkers():
    rho, n = 0.9, 40
    z = autoregressive(rho, 6000, 30, seed=4)
    gx, gy = (z[..., 0] + 4) / 8 * n, (z[..., 1] + 4) / 8 * n
    settings = WalkSettings(block=5, max_lag=400, n_lags=40, skip_fraction=3)
    blocks = fp.block_index(gx, gy, n, settings.block)
    in_domain = np.zeros(64, dtype=bool)
    in_domain[[27, 28, 35, 36]] = True  # the four blocks around the centre
    summary, table = fp.occupation_walk(blocks, in_domain, settings)
    excess = table["E_tau"] - (table["inv_pi"] - 1)
    res = fp.memory_time(gx, gy, in_domain, excess, n, settings)
    k = np.arange(1, 400)
    exact = float((1 / (1 - rho ** (2 * k)) - 1).sum())
    assert res["T_gaussian_closure"] == pytest.approx(exact, rel=0.1)
    assert res["tau_int_cv"] == pytest.approx([rho / (1 - rho)] * 2, rel=0.2)
    assert res["C_at"][1] == pytest.approx([rho, rho], abs=0.02) and res["max_lag"] <= 400
    # the returns and the first-passage excess see the same memory, to the accuracy of blocks that are not small
    assert res["T_from_return_ratio"] == pytest.approx(res["T_gaussian_closure"], rel=0.6)
    assert res["excess_mean"] == pytest.approx(res["T_from_return_ratio"], rel=0.6)
    assert summary["ratio_fp_over_walkers_median"] == pytest.approx(1.0, abs=0.35)


def test_the_height_walk_of_a_reflected_diffusion():
    rng = np.random.default_rng(5)
    d, n_rounds, n_walkers = 0.3, 3000, 200
    u = np.empty((n_rounds, n_walkers))
    u[0] = rng.uniform(0, 10, n_walkers)
    for t in range(1, n_rounds):  # free diffusion between reflecting walls at 0 and 10: a flat stationary density
        step = u[t - 1] + np.sqrt(2 * d) * rng.standard_normal(n_walkers)
        step = np.abs(step)
        u[t] = np.where(step > 10, 20 - step, step)
    u[:, 0] = np.nan  # a walker off the grid is left out
    res = fp.height_walk(u, WalkSettings(levels=(5.0,), height_max=10.0, diffusion_ranges=((2, 8),)))
    assert res["walkers_used"] == n_walkers - 1 and res["rounds"] == 2000
    # away from the walls the increments are free; near them the reflection shortens some
    assert res["D_u"]["1_2-8"] == pytest.approx(d, rel=0.05) and res["D_u"][1] == pytest.approx(d, rel=0.15)
    assert res["mean_u"] == pytest.approx(5.0, rel=0.05)
    level = res["levels"][5.0]
    # a flat density between 0 and L: the mean first-passage time to the middle is L^2 / (12 D) by quadrature
    assert level["quad_D0.3"] == pytest.approx(100 / (12 * d), rel=0.1)
    assert level["measured"] == pytest.approx(level["quad_D1"], rel=0.35)

"""MBAR over a ladder of replicas on a ladder whose weights are known in closed form, and the small readers beside
it. The estimator on real restart states is compared with the original in ``test_comparison_port.py``."""
from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.special import logsumexp

from tps_cofolding.analysis.ladder import (
    LadderStates,
    exchange_statistics,
    final_bias_status,
    ladder_mbar_log_weights,
    prefix_ess_fraction,
    replica_cuts,
)

MU = (0.0, 1.0, 2.0)


def gaussian_ladder(n_per_replica: int = 20000, seed: int = 0) -> tuple[LadderStates, np.ndarray]:
    """Three replicas of a standard normal model: replica ``k`` samples it tilted to the mean ``MU[k]``.

    With the reduced potential ``u_k(x) = -mu_k x + mu_k^2 / 2`` the density of replica ``k`` is
    ``exp(-x^2 / 2 - u_k)`` up to the model's normalisation, a unit normal about ``mu_k`` with ``f_k = 0``. The
    untempered replica is the model itself.
    """
    rng = np.random.default_rng(seed)
    x = np.concatenate([rng.standard_normal(n_per_replica) + mu for mu in MU])
    replica = np.repeat(np.arange(3), n_per_replica)
    u_kn = np.array([-mu * x + mu ** 2 / 2 for mu in MU])
    return LadderStates(replica=replica, u_kn=u_kn, labels=[f"replica {k}" for k in range(3)]), x


def test_the_weights_of_a_three_replica_ladder_are_the_known_ones():
    states, x = gaussian_ladder()
    keep = np.ones(len(x), dtype=bool)
    log_w, summary = ladder_mbar_log_weights(states, keep)
    assert summary["converged"] and summary["n_k"] == [20000] * 3 and summary["states"] == states.labels
    assert logsumexp(log_w) == pytest.approx(0.0, abs=1e-10)
    # every replica is normalised, so f_k = 0, and the weight of a sample is 1 / sum_k N_k exp(-u_k(x))
    assert summary["f_k"] == pytest.approx([0.0, 0.0, 0.0], abs=0.03)
    known = -logsumexp(np.log(20000.0) - states.u_kn, axis=0)
    assert log_w - logsumexp(log_w) == pytest.approx(known - logsumexp(known), abs=0.05)
    w = np.exp(log_w)
    assert (w * x).sum() == pytest.approx(0.0, abs=0.03) and (w * x ** 2).sum() == pytest.approx(1.0, abs=0.04)
    assert (w * (x > 2.5)).sum() == pytest.approx(0.00621, rel=0.15)  # a tail the tilted replicas sample well
    assert 0 < summary["ess_fraction"] < 1


def test_one_replica_is_importance_sampling_with_its_own_bias():
    states, x = gaussian_ladder()
    alone = LadderStates(replica=np.zeros(20000, dtype=int), u_kn=states.u_kn[2:3, 40000:], labels=["tilted"])
    log_w, summary = ladder_mbar_log_weights(alone, np.ones(20000, dtype=bool))
    u = alone.u_kn[0]
    assert log_w == pytest.approx(u - logsumexp(u), abs=1e-9) and summary["n_k"] == [20000]
    assert (np.exp(log_w) * x[40000:]).sum() == pytest.approx(0.0, abs=0.1)
    # the untempered replica of the ladder alone: the model itself, equal weights
    log_w0, summary0 = ladder_mbar_log_weights(states, np.ones(len(x), dtype=bool), max_replica=0)
    assert log_w0 == pytest.approx(np.full(20000, -np.log(20000.0))) and summary0["ess_fraction"] == pytest.approx(1.0)


def test_a_selection_solves_over_the_replicas_it_holds():
    states, x = gaussian_ladder(4000, seed=1)
    keep = states.replica != 1
    log_w, summary = ladder_mbar_log_weights(states, keep)
    assert summary["states"] == ["replica 0", "replica 2"] and len(log_w) == 8000
    assert (np.exp(log_w) * x[keep]).sum() == pytest.approx(0.0, abs=0.08)
    assert ladder_mbar_log_weights(states, keep, max_replica=1)[1]["states"] == ["replica 0"]
    with pytest.raises(ValueError, match="no samples"):
        ladder_mbar_log_weights(states, np.zeros(len(x), dtype=bool))


def test_cuts_of_a_ladder_and_the_effective_samples_below_each():
    assert replica_cuts(4) == [0, 1, 2, 3] and replica_cuts(1) == [0]
    assert replica_cuts(119) == [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 118]
    with np.errstate(divide="ignore"):
        log_w = np.log(np.array([1.0, 1.0, 1.0, 1.0, 4.0, 0.0]))  # the last sample carries no weight
        zero_first = np.log(np.array([0.0, 1.0]))
    replica = np.array([0, 0, 1, 1, 2, 2])
    assert prefix_ess_fraction(log_w, replica, 4) == [1.0, 1.0, pytest.approx(0.64), pytest.approx(0.64)]
    assert prefix_ess_fraction(zero_first, np.array([0, 1]), 2) == [None, 1.0]


def test_how_much_of_a_selection_the_final_biases_do_not_describe(tmp_path):
    rounds = np.array([10, 20, 30, 40])
    assert final_bias_status(None, rounds)["share_kept_before_freeze"] == 1.0
    assert final_bias_status(tmp_path, rounds) == {"biases_frozen": False, "update_until": None,
                                                   "share_kept_before_freeze": 1.0, "occupancy_found": False}
    (tmp_path / "occupancy.json").write_text(json.dumps({"frozen": True, "update_until": 20, "completed_round": 40}))
    assert final_bias_status(tmp_path, rounds) == {"biases_frozen": True, "update_until": 20,
                                                   "share_kept_before_freeze": 0.5, "occupancy_found": True}
    (tmp_path / "occupancy.json").write_text(json.dumps({"frozen": False, "update_until": 20}))
    assert final_bias_status(tmp_path, rounds)["share_kept_before_freeze"] == 1.0
    assert final_bias_status(tmp_path, np.array([], dtype=int))["share_kept_before_freeze"] == 0.0


def test_exchange_statistics_from_a_restart_state(tmp_path):
    import torch

    state = {
        "replica_ladder": [{"replica_idx": 0, "gamma": 1.0, "n_walkers": 3}, {"replica_idx": 1, "gamma": 0.9},
                           {"replica_idx": 2, "gamma": 0.8, "n_walkers": 2}],
        # the files spell a pair of replicas ``rung_pair``
        "event_stats": [{"move": "exchange", "rung_pair": [0, 1], "accepted": True},
                        {"move": "exchange", "rung_pair": [1, 0], "accepted": False},
                        {"move": "shoot", "accepted": True},
                        {"move": "exchange", "rung_pair": [7, 8], "accepted": True}],
    }
    torch.save(state, tmp_path / "state.pt")
    stats = exchange_statistics(tmp_path / "state.pt")
    assert stats.score_scale.tolist() == [1.0, 0.9, 0.8] and stats.walkers.tolist() == [3, 1, 2]
    assert stats.tried.tolist() == [2.0, 0.0] and stats.accepted.tolist() == [1.0, 0.0]
    assert stats.acceptance[0] == 0.5 and np.isnan(stats.acceptance[1])

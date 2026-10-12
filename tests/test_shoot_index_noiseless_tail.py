"""Shoot indices whose suffix injects no noise are never proposed.

On Algorithm 18 a step with ``sigma_{k+1} <= gamma_min`` is deterministic, and
a suffix move replays the stored rigid motions. A shoot index in that tail
regenerates the current path: ``Delta V = 0``, the move is accepted, the round
deposits a kernel at the unchanged point and the pCN controller counts a free
acceptance. On the 200-step Boltz-2 ladder the EDM law put about 16% of its
mass there.

The law now conditions on a noisy suffix: a draw that snaps into the tail is
discarded and redrawn. Noisy indices keep their relative odds, so the law of
every move that can change the path is unchanged.
"""

from __future__ import annotations

import math
import random

import pytest
import torch

from tps_cofolding.backends.af3.params import AF3Params, af3_schedule, native_sigma_ladder
from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore
from tps_cofolding.evaluation.tps.boltz_heun_kernel import BoltzHeunKernel
from tps_cofolding.evaluation.tps.loop import (
    ShootIndexConfig,
    _sample_shoot_index,
    batched_suffix_for_replica,
)
from tps_cofolding.evaluation.tps.pcn import PCNConfig, PCNRhoController
from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig
from tps_cofolding.evaluation.tps.replica_exchange import (
    OneOPESProgress,
    OneOPESRunState,
    ReplicaState,
    _pcn_replicas_cross_batched,
    _shoot_replicas_cross_batched,
)
from tests.mock_boltz_diffusion import GaussianPosteriorMockDiffusion
from tests.test_replica_exchange import MockBias

EDM = ShootIndexConfig(mode="edm")


class _SeqZ(random.Random):
    """``gauss(0, 1)`` returns the given draws in order."""

    def __init__(self, zs: list[float]) -> None:
        super().__init__(0)
        self._zs = list(zs)
        self.n_gauss = 0

    def gauss(self, mu: float = 0.0, sigma: float = 1.0) -> float:
        self.n_gauss += 1
        return self._zs.pop(0)


def _boltz2(n_steps: int = 200) -> tuple[list[float], list[float]]:
    """Native Boltz-2 ladder and its per-step injected noise variance."""
    params = AF3Params(sigma_min=1e-4)
    sigmas = native_sigma_ladder(params, n_steps)
    return sigmas, [s.noise_var for s in af3_schedule(params, sigmas)]


def _edm_probs(sigmas: list[float], L: int, cfg: ShootIndexConfig) -> dict[int, float]:
    """Exact mass of each node under nearest-log-sigma snapping of the EDM draw."""
    cand = [k for k in range(L) if sigmas[k] > 0.0]
    logs = [math.log(sigmas[k]) for k in cand]
    mu = math.log(cfg.sigma_data) + cfg.p_mean

    def cdf(log_s: float) -> float:
        if log_s == math.inf:
            return 1.0
        if log_s == -math.inf:
            return 0.0
        return 0.5 * (1.0 + math.erf((log_s - mu) / (cfg.p_std * math.sqrt(2.0))))

    out = {}
    for i, k in enumerate(cand):
        hi = math.inf if i == 0 else 0.5 * (logs[i - 1] + logs[i])
        lo = -math.inf if i == len(cand) - 1 else 0.5 * (logs[i] + logs[i + 1])
        out[k] = cdf(hi) - cdf(lo)
    return out


def test_edm_law_on_the_boltz2_ladder_puts_a_sixth_of_its_mass_in_the_tail() -> None:
    sigmas, noise_var = _boltz2()
    first_tail = next(k for k, q in enumerate(noise_var) if q <= 0.0)
    assert first_tail == 154
    assert sigmas[first_tail + 1] <= 1.0 < sigmas[first_tail]
    probs = _edm_probs(sigmas, 200, EDM)
    p_tail = sum(p for k, p in probs.items() if k >= first_tail)
    assert p_tail == pytest.approx(0.1571, abs=5e-4)


def test_edm_law_conditions_on_a_noisy_suffix() -> None:
    """No tail index; noisy indices keep their odds (no lumping on the last one)."""
    sigmas, noise_var = _boltz2()
    probs = _edm_probs(sigmas, 200, EDM)
    noisy = {k: p for k, p in probs.items() if noise_var[k] > 0.0}
    z = sum(noisy.values())
    rng = random.Random(20261011)
    n = 40_000
    counts: dict[int, int] = {}
    for _ in range(n):
        k = _sample_shoot_index(200, rng, sigmas=sigmas, config=EDM, noise_var=noise_var)
        counts[k] = counts.get(k, 0) + 1
    assert max(counts) == 153
    tv = 0.5 * sum(abs(counts.get(k, 0) / n - p / z) for k, p in noisy.items())
    assert tv < 0.02
    # Snapping onto the noisy nodes alone would move the whole tail onto k = 153.
    assert counts[153] / n == pytest.approx(noisy[153] / z, abs=0.004)


def test_noisy_draw_is_kept_and_tail_draw_is_redrawn() -> None:
    sigmas, noise_var = _boltz2()
    z_noisy, z_tail = 0.0, -2.0
    plain = _sample_shoot_index(200, _SeqZ([z_noisy]), sigmas=sigmas, config=EDM)
    assert _sample_shoot_index(200, _SeqZ([z_tail]), sigmas=sigmas, config=EDM) >= 154

    rng = _SeqZ([z_noisy])
    assert _sample_shoot_index(200, rng, sigmas=sigmas, config=EDM, noise_var=noise_var) == plain
    assert rng.n_gauss == 1

    rng = _SeqZ([z_tail, z_tail, z_noisy])
    assert _sample_shoot_index(200, rng, sigmas=sigmas, config=EDM, noise_var=noise_var) == plain
    assert rng.n_gauss == 3


def test_uniform_law_stops_at_the_last_noisy_index() -> None:
    noise_var = [0.5] * 6 + [0.0] * 4
    rng = random.Random(3)
    draws = {_sample_shoot_index(10, rng, noise_var=noise_var) for _ in range(500)}
    assert draws == set(range(1, 6))


def test_law_without_a_noisy_suffix_raises() -> None:
    sigmas, noise_var = _boltz2()
    with pytest.raises(ValueError, match="noise"):
        _sample_shoot_index(
            200, random.Random(0), sigmas=sigmas, config=EDM, noise_var=noise_var,
            shoot_min_frac=0.9,
        )


# --- production call sites -------------------------------------------------

MASK = torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0]])
N_STEPS = 12
N_SLOTS = 4
N_ROUNDS = 12
#: sigma = 16 exp(-4 + 1.5 Z): 86% of unrestricted draws snap into the tail.
LOW_EDM = ShootIndexConfig(mode="edm", p_mean=-4.0)


class _RecordingBias(MockBias):
    """Flat bias (every move accepted) that remembers the round of each deposit."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.rounds: list[int] = []

    def update(self, cv_committed, mc_step: int) -> None:
        super().update(cv_committed, mc_step)
        self.rounds.append(int(mc_step))


def _af3_state() -> tuple[BoltzHeunKernel, OneOPESRunState, list[float]]:
    diffusion = GaussianPosteriorMockDiffusion(mode_variance=100.0)
    diffusion.gamma_0 = 0.8
    core = BoltzSamplerCore(diffusion, MASK, {}, multiplicity=1, sampling_solver="af3")
    core.build_schedule(N_STEPS)
    kernel = BoltzHeunKernel(core, n_steps=N_STEPS, schedule_power=0.0)
    torch.manual_seed(7)
    batch = kernel.generate_path(batch_size=N_SLOTS)
    replicas = [
        ReplicaState(
            config=ReplicaConfig(kbt=2.5),
            path=batched_suffix_for_replica(batch, w),
            explore_bias=_RecordingBias(scale=0.0),
            walker_idx=w,
        )
        for w in range(N_SLOTS)
    ]
    state = OneOPESRunState(
        replicas=replicas,
        completed_round=0,
        exchange_round=0,
        replica0_terminals=[],
        replica0_samples=[],
        all_replica_samples=[],
        progress=OneOPESProgress(
            0, 0, 0, 0,
            per_replica=[{"n_shoot": 0, "n_shoot_accepted": 0} for _ in replicas],
        ),
        event_stats=[],
    )
    state.pcn_rho_controller = PCNRhoController(rho=0.8, enabled=True)
    noise_var = [float(q) for q in replicas[0].path.step_noise_var]
    return kernel, state, noise_var


@pytest.mark.parametrize("move", ["pcn", "shoot"])
def test_tail_index_never_counts_an_acceptance_or_deposits(move, monkeypatch) -> None:
    import tps_cofolding.evaluation.tps.fes_box_occupancy as occupancy

    # Bias frozen, so the controller adapts on every pCN outcome it is shown.
    monkeypatch.setattr(occupancy, "current_update_until", lambda biases: 0)
    kernel, state, noise_var = _af3_state()
    assert 0.0 in noise_var and noise_var[0] > 0.0  # the ladder has a tail

    shoot_round: dict[int, int] = {}
    generate_suffix = kernel.generate_suffix
    current_round = [0]

    def spy(*args, **kwargs):
        shoot_round[current_round[0]] = int(kwargs["start_step"])
        return generate_suffix(*args, **kwargs)

    monkeypatch.setattr(kernel, "generate_suffix", spy)
    rng = random.Random(11)
    for mc_step in range(1, N_ROUNDS + 1):
        current_round[0] = mc_step
        common = dict(
            mc_step=mc_step, kernel=kernel, cv_fn=lambda x: x.reshape(x.shape[0], -1)[:, :2].double(),
            rng=rng, leading_ndim=2, shoot_index_config=LOW_EDM,
        )
        if move == "pcn":
            _pcn_replicas_cross_batched(state, pcn_config=PCNConfig(rho=0.8), **common)
        else:
            _shoot_replicas_cross_batched(state, **common)

    tail = {k for k, q in enumerate(noise_var) if q <= 0.0}
    assert sorted(shoot_round) == list(range(1, N_ROUNDS + 1))
    # Every counted acceptance and every deposit comes from a noisy round.
    events = state.event_stats
    assert [e for e in events if e["accepted"] and shoot_round[e["step"]] in tail] == []
    for rep in state.replicas:
        assert [r for r in rep.explore_bias.rounds if shoot_round[r] in tail] == []
    assert not tail & set(shoot_round.values())
    # Every round is a real move: one outcome and one deposit per slot.
    assert len(events) == N_ROUNDS * N_SLOTS
    assert all(len(rep.explore_bias.rounds) == N_ROUNDS for rep in state.replicas)
    controller = state.pcn_rho_controller
    assert controller.step == (N_ROUNDS * N_SLOTS if move == "pcn" else 0)

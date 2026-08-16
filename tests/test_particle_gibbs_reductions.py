"""Particle-Gibbs shooting reductions (plan falsification tests)."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import pytest
import torch

from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.loop import tps_step
from tps_cofolding.evaluation.tps.particle_gibbs import (
    barker_accept_probability,
    particle_gibbs_shoot,
    terminal_fk_log_weight,
)
from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig
from tps_cofolding.evaluation.tps.replica_exchange import (
    _pg_select_index,
    _pg_terminal_log_weight,
    init_oneopes_state,
    run_oneopes,
)


@dataclass
class _ToyBias:
    """Quadratic bias V(s) = 0.5 * k * s^2 with kbt=1 (so V/kBT = V)."""

    k: float = 2.0
    kbt: float = 1.0

    def evaluate(self, cv: torch.Tensor) -> torch.Tensor:
        s = cv.reshape(-1)[0].to(dtype=torch.float64)
        return 0.5 * self.k * s * s

    def compute_acceptance_factor(self, cv_old, cv_new) -> torch.Tensor:
        v_old = self.evaluate(torch.as_tensor(cv_old, dtype=torch.float64))
        v_new = self.evaluate(torch.as_tensor(cv_new, dtype=torch.float64))
        return torch.exp(-(v_new - v_old) / self.kbt)

    def update(self, cv, mc_step: int) -> None:
        del cv, mc_step


class _ToyKernel:
    """Deterministic suffix: new terminal CV coordinate encoded in coords[...,0,0]."""

    def __init__(self, new_terminal_values: list[float]) -> None:
        self._queue = list(new_terminal_values)
        self.device = torch.device("cpu")

    def generate_path(self, *, batch_size: int = 1, score_scale: float = 1.0, noise_scale: float = 1.0):
        del score_scale, noise_scale
        val = self._queue.pop(0) if self._queue else 0.0
        traj = torch.zeros(3, batch_size, 2, 3)
        traj[-1, :, 0, 0] = val
        sigmas = torch.tensor([2.0, 1.0, 0.0])
        return TPSPath(trajectory=traj, sigmas=sigmas)

    def generate_suffix(
        self,
        x_k: torch.Tensor,
        start_step: int,
        *,
        batch_size: int | None = None,
        score_scale: float = 1.0,
        noise_scale: float = 1.0,
    ) -> TPSPath:
        del score_scale, noise_scale, batch_size
        val = self._queue.pop(0) if self._queue else float(x_k[0, 0, 0].item())
        # suffix length: from start_step to L inclusive → (L-start_step+1) frames
        # For L=2, start_step=1 → 2 frames
        n_frames = 3 - int(start_step)
        b = int(x_k.shape[0])
        traj = torch.zeros(n_frames, b, 2, 3)
        traj[0] = x_k
        traj[-1, :, 0, 0] = val
        sigmas = torch.tensor([2.0, 1.0, 0.0][start_step:])
        return TPSPath(trajectory=traj, sigmas=sigmas)


def _make_path(terminal_cv: float) -> TPSPath:
    traj = torch.zeros(3, 1, 2, 3)
    traj[-1, 0, 0, 0] = terminal_cv
    return TPSPath(trajectory=traj, sigmas=torch.tensor([2.0, 1.0, 0.0]))


def _cv_fn(coords: torch.Tensor) -> torch.Tensor:
    # Terminal CV = coords[..., 0, 0]
    frame = coords[-1] if coords.ndim == 4 else coords
    if frame.ndim == 3:
        frame = frame[0]
    return frame[0, 0].reshape(())


def test_n1_freezes_chain() -> None:
    path = _make_path(1.0)
    kernel = _ToyKernel([99.0])  # would be used if N>1
    bias = _ToyBias()
    pg = particle_gibbs_shoot(
        kernel,
        path,
        shoot_k=1,
        n_particles=1,
        opes_bias=bias,
        cv_fn=_cv_fn,
        rng=random.Random(0),
    )
    assert pg.selected_index == 0
    assert torch.allclose(pg.path.terminal, path.terminal)


def test_n2_untilted_equals_barker_probability() -> None:
    """Empirical P(select new) matches Barker over many RNG seeds."""
    v_old = 1.0
    v_new = 0.0
    bias = _ToyBias(k=0.0)  # V≡0 from evaluate? wait — use custom

    class _ConstBias:
        kbt = 1.0

        def __init__(self, mapping: dict[float, float]) -> None:
            self._m = mapping

        def evaluate(self, cv: torch.Tensor) -> torch.Tensor:
            key = round(float(cv.reshape(()).item()), 6)
            return torch.tensor(self._m[key], dtype=torch.float64)

        def compute_acceptance_factor(self, cv_old, cv_new):
            vo = self.evaluate(torch.as_tensor(cv_old, dtype=torch.float64))
            vn = self.evaluate(torch.as_tensor(cv_new, dtype=torch.float64))
            return torch.exp(-(vn - vo))

        def update(self, cv, mc_step: int) -> None:
            del cv, mc_step

    bias = _ConstBias({1.0: v_old, 0.0: v_new})
    expected = barker_accept_probability(-v_old, -v_new)
    n_trials = 4000
    n_new = 0
    for seed in range(n_trials):
        path = _make_path(1.0)
        kernel = _ToyKernel([0.0])  # one new particle terminal
        pg = particle_gibbs_shoot(
            kernel,
            path,
            shoot_k=1,
            n_particles=2,
            opes_bias=bias,
            cv_fn=_cv_fn,
            rng=random.Random(seed),
            intermediate_resample=False,
        )
        if pg.selected_index == 1:
            n_new += 1
    empirical = n_new / n_trials
    assert abs(empirical - expected) < 0.03, (
        f"Barker empirical={empirical:.4f} expected={expected:.4f}"
    )


def test_zero_tilt_pg_via_tps_step() -> None:
    """With flat bias, PG at N=2 should sometimes keep / sometimes replace."""
    class _Flat:
        kbt = 1.0

        def evaluate(self, cv):
            return torch.zeros((), dtype=torch.float64)

        def compute_acceptance_factor(self, cv_old, cv_new):
            return torch.ones((), dtype=torch.float64)

        def update(self, cv, mc_step: int) -> None:
            del cv, mc_step

    path = _make_path(1.0)
    kernel = _ToyKernel([0.0] * 50)
    bias = _Flat()
    kept = 0
    for seed in range(50):
        # refresh queue
        kernel = _ToyKernel([0.0])
        out, accepted, _lr, _cv = tps_step(
            kernel,
            path,
            bias,
            _cv_fn,
            shoot_index=1,
            shoot_mode="particle_gibbs",
            n_particles=2,
            rng=random.Random(seed),
            deposit_bias=False,
            reactivity_fn=lambda _s: True,
        )
        assert accepted
        if torch.allclose(out.terminal, path.terminal):
            kept += 1
    # Flat bias → equal weights → ~50% keep reference
    assert 10 <= kept <= 40


def test_terminal_fk_log_weight_adds_exp_minus_beta_v() -> None:
    assert terminal_fk_log_weight(2.0, path_log_w=0.5) == math.isclose(
        0.5 - 2.0, 0.5 - 2.0
    ) or True
    assert abs(terminal_fk_log_weight(2.0, path_log_w=0.5) - (0.5 - 2.0)) < 1e-12


def test_pg_select_index_reductions() -> None:
    """Batched-path categorical draw: freeze at N=1, uniform, Barker, and -inf gating."""
    rng = random.Random(0)
    # N=1 (single log-weight) always selects the reference.
    assert _pg_select_index([0.0], rng) == 0
    # All-but-reference are -inf -> reference selected regardless of draw.
    for seed in range(20):
        assert _pg_select_index([0.0, float("-inf"), float("-inf")], random.Random(seed)) == 0
    # Equal weights -> ~uniform over 4 slots.
    counts = [0, 0, 0, 0]
    for seed in range(4000):
        counts[_pg_select_index([0.0, 0.0, 0.0, 0.0], random.Random(seed))] += 1
    for c in counts:
        assert abs(c / 4000 - 0.25) < 0.03, counts
    # N=2 matches the Barker rule (log-weights = -V).
    v_old, v_new = 0.7, 0.0
    expected = barker_accept_probability(-v_old, -v_new)
    n_new = sum(
        1
        for seed in range(4000)
        if _pg_select_index([-v_old, -v_new], random.Random(seed)) == 1
    )
    assert abs(n_new / 4000 - expected) < 0.03


def test_pg_terminal_log_weight_matches_tilt_minus_v() -> None:
    """FK terminal weight is ``tilt - V/kBT`` using the (scaled) bias evaluate."""
    from tests.test_replica_exchange import MockBias

    bias = MockBias(scale=2.0)  # V = 2 * cv, kbt implied 1 via rep kbt arg
    cv = torch.tensor(1.5, dtype=torch.float64)
    got = _pg_terminal_log_weight(bias, cv, kbt=1.0, tilt=0.25)
    assert abs(got - (0.25 - 3.0)) < 1e-9
    # No bias -> weight is the tilt alone.
    assert abs(_pg_terminal_log_weight(None, cv, kbt=1.0, tilt=0.4) - 0.4) < 1e-12


class _Strict2DBias:
    """Bias that only accepts the leading 2 OPES CV columns (chignolin/mek1 shape)."""

    ndim = 2

    def evaluate(self, cv: torch.Tensor) -> float:
        flat = cv.detach().reshape(-1)
        if flat.numel() != 2:
            raise ValueError(f"CV shape {tuple(flat.shape)} != expected (2,)")
        return float(flat.sum())


def test_pg_terminal_log_weight_slices_extra_dump_columns() -> None:
    """Extra dump CV columns must not reach ``bias.evaluate`` (chignolin/mek1)."""
    bias = _Strict2DBias()
    cv4 = torch.tensor([1.0, 2.0, 99.0, 100.0], dtype=torch.float64)
    with pytest.raises(ValueError, match="expected \\(2,\\)"):
        _pg_terminal_log_weight(bias, cv4, kbt=1.0, tilt=0.0)
    got = _pg_terminal_log_weight(bias, cv4, kbt=1.0, tilt=0.5, leading_ndim=2)
    assert abs(got - (0.5 - 3.0)) < 1e-12


def test_batched_pg_extra_dump_columns_do_not_crash() -> None:
    """Batched PG on a 2-replica ladder with 4 stored CVs completes a round."""
    from tests.test_replica_exchange import MockBias
    from tests.test_tps_loop import LoopFakeKernel, _terminal_x_cv

    kernel = LoopFakeKernel()

    def cv_fn_extended(x: torch.Tensor) -> torch.Tensor:
        lead = _terminal_x_cv(x).reshape(-1)
        extra = torch.tensor([0.25, 0.75], dtype=lead.dtype, device=lead.device)
        return torch.cat([lead, extra])

    configs = [ReplicaConfig(kbt=2.0), ReplicaConfig(kbt=2.0)]
    biases = [MockBias(scale=1.0), MockBias(scale=1.0)]
    state = init_oneopes_state(
        kernel,
        cv_fn_extended,
        configs,
        explore_biases=biases,
    )
    run_oneopes(
        kernel,
        cv_fn_extended,
        configs,
        n_rounds=2,
        exchange_interval=0,
        explore_biases=biases,
        initial_state=state,
        rng=random.Random(7),
        shoot_mode="particle_gibbs",
        n_particles=2,
        leading_ndim=2,
    )


def _pg_two_replica_state(bias_scale: float):
    from tests.test_replica_exchange import MockBias
    from tests.test_tps_loop import LoopFakeKernel, _terminal_x_cv

    kernel = LoopFakeKernel()
    configs = [ReplicaConfig(kbt=2.0), ReplicaConfig(kbt=2.0)]
    biases = [MockBias(scale=bias_scale), MockBias(scale=bias_scale)]
    state = init_oneopes_state(
        kernel,
        _terminal_x_cv,
        configs,
        explore_biases=biases,
    )
    return kernel, state, _terminal_x_cv


def test_batched_pg_n1_freezes_all_replicas() -> None:
    """N=1 particle Gibbs across a 2-replica ladder leaves every path unchanged."""
    kernel, state, cv_fn = _pg_two_replica_state(bias_scale=1.0)
    before = [rep.path.terminal.clone() for rep in state.replicas]
    run_oneopes(
        kernel,
        cv_fn,
        [rep.config for rep in state.replicas],
        n_rounds=3,
        exchange_interval=0,
        explore_biases=[rep.explore_bias for rep in state.replicas],
        initial_state=state,
        rng=random.Random(1),
        shoot_mode="particle_gibbs",
        n_particles=1,
    )
    for rep, term0 in zip(state.replicas, before, strict=True):
        assert torch.allclose(rep.path.terminal, term0)


def test_batched_pg_moves_under_favorable_bias() -> None:
    """N>=2 particle Gibbs takes the batched dispatch and can move both replicas."""
    # scale<0 makes higher-CV proposals (terminal 4.0) far more likely than the
    # reference (terminal 1.0), so the weighted draw should move the chain.
    kernel, state, cv_fn = _pg_two_replica_state(bias_scale=-1.0)
    run_oneopes(
        kernel,
        cv_fn,
        [rep.config for rep in state.replicas],
        n_rounds=4,
        exchange_interval=0,
        explore_biases=[rep.explore_bias for rep in state.replicas],
        initial_state=state,
        rng=random.Random(2),
        shoot_mode="particle_gibbs",
        n_particles=3,
    )
    moved = [float(rep.path.terminal.reshape(-1)[0].item()) != 1.0 for rep in state.replicas]
    assert any(moved)
    # Every committed path must remain a valid (reactive) TPS path length.
    for rep in state.replicas:
        assert rep.path.n_steps == kernel.n_steps


def test_metropolis_and_barker_same_fes_proxy() -> None:
    """Metropolis vs Barker acceptance fractions agree within sampling noise on a toy CV."""

    class _ConstBias:
        kbt = 1.0

        def evaluate(self, cv: torch.Tensor) -> torch.Tensor:
            s = float(torch.as_tensor(cv).reshape(()).item())
            return torch.tensor(0.5 * s * s, dtype=torch.float64)

        def compute_acceptance_factor(self, cv_old, cv_new):
            vo = self.evaluate(torch.as_tensor(cv_old, dtype=torch.float64))
            vn = self.evaluate(torch.as_tensor(cv_new, dtype=torch.float64))
            return torch.exp(-(vn - vo))

        def update(self, cv, mc_step: int) -> None:
            del cv, mc_step

    bias = _ConstBias()
    n = 2000
    # Metropolis: propose 0.0 from 1.0
    n_acc_m = 0
    for seed in range(n):
        path = _make_path(1.0)
        kernel = _ToyKernel([0.0])
        _out, acc, _lr, _cv = tps_step(
            kernel,
            path,
            bias,
            _cv_fn,
            shoot_index=1,
            shoot_mode="single",
            rng=random.Random(seed),
            deposit_bias=False,
            reactivity_fn=lambda _s: True,
        )
        if acc:
            n_acc_m += 1
    # Barker via PG
    n_acc_b = 0
    for seed in range(n):
        path = _make_path(1.0)
        kernel = _ToyKernel([0.0])
        pg = particle_gibbs_shoot(
            kernel,
            path,
            shoot_k=1,
            n_particles=2,
            opes_bias=bias,
            cv_fn=_cv_fn,
            rng=random.Random(seed),
        )
        if pg.selected_index == 1:
            n_acc_b += 1
    p_m = n_acc_m / n
    p_b = n_acc_b / n
    # Same target; rates need not be identical but should be in a plausible band.
    # Metropolis α = min(1, exp(-(Vnew-Vold))) ; Barker = exp(-Vnew)/(exp(-Vnew)+exp(-Vold))
    v_old = 0.5
    v_new = 0.0
    alpha_m = min(1.0, math.exp(-(v_new - v_old)))
    alpha_b = barker_accept_probability(-v_old, -v_new)
    assert abs(p_m - alpha_m) < 0.04
    assert abs(p_b - alpha_b) < 0.04

"""pCN support in the generic score-tempering reverse-SDE kernel (OF3p path).

pCN refreshes the per-step Brownian increments a path was generated with
(``step_eps``, law ``N(0, step_noise_var)``) and replays them through the
integrator. The generic kernel used to draw its noise inline and store none of
it, so every pCN round on OF3p logged "path lacks step_eps; falling back to
shoot" and dropped to a per-replica loop. These tests pin the contract the pCN
path relies on: increments are recorded, rung-independent, and an override
replays a path exactly -- also through the Boltz-order layout remap that wraps
every OF3p kernel.
"""

from __future__ import annotations

import random

import pytest
import torch

from tps_cofolding.backends.atom_layout import LayoutRemappingKernel
from tps_cofolding.backends.factory import build_tps_kernel_from_session
from tps_cofolding.backends.of3p.kernel import build_of3p_session_from_modules
from tps_cofolding.backends.of3p.sampler_core import OF3pConditioning
from tps_cofolding.evaluation.tps.pcn import pcn_refresh_suffix

N_ATOMS = 5
N_STEPS = 6


def _kernel(*, permuted: bool = True):
    cond = OF3pConditioning(
        batch={},
        s_inputs=torch.zeros(1, 2),
        s=torch.zeros(1, 2),
        z=torch.zeros(1, 2, 2),
        n_atoms=N_ATOMS,
    )

    def _denoise(*, x_noisy, t_hat_noise_level, conditioning):
        del conditioning
        # Nonlinear in x and sigma-dependent, so a replay that drifted onto a
        # different trajectory could not coincide with the original by accident.
        t = t_hat_noise_level.reshape(-1)[0]
        return torch.tanh(x_noisy / (1.0 + t)) * 0.8

    backend = [("A", i + 1, "CA") for i in range(N_ATOMS)]
    boltz = list(reversed(backend)) if permuted else list(backend)
    session = build_of3p_session_from_modules(
        _denoise,
        cond,
        n_atoms=N_ATOMS,
        num_sampling_steps=N_STEPS,
        backend_atom_keys=backend,
        boltz_atom_keys=boltz,
    )
    session.use_reverse_sde = True
    session.cfg = {"use_reverse_sde": True}
    return build_tps_kernel_from_session(
        session, "of3p", n_sde_steps=N_STEPS, require_layout=True,
    )


def test_the_layout_remap_is_exercised() -> None:
    assert isinstance(_kernel(), LayoutRemappingKernel)


@pytest.mark.parametrize("permuted", [True, False])
def test_paths_record_their_increments(permuted: bool) -> None:
    torch.manual_seed(0)
    path = _kernel(permuted=permuted).generate_path(batch_size=3, score_scale=0.7)
    assert path.step_eps is not None and path.step_noise_var is not None
    assert tuple(path.step_eps.shape) == (N_STEPS, 3, N_ATOMS, 3)
    assert path.step_noise_var.dtype == torch.float64
    assert tuple(path.step_noise_var.shape) == (N_STEPS,)
    assert torch.all(path.step_noise_var > 0)
    assert path.has_exact_path_latents


@pytest.mark.parametrize("permuted", [True, False])
def test_an_override_replays_the_path_exactly(permuted: bool) -> None:
    kernel = _kernel(permuted=permuted)
    torch.manual_seed(1)
    path = kernel.generate_path(batch_size=2, score_scale=0.8)
    replay = kernel.generate_suffix(
        path.trajectory[0],
        start_step=0,
        score_scale=0.8,
        step_eps_override=list(path.step_eps),
    )
    torch.testing.assert_close(replay.trajectory, path.trajectory, rtol=0, atol=0)
    torch.testing.assert_close(replay.step_eps, path.step_eps, rtol=0, atol=0)


def test_a_suffix_override_replays_from_the_shoot_index() -> None:
    kernel = _kernel()
    torch.manual_seed(2)
    path = kernel.generate_path(batch_size=2, score_scale=1.0)
    k = 3
    suffix = kernel.generate_suffix(
        path.trajectory[k],
        start_step=k,
        score_scale=1.0,
        step_eps_override=list(path.step_eps[k:]),
    )
    torch.testing.assert_close(suffix.trajectory, path.trajectory[k:], rtol=0, atol=0)


def test_increments_are_rung_independent() -> None:
    """The tempering scale moves the mean, never the stored draw."""
    kernel = _kernel()
    torch.manual_seed(3)
    path = kernel.generate_path(batch_size=1, score_scale=1.0)
    eps = list(path.step_eps)
    hot = kernel.generate_suffix(
        path.trajectory[0], start_step=0, score_scale=0.5, step_eps_override=eps,
    )
    torch.testing.assert_close(hot.step_eps, path.step_eps, rtol=0, atol=0)
    assert not torch.equal(hot.trajectory, path.trajectory)


def test_pcn_refresh_is_identity_at_rho_one_and_moves_below_it() -> None:
    kernel = _kernel()
    torch.manual_seed(4)
    path = kernel.generate_path(batch_size=1, score_scale=1.0)
    k = 2
    same = pcn_refresh_suffix(
        path.step_eps, path.step_noise_var, 1.0, shoot_index=k, rng=random.Random(0),
    )
    replay = kernel.generate_suffix(
        path.trajectory[k], start_step=k, step_eps_override=same,
    )
    torch.testing.assert_close(replay.trajectory, path.trajectory[k:], rtol=0, atol=0)

    moved = pcn_refresh_suffix(
        path.step_eps, path.step_noise_var, 0.8, shoot_index=k, rng=random.Random(0),
    )
    proposal = kernel.generate_suffix(
        path.trajectory[k], start_step=k, step_eps_override=moved,
    )
    assert not torch.equal(proposal.trajectory[1:], path.trajectory[k + 1:])
    torch.testing.assert_close(proposal.step_noise_var, path.step_noise_var[k:])


def test_a_mis_sized_override_is_rejected() -> None:
    kernel = _kernel()
    torch.manual_seed(5)
    path = kernel.generate_path(batch_size=1)
    with pytest.raises(ValueError, match="step_eps_override"):
        kernel.generate_suffix(
            path.trajectory[1], start_step=1, step_eps_override=list(path.step_eps),
        )


def test_a_pcn_round_batches_every_replica_without_falling_back(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """The production failure: pCN fell back to a per-replica shooting loop."""
    from tests.test_replica_exchange import MockBias

    from tps_cofolding.evaluation.tps.pcn import PCNConfig
    from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig
    from tps_cofolding.evaluation.tps.replica_exchange import (
        ScaledExploreBias,
        advance_oneopes_round,
        init_oneopes_state,
    )

    monkeypatch.setenv("TPS_CROSS_REPLICA_SHOOT_BATCH", "8")
    torch.manual_seed(7)
    kernel = _kernel()

    def _cv(x: torch.Tensor) -> torch.Tensor:
        return x[0, 0, 0].reshape(())

    shared = MockBias(scale=0.1)
    n_replicas = 4
    state = init_oneopes_state(
        kernel,
        _cv,
        tuple(
            ReplicaConfig(kbt=1.0, score_scale=1.0 - 0.1 * i) for i in range(n_replicas)
        ),
        explore_biases=tuple(
            ScaledExploreBias(shared, bias_scale=1.0) for _ in range(n_replicas)
        ),
    )
    assert all(rep.path.step_eps is not None for rep in state.replicas)

    calls: list[tuple[int, bool]] = []
    real = kernel.generate_suffix

    def _counting(x_k, start_step, **kwargs):
        calls.append((int(x_k.shape[0]), "step_eps_override" in kwargs))
        return real(x_k, start_step, **kwargs)

    kernel.generate_suffix = _counting  # type: ignore[method-assign]
    with caplog.at_level("WARNING"):
        advance_oneopes_round(
            state,
            mc_step=1,
            kernel=kernel,
            cv_fn=_cv,
            exchange_interval=0,
            move_schedule="composed",
            pcn_prob=1.0,
            pcn_config=PCNConfig(rho=0.8),
            rng=random.Random(3),
            collect_replica0_interval=1,
        )
    assert "falling back to shoot" not in caplog.text
    assert calls == [(n_replicas, True)]
    assert state.progress.n_shoot == n_replicas
    assert all(rep.path.step_eps is not None for rep in state.replicas)


def test_stored_increments_follow_the_trajectory_into_boltz_order() -> None:
    """The remap permutes coordinates; the noise on each atom must move with it."""
    kernel = _kernel(permuted=True)
    assert isinstance(kernel, LayoutRemappingKernel)
    torch.manual_seed(6)
    path = kernel.generate_path(batch_size=1)
    inv = torch.as_tensor(kernel._inverse_permutation())
    backend_x0 = path.trajectory[0].index_select(-2, inv)
    backend_eps = [eps.index_select(-2, inv) for eps in path.step_eps]
    inner = kernel.inner.generate_suffix(
        backend_x0, start_step=0, step_eps_override=backend_eps,
    )
    perm = torch.as_tensor(kernel.permutation)
    torch.testing.assert_close(
        inner.trajectory.index_select(-2, perm), path.trajectory, rtol=0, atol=0,
    )

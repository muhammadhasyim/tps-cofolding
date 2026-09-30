"""pCN refreshes noise standardized against the rung that holds the path.

After a swap a path sits on a rung that did not draw it. With ``rho = 1`` pCN
refreshes nothing, so the proposal must be the path itself; if it is not, the
move started from noise that belongs to another rung.
"""

from __future__ import annotations

import random

import pytest
import torch

from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore
from tps_cofolding.backends.of3p.kernel import build_of3p_session_from_modules
from tps_cofolding.backends.of3p.sampler_core import OF3pConditioning
from tps_cofolding.evaluation.tps.boltz_heun_kernel import BoltzHeunKernel
from tps_cofolding.evaluation.tps.loop import tps_step
from tps_cofolding.evaluation.tps.pcn import PCNConfig, rung_base_draws
from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig
from tps_cofolding.evaluation.tps.replica_exchange import (
    ReplicaState,
    _batched_pcn_step_eps_overrides,
)
from tps_cofolding.evaluation.tps.reverse_sde_kernel import (
    ScoreTemperingReverseSDEKernel,
)
from tests.mock_boltz_diffusion import GaussianPosteriorMockDiffusion

N_ATOMS = 3
N_STEPS = 8


def _heun_kernel() -> BoltzHeunKernel:
    core = BoltzSamplerCore(
        GaussianPosteriorMockDiffusion(mode_variance=100.0),
        torch.ones(1, N_ATOMS, dtype=torch.float32),
        {},
        multiplicity=1,
        sampling_solver="stochastic_heun",
        record_tilt_direction=True,
    )
    core.build_schedule(N_STEPS)
    core._always_record_score_tempering_stats = True
    return BoltzHeunKernel(core, n_steps=N_STEPS, schedule_power=0.0)


def _euler_kernel(*, record: bool = True) -> ScoreTemperingReverseSDEKernel:
    cond = OF3pConditioning(
        batch={},
        s_inputs=torch.zeros(1, 2, dtype=torch.float64),
        s=torch.zeros(1, 2, dtype=torch.float64),
        z=torch.zeros(1, 2, 2, dtype=torch.float64),
        n_atoms=N_ATOMS,
        sigma_data=1.0,
        s_max=1.0,
        s_min=0.1,
        rho=1.0,
    )

    def _denoise(*, x_noisy, t_hat_noise_level, conditioning):
        del t_hat_noise_level, conditioning
        return 0.5 * x_noisy

    keys = [("A", i + 1, "CA") for i in range(N_ATOMS)]
    session = build_of3p_session_from_modules(
        _denoise,
        cond,
        n_atoms=N_ATOMS,
        num_sampling_steps=6,
        backend_atom_keys=keys,
        boltz_atom_keys=keys,
    )
    return ScoreTemperingReverseSDEKernel(
        session, n_steps=6, schedule_power=0.0, record_tilt_direction=record,
    )


@pytest.mark.parametrize(("born", "holder"), [(0.9, 1.0), (1.0, 0.8), (0.85, 0.9)])
def test_identity_pcn_proposes_the_path_itself_after_a_rung_change(born, holder) -> None:
    kernel = _heun_kernel()
    torch.manual_seed(3)
    path = kernel.generate_path(batch_size=1, score_scale=born)
    candidate, accepted, _log_ratio, _cv = tps_step(
        kernel,
        path,
        None,
        None,
        shoot_index=2,
        pcn=True,
        pcn_config=PCNConfig(rho=1.0),
        rng=random.Random(0),
        score_scale=holder,
    )
    assert accepted is True
    scale = float(path.trajectory.abs().max())
    assert torch.allclose(candidate.trajectory, path.trajectory, atol=2e-5 * scale)


def test_batched_pcn_overrides_are_standardized_per_holder() -> None:
    kernel = _heun_kernel()
    torch.manual_seed(4)
    born_cold = kernel.generate_path(batch_size=1, score_scale=1.0)
    born_hot = kernel.generate_path(batch_size=1, score_scale=0.8)
    # The swap has happened: each rung now holds the path the other drew.
    replicas = [
        ReplicaState(
            config=ReplicaConfig(kbt=2.5, score_scale=1.0, tempering_mode="score"),
            path=born_hot,
        ),
        ReplicaState(
            config=ReplicaConfig(kbt=2.5, score_scale=0.8, tempering_mode="score"),
            path=born_cold,
        ),
    ]
    overrides = _batched_pcn_step_eps_overrides(
        replicas, shoot_index=3, pcn_config=PCNConfig(rho=1.0), rng=random.Random(0),
    )
    assert len(overrides) == N_STEPS - 3
    on_cold = rung_base_draws(born_hot, shift=0.0, noise_scale=1.0, start_step=3)
    on_hot = rung_base_draws(born_cold, shift=-0.2, noise_scale=1.0, start_step=3)
    for m, override in enumerate(overrides):
        assert torch.allclose(override[0:1], on_cold[m], atol=1e-6)
        assert torch.allclose(override[1:2], on_hot[m], atol=1e-6)
    assert not torch.allclose(overrides[0][0:1], born_hot.step_eps[3], atol=1e-4)


def test_euler_kernel_records_the_direction_and_rung() -> None:
    kernel = _euler_kernel()
    torch.manual_seed(6)
    path = kernel.generate_path(batch_size=2, score_scale=0.8)
    assert path.step_tilt_dir is not None
    assert path.step_tilt_dir.shape == path.step_eps.shape
    assert torch.allclose(
        path.step_tilt_shift, torch.full_like(path.step_tilt_shift, -0.2),
    )
    assert torch.allclose(path.step_noise_scale, torch.ones_like(path.step_noise_scale))
    assert _euler_kernel(record=False).generate_path(batch_size=2).step_tilt_dir is None


@pytest.mark.parametrize(("born", "holder"), [(0.8, 1.0), (1.0, 0.7)])
def test_euler_kernel_replays_converted_draws_on_the_holder_rung(born, holder) -> None:
    kernel = _euler_kernel()
    torch.manual_seed(7)
    path = kernel.generate_path(batch_size=3, score_scale=born)
    draws = rung_base_draws(path, shift=holder - 1.0, noise_scale=1.0)
    replay = kernel.generate_suffix(
        path.trajectory[0], 0,
        score_scale=holder,
        step_eps_override=[draws[k] for k in range(path.n_steps)],
    )
    assert torch.allclose(replay.trajectory, path.trajectory, atol=1e-9)

"""Per-step thermometer statistics recorded by the samplers.

``step_shell_quadratic`` is ``G_k = |h v0|^2 / q_k``, the tilt-direction
quadratic without the gate, and ``step_virial`` is ``-(x - xbar) . s``. Both
come from quantities the step already has, so they are free. Divided by the
moving degrees of freedom the virial is an absolute temperature: 1 on the
base rung, ``1 / beta`` on a thermal rung.
"""

from __future__ import annotations

import pytest
import torch

from tps_cofolding.backends.boltz2.sampler_core import BoltzSamplerCore
from tps_cofolding.enhanced.tempering.gate import TemperingGate
from tps_cofolding.backends.boltz2.kernel import BoltzHeunKernel
from tps_cofolding.tps.path import TPSPath
from tps_cofolding.tps.splicing import _splice_path, batched_suffix_for_replica, concat_paths_along_batch
from tps_cofolding.io.checkpoint.payload import _path_from_payload, _path_payload_from_replica_path
from tests.mock_boltz_diffusion import GaussianPosteriorMockDiffusion

N_ATOMS = 3
N_STEPS = 8
MODE_VARIANCE = 100.0
MOVING_DOF = 3 * N_ATOMS - 3


@pytest.fixture(autouse=True, scope="module")
def _single_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def _heun_kernel(gate: TemperingGate | None = None) -> BoltzHeunKernel:
    core = BoltzSamplerCore(
        GaussianPosteriorMockDiffusion(mode_variance=MODE_VARIANCE),
        torch.ones(1, N_ATOMS, dtype=torch.float32),
        {},
        multiplicity=1,
        sampling_solver="stochastic_heun",
    )
    core.build_schedule(N_STEPS)
    core.tempering_gate = gate
    return BoltzHeunKernel(core, n_steps=N_STEPS, schedule_power=0.0)


def _sigmas(kernel: BoltzHeunKernel) -> list[float]:
    schedule = kernel.core.schedule
    return [float(s.sigma_tm) for s in schedule] + [float(schedule[-1].sigma_t)]


def _stat_path(n_steps: int, batch: int, value: float, *, with_stats: bool = True) -> TPSPath:
    shape = (n_steps,) if batch == 1 else (n_steps, batch)
    stats = {}
    if with_stats:
        stats = {
            "step_shell_quadratic": torch.full(shape, value, dtype=torch.float64),
            "step_virial": torch.full(shape, 2 * value, dtype=torch.float64),
        }
    return TPSPath(
        trajectory=torch.zeros(n_steps + 1, batch, N_ATOMS, 3),
        sigmas=torch.linspace(2.0, 0.1, 5)[-(n_steps + 1):],
        step_aug_identity=True,
        **stats,
    )


def test_thermometer_statistics_travel_with_the_path() -> None:
    spliced = _splice_path(_stat_path(4, 1, 1.0), _stat_path(2, 1, 3.0), 2)
    assert spliced.step_shell_quadratic.tolist() == [1.0, 1.0, 3.0, 3.0]
    assert spliced.step_virial.tolist() == [2.0, 2.0, 6.0, 6.0]

    joined = concat_paths_along_batch([_stat_path(4, 1, 1.0), _stat_path(4, 2, 3.0)])
    assert joined.step_shell_quadratic[0].tolist() == [1.0, 3.0, 3.0]
    assert batched_suffix_for_replica(joined, 0).step_virial.tolist() == [2.0] * 4

    restored = _path_from_payload(_path_payload_from_replica_path(_stat_path(4, 1, 1.5)))
    assert restored.step_shell_quadratic.tolist() == [1.5] * 4
    assert restored.step_virial.tolist() == [3.0] * 4


def test_splicing_with_a_path_that_lacks_the_statistics_marks_them_missing() -> None:
    spliced = _splice_path(
        _stat_path(4, 1, 1.0, with_stats=False), _stat_path(2, 1, 3.0), 2,
    )
    assert torch.isnan(spliced.step_shell_quadratic[:2]).all()
    assert spliced.step_shell_quadratic[2:].tolist() == [3.0, 3.0]

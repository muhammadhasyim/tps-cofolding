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

from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore
from tps_cofolding.backends.boltz.reverse_sde_sampler import TemperingGate
from tps_cofolding.backends.of3p.kernel import build_of3p_session_from_modules
from tps_cofolding.backends.of3p.sampler_core import OF3pConditioning
from tps_cofolding.evaluation.tps.boltz_heun_kernel import BoltzHeunKernel
from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.loop import (
    _splice_path,
    batched_suffix_for_replica,
    concat_paths_along_batch,
)
from tps_cofolding.evaluation.tps.oneopes_checkpoint import (
    _path_from_payload,
    _path_payload_from_replica_path,
)
from tps_cofolding.evaluation.tps.reverse_sde_kernel import (
    ScoreTemperingReverseSDEKernel,
)
from tps_cofolding.evaluation.tps.tempering_theory import (
    harmonic_mode_temperature,
    thermal_drift_shift,
)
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


def test_heun_steps_record_the_shell_and_virial_statistics() -> None:
    kernel = _heun_kernel()
    torch.manual_seed(1)
    path = kernel.generate_path(batch_size=2, score_scale=0.9)
    sigmas = _sigmas(kernel)
    assert path.step_shell_quadratic.shape == (N_STEPS, 2)
    assert path.step_virial.shape == (N_STEPS, 2)
    k = 3
    x = path.trajectory[k].double()
    x = x - x.mean(dim=1, keepdim=True)
    sig, sig_next = sigmas[k], sigmas[k + 1]
    denoised = x * (MODE_VARIANCE / (MODE_VARIANCE + sig * sig))
    v0 = 2.0 * (x - denoised) / sig
    h = sig_next - sig
    q = sig * sig - sig_next * sig_next
    assert path.step_shell_quadratic[k].tolist() == pytest.approx(
        ((h * v0) ** 2).sum((-2, -1)).div(q).tolist(), rel=1e-5,
    )
    assert path.step_virial[k].tolist() == pytest.approx(
        (x * (x - denoised)).sum((-2, -1)).div(sig * sig).tolist(), rel=1e-5,
    )


def test_shell_statistic_ignores_the_gate() -> None:
    gate = TemperingGate(kind="band", sigma_off_below=5.0, sigma_off_above=60.0)
    kernel = _heun_kernel(gate)
    torch.manual_seed(2)
    path = kernel.generate_path(batch_size=2, score_scale=0.9)
    outside = [k for k, s in enumerate(_sigmas(kernel)[:-1]) if not 5.0 <= s <= 60.0]
    assert outside
    for k in outside:
        assert float(path.step_score_quadratic[k].abs().max()) == 0.0
        assert float(path.step_shell_quadratic[k].min()) > 0.0


@pytest.mark.parametrize("beta", [1.0, 0.7])
def test_virial_per_moving_dof_is_the_temperature_at_every_level(beta: float) -> None:
    kernel = _heun_kernel()
    torch.manual_seed(3)
    path = kernel.generate_path(
        batch_size=20000, score_scale=1.0 + thermal_drift_shift(beta),
    )
    sigmas = _sigmas(kernel)
    theory = harmonic_mode_temperature(
        sigmas,
        MODE_VARIANCE,
        shift=thermal_drift_shift(beta),
        gate=[0.0] + [1.0] * (N_STEPS - 1),
    ).shell_temperature
    measured = (path.step_virial.mean(dim=1) / MOVING_DOF).tolist()
    # Step 0 starts from the prior, whose centre of mass has not been removed.
    assert measured[1:] == pytest.approx(list(theory[1:]), rel=0.03)


def _euler_kernel() -> ScoreTemperingReverseSDEKernel:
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
    return ScoreTemperingReverseSDEKernel(session, n_steps=6, schedule_power=0.0)


def test_euler_steps_record_the_shell_and_virial_statistics() -> None:
    kernel = _euler_kernel()
    torch.manual_seed(4)
    path = kernel.generate_path(batch_size=2, score_scale=0.9)
    k = 2
    x = path.trajectory[k].double()
    sig = float(path.sigmas[k])
    sig_next = float(path.sigmas[k + 1])
    h = sig * sig - sig_next * sig_next
    score = (0.5 * x - x) / (sig * sig)
    assert path.step_shell_quadratic[k].tolist() == pytest.approx(
        (h * score.pow(2).sum((-2, -1))).tolist(), rel=1e-5,
    )
    centered = x - x.mean(dim=1, keepdim=True)
    assert path.step_virial[k].tolist() == pytest.approx(
        (-(centered * score).sum((-2, -1))).tolist(), rel=1e-5,
    )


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

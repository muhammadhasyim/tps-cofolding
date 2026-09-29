"""Model-side thermometers.

For an ensemble ``pi ~ p^beta`` and any vector field ``B``,
``E[B . s] = -(1 / beta) E[div B]`` with ``s`` the model score. Every
thermometer here is a choice of ``B``; on Gaussian data the answers are known
in closed form.
"""

from __future__ import annotations

import math

import pytest
import torch

from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore
from tps_cofolding.evaluation.tps.boltz_heun_kernel import BoltzHeunKernel
from tps_cofolding.evaluation.tps.tempering_theory import (
    harmonic_mode_temperature,
    thermal_drift_shift,
)
from tps_cofolding.evaluation.tps.thermometry import (
    applied_shift_audit,
    cumulative_quadratic_by_sigma,
    implied_rung_count,
    mode_variance_ratio,
    realized_drift_virial,
    rungs_for_shift,
    shell_temperature_map,
    stein_ratio,
    virial_temperature,
)
from tests.mock_boltz_diffusion import GaussianPosteriorMockDiffusion

N_ATOMS = 4
MODE_VARIANCE = 100.0


@pytest.fixture(autouse=True, scope="module")
def _single_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def _kernel(n_steps: int = 8) -> BoltzHeunKernel:
    core = BoltzSamplerCore(
        GaussianPosteriorMockDiffusion(mode_variance=MODE_VARIANCE),
        torch.ones(1, N_ATOMS, dtype=torch.float32),
        {},
        multiplicity=1,
        sampling_solver="stochastic_heun",
    )
    core.build_schedule(n_steps)
    return BoltzHeunKernel(core, n_steps=n_steps, schedule_power=0.0)


def _sigmas(kernel: BoltzHeunKernel) -> list[float]:
    schedule = kernel.core.schedule
    return [float(s.sigma_tm) for s in schedule] + [float(schedule[-1].sigma_t)]


def _theory_shell(kernel: BoltzHeunKernel, beta: float) -> list[float]:
    sigmas = _sigmas(kernel)
    return list(
        harmonic_mode_temperature(
            sigmas,
            MODE_VARIANCE,
            shift=thermal_drift_shift(beta),
            gate=[0.0] + [1.0] * (len(sigmas) - 2),
        ).shell_temperature,
    )


def test_virial_temperature_divides_by_the_moving_degrees_of_freedom() -> None:
    virial = torch.tensor([[9.0, 18.0]], dtype=torch.float64)
    dof = torch.tensor([[12.0, 12.0]], dtype=torch.float64)
    assert virial_temperature(virial, dof).tolist() == [[1.0, 2.0]]


def test_virial_thermometer_reads_the_rung_temperature() -> None:
    kernel = _kernel()
    beta = 0.7
    torch.manual_seed(1)
    path = kernel.generate_path(
        batch_size=15000, score_scale=1.0 + thermal_drift_shift(beta),
    )
    profile = virial_temperature(path.step_virial, path.step_noise_dof).mean(dim=1)
    assert profile.tolist()[1:] == pytest.approx(_theory_shell(kernel, beta)[1:], rel=0.03)


def test_shell_map_is_the_ratio_to_the_base_rung() -> None:
    kernel = _kernel()
    beta = 0.7
    torch.manual_seed(2)
    base = kernel.generate_path(batch_size=15000, score_scale=1.0)
    hot = kernel.generate_path(
        batch_size=15000, score_scale=1.0 + thermal_drift_shift(beta),
    )
    shell = torch.stack(
        [base.step_shell_quadratic.mean(dim=1), hot.step_shell_quadratic.mean(dim=1)],
    )
    betas = torch.tensor([1.0, beta])
    ratio = shell_temperature_map(shell, base_mask=betas == 1.0)
    assert ratio[0].tolist() == pytest.approx([1.0] * 8)
    expected = [
        h / b for h, b in zip(_theory_shell(kernel, beta), _theory_shell(kernel, 1.0))
    ]
    assert ratio[1].tolist()[1:] == pytest.approx(expected[1:], rel=0.03)


def test_realized_drift_recovers_the_virial_without_recorded_statistics() -> None:
    """Fallback for checkpoints written before the statistics were recorded."""
    kernel = _kernel(n_steps=96)
    beta = 0.8
    shift = thermal_drift_shift(beta)
    torch.manual_seed(3)
    path = kernel.generate_path(batch_size=4000, score_scale=1.0 + shift)
    sigmas = torch.tensor(_sigmas(kernel), dtype=torch.float64)
    estimate = realized_drift_virial(
        path.trajectory,
        path.step_eps,
        sigmas,
        shift=shift,
        gate=[0.0] + [1.0] * 95,
    )
    recorded = path.step_virial.mean(dim=1)
    rebuilt = estimate.mean(dim=1)
    interior = slice(5, 85)
    assert rebuilt[interior].tolist() == pytest.approx(
        recorded[interior].tolist(), rel=0.06,
    )


def test_applied_shift_is_recovered_from_the_path_statistics() -> None:
    kernel = _kernel()
    shift = thermal_drift_shift(0.7)
    torch.manual_seed(4)
    path = kernel.generate_path(batch_size=2000, score_scale=1.0 + shift)
    audit = applied_shift_audit(
        path.step_score_linear.sum(dim=0), path.step_score_quadratic.sum(dim=0),
    )
    assert abs(audit.shift - shift) < 3.0 * audit.stderr
    assert audit.stderr == pytest.approx(
        1.0 / math.sqrt(float(path.step_score_quadratic.sum())), rel=1e-9,
    )
    base = kernel.generate_path(batch_size=2000, score_scale=1.0)
    base_audit = applied_shift_audit(
        base.step_score_linear.sum(dim=0), base.step_score_quadratic.sum(dim=0),
    )
    assert abs(base_audit.shift) < 3.0 * base_audit.stderr


def test_cumulative_quadratic_orders_steps_by_noise_level() -> None:
    sigmas = [100.0, 10.0, 1.0, 0.1, 0.0]
    fractions = cumulative_quadratic_by_sigma([1.0, 1.0, 2.0, 4.0], sigmas)
    assert fractions.tolist() == pytest.approx([0.125, 0.25, 0.5, 1.0])


def test_implied_rung_count_follows_the_kl_budget() -> None:
    # Thermal drift rungs: KL = (dbeta)^2 Q / 8, so dbeta = sqrt(8 K / Q).
    quadratic, target_kl, beta_hot = 2.0e5, 1.0, 0.7
    spacing = math.sqrt(8.0 * target_kl / quadratic)
    assert implied_rung_count(
        quadratic, beta_hot=beta_hot, target_kl=target_kl,
    ) == 1 + math.ceil((1.0 - beta_hot) / spacing)
    # A legacy rung moves the shift twice as fast per unit of its knob.
    assert implied_rung_count(
        quadratic, beta_hot=0.85, target_kl=target_kl, shift_per_unit=1.0,
    ) == 1 + math.ceil(0.15 / math.sqrt(2.0 * target_kl / quadratic))
    assert implied_rung_count(quadratic, beta_hot=1.0) == 1


def test_rungs_for_shift_spaces_neighbours_by_the_kl_budget() -> None:
    # Neighbours a shift ds apart cost 0.5 ds^2 Q, so ds = sqrt(2 K / Q) = 0.1.
    assert rungs_for_shift(200.0, shift=0.2, target_kl=1.0) == 3
    assert rungs_for_shift(200.0, shift=-0.2, target_kl=1.0) == 3
    assert rungs_for_shift(200.0, shift=0.25, target_kl=1.0) == 4
    assert rungs_for_shift(200.0, shift=0.0) == 1
    assert rungs_for_shift(2.0e5, shift=0.15, target_kl=1.0) == implied_rung_count(
        2.0e5, beta_hot=0.7, target_kl=1.0,
    )
    with pytest.raises(ValueError, match="quadratic"):
        rungs_for_shift(0.0, shift=0.2)
    with pytest.raises(ValueError, match="target_kl"):
        rungs_for_shift(10.0, shift=0.2, target_kl=0.0)


@pytest.mark.parametrize("sigma_probe", [3.0, 10.0, 30.0])
def test_stein_ratio_reads_the_temperature_of_modes_softer_than_the_probe(
    sigma_probe: float,
) -> None:
    temperature = 1.0 / 0.7
    gen = torch.Generator().manual_seed(5)
    terminal = math.sqrt(temperature * MODE_VARIANCE) * torch.randn(
        6000, N_ATOMS, 3, generator=gen, dtype=torch.float64,
    )

    def denoise(x: torch.Tensor, sigma: float) -> torch.Tensor:
        return x * (MODE_VARIANCE / (MODE_VARIANCE + sigma * sigma))

    result = stein_ratio(denoise, terminal, sigma_probe, n_probes=2, generator=gen)
    weight = MODE_VARIANCE / (MODE_VARIANCE + sigma_probe**2)
    assert result.ratio == pytest.approx(1.0 + (temperature - 1.0) * weight, rel=0.03)
    assert result.divergence == pytest.approx(weight * (3 * N_ATOMS - 3), rel=0.03)
    assert result.purity == pytest.approx(weight, rel=0.05)


def test_stein_ratio_is_one_on_the_base_ensemble() -> None:
    gen = torch.Generator().manual_seed(6)
    terminal = math.sqrt(MODE_VARIANCE) * torch.randn(
        6000, N_ATOMS, 3, generator=gen, dtype=torch.float64,
    )

    def denoise(x: torch.Tensor, sigma: float) -> torch.Tensor:
        return x * (MODE_VARIANCE / (MODE_VARIANCE + sigma * sigma))

    assert stein_ratio(
        denoise, terminal, 10.0, n_probes=2, generator=gen,
    ).ratio == pytest.approx(1.0, rel=0.03)


def test_mode_variance_ratio_reads_each_mode_against_its_softness() -> None:
    gen = torch.Generator().manual_seed(7)
    n, dim = 8000, 3 * N_ATOMS
    # Structures are compared with their centroid removed, so the modes live
    # in the (3N - 3)-dimensional subspace with no net translation.
    raw = torch.randn(dim, dim, generator=gen, dtype=torch.float64).view(dim, N_ATOMS, 3)
    raw = (raw - raw.mean(dim=1, keepdim=True)).view(dim, dim)
    basis = torch.linalg.qr(raw.T).Q[:, : dim - 3].T
    base_var = torch.tensor(
        [25.0, 9.0, 4.0, 1.0, 0.25, 0.04] + [1e-4] * (dim - 9), dtype=torch.float64,
    )
    heat = torch.where(base_var > 0.5, 1.5, 1.0)

    def ensemble(variance: torch.Tensor) -> torch.Tensor:
        amplitudes = torch.randn(n, dim - 3, generator=gen, dtype=torch.float64)
        return ((amplitudes * variance.sqrt()) @ basis).view(n, N_ATOMS, 3)

    softness, ratio = mode_variance_ratio(
        ensemble(base_var), ensemble(base_var * heat), n_modes=6, align=False,
    )
    assert softness.tolist() == pytest.approx(base_var[:6].tolist(), rel=0.08)
    assert ratio.tolist() == pytest.approx(heat[:6].tolist(), rel=0.08)

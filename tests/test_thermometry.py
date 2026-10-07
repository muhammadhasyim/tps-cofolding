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
    bonded_pairs,
    cumulative_quadratic_by_sigma,
    implied_rung_count,
    lddt_to_reference,
    medoid_index,
    mode_variance_ratio,
    pair_distance_variance_ratio,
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


def _chain(n_atoms: int, generator: torch.Generator) -> torch.Tensor:
    """A self-avoiding chain with 1.5-unit bonds, (n_atoms, 3).

    Every atom is 1.5 from its predecessor and at least 2.2 from every other
    earlier atom, so bonds are the only pairs closer than 1.95.
    """
    atoms = [torch.zeros(3, dtype=torch.float64)]
    while len(atoms) < n_atoms:
        step = torch.randn(3, generator=generator, dtype=torch.float64)
        candidate = atoms[-1] + 1.5 * step / step.norm()
        earlier = torch.stack(atoms[:-1]) if len(atoms) > 1 else candidate.new_zeros(0, 3)
        if earlier.numel() == 0 or float((earlier - candidate).norm(dim=-1).min()) > 2.2:
            atoms.append(candidate)
    return torch.stack(atoms)


def _rotation(generator: torch.Generator) -> torch.Tensor:
    q, _r = torch.linalg.qr(torch.randn(3, 3, generator=generator, dtype=torch.float64))
    if torch.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def test_lddt_ignores_rigid_motion_and_falls_with_distortion() -> None:
    gen = torch.Generator().manual_seed(8)
    reference = _chain(60, gen)
    moved = reference @ _rotation(gen) + torch.tensor([5.0, -3.0, 2.0], dtype=torch.float64)
    jitter = reference + 0.2 * torch.randn(60, 3, generator=gen, dtype=torch.float64)
    wreck = reference + 6.0 * torch.randn(60, 3, generator=gen, dtype=torch.float64)
    scores = lddt_to_reference(torch.stack([reference, moved, jitter, wreck]), reference)
    assert scores.shape == (4,)
    assert scores[0].item() == pytest.approx(1.0)
    assert scores[1].item() == pytest.approx(1.0)
    assert 0.8 < scores[2].item() < 1.0
    assert scores[3].item() < 0.4


def test_lddt_counts_only_pairs_inside_the_inclusion_radius() -> None:
    # Two rigid triangles 100 apart: moving one as a block changes no pair
    # inside the radius, so the score stays 1.
    triangle = torch.tensor(
        [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 4.0, 0.0]], dtype=torch.float64,
    )
    far = torch.tensor([100.0, 0.0, 0.0], dtype=torch.float64)
    reference = torch.cat([triangle, triangle + far])
    shifted = torch.cat([triangle, triangle + far + torch.tensor([0.0, 30.0, 0.0])])
    assert lddt_to_reference(shifted[None], reference).item() == pytest.approx(1.0)
    assert lddt_to_reference(shifted[None], reference, inclusion_radius=200.0).item() < 0.5


def test_medoid_is_the_structure_closest_to_all_others() -> None:
    gen = torch.Generator().manual_seed(9)
    centre = _chain(30, gen)
    members = [
        (centre + 0.8 * torch.randn(30, 3, generator=gen, dtype=torch.float64))
        @ _rotation(gen)
        for _ in range(12)
    ]
    members.insert(5, centre @ _rotation(gen))
    assert medoid_index(torch.stack(members)) == 5


def test_bonded_pairs_are_read_off_the_reference_geometry() -> None:
    # A bent four-atom chain: three bonds, two 1-3 pairs, one 1-4 pair.
    reference = torch.tensor(
        [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.2, 1.3, 0.0], [3.7, 1.4, 0.0]],
        dtype=torch.float64,
    )
    bonds, angles = bonded_pairs(reference)
    assert bonds.tolist() == [[0, 1], [1, 2], [2, 3]]
    assert angles.tolist() == [[0, 2], [1, 3]]


def test_pair_distance_variance_ratio_reads_the_heating_of_stiff_pairs() -> None:
    gen = torch.Generator().manual_seed(10)
    reference = _chain(40, gen)
    bonds, _angles = bonded_pairs(reference)
    assert bonds.shape[0] == 39

    def ensemble(amplitude: float) -> torch.Tensor:
        return reference + amplitude * torch.randn(
            4000, 40, 3, generator=gen, dtype=torch.float64,
        )

    ratio = pair_distance_variance_ratio(ensemble(0.02), ensemble(0.02 * math.sqrt(1.5)), bonds)
    assert ratio == pytest.approx(1.5, rel=0.05)
    assert pair_distance_variance_ratio(ensemble(0.02), ensemble(0.02), bonds) == pytest.approx(
        1.0, rel=0.05,
    )


def test_noise_scale_read_recovers_the_injected_scale_from_e_and_d() -> None:
    """``c_hat^2 = (E - s^2 Q) / D`` per band: exact in expectation, free of any model."""
    from tps_cofolding.evaluation.tps.thermometry import noise_scale_read

    torch.manual_seed(0)
    dof, steps = 300.0, 400
    c, s = 1.2, -0.1
    q = torch.full((steps,), 50.0, dtype=torch.float64)
    # E = |c z + s d|^2 / h with z ~ N(0, h): E[E] = c^2 D + s^2 Q (the cross term averages out)
    z = torch.randn(steps, int(dof), dtype=torch.float64)
    d = torch.randn(steps, int(dof), dtype=torch.float64) * torch.sqrt(q[:, None] / dof)
    r = c * z + s * d
    e = (r * r).sum(dim=1)
    q_meas = (d * d).sum(dim=1)
    read = noise_scale_read(e, torch.full((steps,), dof, dtype=torch.float64), shift=s, quadratic=q_meas)
    assert read.shape == (steps,)
    assert float(read.mean()) == pytest.approx(c, rel=0.01)
    # ignoring the shift over-reads the scale by the s^2 Q / D term
    naive = noise_scale_read(e, torch.full((steps,), dof, dtype=torch.float64))
    assert float(naive.mean()) > c


def test_relative_temperature_profile_divides_rung_by_base_per_step() -> None:
    from tps_cofolding.evaluation.tps.thermometry import relative_temperature_profile

    rung = torch.tensor([[2.0, 4.0, float("nan")], [2.0, 4.0, float("nan")]], dtype=torch.float64)
    base = torch.tensor([[1.0, 2.0, float("nan")]], dtype=torch.float64)
    out = relative_temperature_profile(rung, base)
    assert out.shape == (2, 3)
    assert torch.allclose(out[:, :2], torch.tensor([[2.0, 2.0], [2.0, 2.0]], dtype=torch.float64))
    assert torch.isnan(out[:, 2]).all()


def test_pair_distance_variance_ratio_is_not_carried_by_a_spurious_contact() -> None:
    """A pair that sits within the bond cutoff in the reference but is no bond
    (a contact of two flexible atoms) has a distance variance thousands of times
    a bond's; summed over pairs it alone sets the ratio. On mek1 one such pair
    (base variance 83 A^2, mean length 6 A) made the bond ratio read 2.7 where
    the bonds read 1.1. The reading is the median over pairs of the per-pair
    ratios, pairs whose base variance is far above a bond's left out.
    """
    gen = torch.Generator().manual_seed(11)
    reference = _chain(40, gen)
    # Atom 39 is dragged next to atom 0 in the reference only.
    reference[39] = reference[0] + torch.tensor([1.8, 0.0, 0.0], dtype=torch.float64)
    bonds, _angles = bonded_pairs(reference)
    assert [0, 39] in bonds.tolist()

    def ensemble(amplitude: float, contact_amplitude: float) -> torch.Tensor:
        x = reference + amplitude * torch.randn(4000, 40, 3, generator=gen, dtype=torch.float64)
        x[:, 39] += contact_amplitude * torch.randn(4000, 3, generator=gen, dtype=torch.float64)
        return x

    base = ensemble(0.02, 3.0)
    same = ensemble(0.02, 1.0)  # bonds at the same temperature, the contact calmer
    hot = ensemble(0.02 * math.sqrt(1.5), 6.0)  # bonds 1.5x, the contact wilder
    assert pair_distance_variance_ratio(base, same, bonds) == pytest.approx(1.0, rel=0.05)
    assert pair_distance_variance_ratio(base, hot, bonds) == pytest.approx(1.5, rel=0.05)

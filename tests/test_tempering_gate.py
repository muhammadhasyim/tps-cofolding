"""Band gate: temper only between two noise levels.

The legacy ramp rises from 0 at the schedule top to 1 at the bottom, so it
tilts hardest where covalent geometry is resolved. A band gate is exactly 0
below ``sigma_off_below`` and above ``sigma_off_above``: modes softer than
the floor are heated, stiffer ones are not. The gate is a function of sigma
only, so it never affects the exactness of the path weights.
"""

from __future__ import annotations

import math

import pytest
import torch

from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore
from tps_cofolding.backends.boltz.reverse_sde_sampler import (
    TemperingGate,
    tempering_gate_value,
    tempering_schedule_c,
)
from tps_cofolding.backends.of3p.kernel import build_of3p_session_from_modules
from tps_cofolding.backends.of3p.sampler_core import OF3pConditioning
from tps_cofolding.evaluation.tps.boltz_heun_kernel import BoltzHeunKernel
from tps_cofolding.evaluation.tps.oneopes_checkpoint import (
    CheckpointError,
    CompatibilitySpec,
)
from tps_cofolding.evaluation.tps.reverse_sde_kernel import (
    ScoreTemperingReverseSDEKernel,
)
from tps_cofolding.evaluation.tps.studies._kernel_build import (
    apply_tempering_gate,
    refuse_unsupported_tempering,
    resolve_tempering_gate,
)
from tps_cofolding.evaluation.tps.tempering_ramp import (
    BandGateProfile,
    RampProfile,
    quadratic_for_ramp,
)
from tps_cofolding.evaluation.tps.tempering_theory import (
    harmonic_mode_temperature,
    thermal_drift_shift,
)
from tests.mock_boltz_diffusion import GaussianPosteriorMockDiffusion

N_ATOMS = 3
N_STEPS = 8
MODE_VARIANCE = 100.0


@pytest.fixture(autouse=True, scope="module")
def _single_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


# --- the gate itself -------------------------------------------------------------


def test_band_is_one_inside_and_exactly_zero_outside() -> None:
    gate = TemperingGate(kind="band", sigma_off_below=0.3, sigma_off_above=100.0)
    assert [gate.value(s) for s in (0.29, 0.3, 5.0, 100.0, 100.1)] == [0, 1, 1, 1, 0]


def test_band_edges_default_to_no_limit() -> None:
    floor_only = TemperingGate(kind="band", sigma_off_below=0.3)
    assert floor_only.value(1e6) == 1.0
    assert floor_only.value(0.1) == 0.0
    ceiling_only = TemperingGate(kind="band", sigma_off_above=50.0)
    assert ceiling_only.value(1e-6) == 1.0
    assert ceiling_only.value(60.0) == 0.0


def test_taper_rises_smoothly_from_each_edge() -> None:
    width = math.log(2.0)
    gate = TemperingGate(
        kind="band", sigma_off_below=1.0, sigma_off_above=64.0, taper_log_width=width,
    )
    assert gate.value(1.0) == 0.0
    assert gate.value(64.0) == 0.0
    assert gate.value(math.sqrt(2.0)) == pytest.approx(0.5)
    assert gate.value(2.0) == pytest.approx(1.0)
    assert gate.value(8.0) == 1.0
    assert gate.value(32.0) == pytest.approx(1.0)
    rising = [gate.value(s) for s in (1.0, 1.2, 1.5, 1.8, 2.0)]
    assert rising == sorted(rising)


def test_legacy_ramp_is_the_default_behaviour() -> None:
    for gate in (None, TemperingGate(kind="legacy_ramp")):
        for sigma in (150.0, 12.0, 0.4):
            assert tempering_gate_value(
                sigma, gate=gate, sigma_max=160.0, sigma_min=0.16, power=2.0,
            ) == tempering_schedule_c(sigma, sigma_max=160.0, sigma_min=0.16, power=2.0)


def test_band_ignores_the_ramp_window_and_power() -> None:
    gate = TemperingGate(kind="band", sigma_off_below=0.3)
    assert tempering_gate_value(
        160.0, gate=gate, sigma_max=160.0, sigma_min=0.16, power=2.0,
    ) == 1.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kind": "window"},
        {"kind": "band", "sigma_off_below": -1.0},
        {"kind": "band", "sigma_off_below": 5.0, "sigma_off_above": 5.0},
        {"kind": "band", "taper_log_width": -0.1},
        {"kind": "legacy_ramp", "sigma_off_below": 0.3},
    ],
)
def test_bad_gates_are_rejected(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        TemperingGate(**kwargs)


# --- configuration -----------------------------------------------------------------


def test_gate_is_read_from_adjoint_sde() -> None:
    assert resolve_tempering_gate(None) is None
    assert resolve_tempering_gate({"adjoint_sde": {"schedule_power": 0.0}}) is None
    gate = resolve_tempering_gate(
        {
            "adjoint_sde": {
                "tempering_gate": {
                    "kind": "band",
                    "sigma_off_below": 0.3,
                    "sigma_off_above": 100.0,
                    "taper_log_width": 0.2,
                },
            },
        },
    )
    assert gate == TemperingGate(
        kind="band", sigma_off_below=0.3, sigma_off_above=100.0, taper_log_width=0.2,
    )


@pytest.mark.parametrize("legacy_key", ["tempering_sigma_min", "schedule_power"])
def test_band_gate_refuses_to_share_a_config_with_the_legacy_ramp(legacy_key) -> None:
    cfg = {
        "adjoint_sde": {
            "tempering_gate": {"kind": "band", "sigma_off_below": 0.3},
            legacy_key: 1.0,
        },
    }
    with pytest.raises(ValueError, match=legacy_key):
        resolve_tempering_gate(cfg)


def test_unknown_gate_keys_are_rejected() -> None:
    cfg = {"adjoint_sde": {"tempering_gate": {"kind": "band", "sigma_lo": 0.3}}}
    with pytest.raises(ValueError, match="sigma_lo"):
        resolve_tempering_gate(cfg)


class _Core:
    tempering_gate = None


class _Kernel:
    _tempering_gate = None


class _Wrapped:
    def __init__(self) -> None:
        self.inner = _Kernel()


def test_gate_is_applied_to_cores_kernels_and_wrapped_kernels() -> None:
    gate = TemperingGate(kind="band", sigma_off_below=0.3)
    core, kernel, wrapped = _Core(), _Kernel(), _Wrapped()
    apply_tempering_gate(gate, core, kernel, wrapped, None)
    assert core.tempering_gate is gate
    assert kernel._tempering_gate is gate
    assert wrapped.inner._tempering_gate is gate


def _spec(**overrides) -> CompatibilitySpec:
    kwargs = dict(
        oneopes_mode="opes_explore",
        n_replicas=1,
        replica_configs=({"kbt": 2.5, "bias_scale": 1.0, "score_scale": 1.0},),
        exchange_interval=1,
        n_walkers_per_replica=1,
        master_seed=7,
        world_size=1,
    )
    kwargs.update(overrides)
    return CompatibilitySpec(**kwargs)


def test_gate_is_part_of_the_checkpoint_fingerprint() -> None:
    gate = TemperingGate(kind="band", sigma_off_below=0.3).canonical_dict()
    stored = _spec(tempering_gate=gate)
    restored = CompatibilitySpec.from_canonical_dict(stored.canonical_dict())
    assert restored.tempering_gate == gate
    restored.validate_against(stored)
    with pytest.raises(CheckpointError, match="tempering_gate"):
        stored.validate_against(_spec())
    with pytest.raises(CheckpointError, match="tempering_gate"):
        stored.validate_against(
            _spec(
                tempering_gate=TemperingGate(
                    kind="band", sigma_off_below=1.0,
                ).canonical_dict(),
            ),
        )
    old = _spec().canonical_dict()
    del old["tempering_gate"]
    assert CompatibilitySpec.from_canonical_dict(old).tempering_gate is None


# --- kernels -----------------------------------------------------------------------


def _heun_kernel(gate: TemperingGate | None) -> BoltzHeunKernel:
    core = BoltzSamplerCore(
        GaussianPosteriorMockDiffusion(mode_variance=MODE_VARIANCE),
        torch.ones(1, N_ATOMS, dtype=torch.float32),
        {},
        multiplicity=1,
        sampling_solver="stochastic_heun",
        record_tilt_direction=True,
    )
    core.build_schedule(N_STEPS)
    core._always_record_score_tempering_stats = True
    core.tempering_gate = gate
    return BoltzHeunKernel(core, n_steps=N_STEPS, schedule_power=0.0)


def _sigmas(kernel: BoltzHeunKernel) -> list[float]:
    schedule = kernel.core.schedule
    return [float(s.sigma_tm) for s in schedule] + [float(schedule[-1].sigma_t)]


def test_heun_steps_outside_the_band_are_untempered() -> None:
    gate = TemperingGate(kind="band", sigma_off_below=5.0, sigma_off_above=60.0)
    kernel = _heun_kernel(gate)
    torch.manual_seed(1)
    hot = kernel.generate_path(batch_size=2, score_scale=0.8)
    sigmas = _sigmas(kernel)
    inside = [5.0 <= s <= 60.0 for s in sigmas[:-1]]
    assert any(inside) and not all(inside)
    for k, on in enumerate(inside):
        q_k = float(hot.step_score_quadratic[k].abs().max())
        d_k = float(hot.step_tilt_dir[k].abs().max())
        assert (q_k > 0.0) == on
        assert (d_k > 0.0) == on


def test_heun_path_outside_the_band_matches_the_untempered_sampler() -> None:
    """Below the floor a hot rung takes exactly the base rung's steps."""
    gate = TemperingGate(kind="band", sigma_off_below=5.0)
    kernel = _heun_kernel(gate)
    torch.manual_seed(2)
    hot = kernel.generate_path(batch_size=2, score_scale=0.8)
    first_off = next(k for k, s in enumerate(_sigmas(kernel)[:-1]) if s < 5.0)
    base = kernel.generate_suffix(
        hot.trajectory[first_off], first_off, score_scale=1.0,
        step_eps_override=[hot.step_eps[k] for k in range(first_off, N_STEPS)],
    )
    assert torch.equal(base.trajectory, hot.trajectory[first_off:])


def test_heun_kernel_follows_the_harmonic_floor_law() -> None:
    # The mode has rms 10; a floor just above it leaves it less than half heated.
    beta, floor = 0.7, 12.0
    gate = TemperingGate(kind="band", sigma_off_below=floor)
    kernel = _heun_kernel(gate)
    sigmas = _sigmas(kernel)
    gamma_internal = 1.0 + thermal_drift_shift(beta)

    def moment(score_scale: float, seed: int) -> float:
        torch.manual_seed(seed)
        terminal = kernel.generate_path(
            batch_size=30000, score_scale=score_scale,
        ).trajectory[-1].double()
        centered = terminal - terminal.mean(dim=1, keepdim=True)
        return float(centered.pow(2).mean())

    measured = moment(gamma_internal, 3) / moment(1.0, 4)
    predicted = harmonic_mode_temperature(
        sigmas,
        MODE_VARIANCE,
        shift=thermal_drift_shift(beta),
        gate=[gate.value(s) for s in sigmas[:-1]],
    ).temperature
    ungated = harmonic_mode_temperature(
        sigmas, MODE_VARIANCE, shift=thermal_drift_shift(beta),
    ).temperature
    assert measured == pytest.approx(predicted, rel=0.02)
    assert predicted < ungated - 0.05


def _euler_kernel(gate: TemperingGate | None) -> ScoreTemperingReverseSDEKernel:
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
    kernel = ScoreTemperingReverseSDEKernel(session, n_steps=6, schedule_power=0.0)
    kernel._tempering_gate = gate
    return kernel


def test_euler_steps_outside_the_band_are_untempered() -> None:
    gate = TemperingGate(kind="band", sigma_off_below=0.5)
    kernel = _euler_kernel(gate)
    torch.manual_seed(5)
    hot = kernel.generate_path(batch_size=2, score_scale=0.8)
    sigmas = [float(s) for s in hot.sigmas.tolist()]
    inside = [s >= 0.5 for s in sigmas[:-1]]
    assert any(inside) and not all(inside)
    for k, on in enumerate(inside):
        assert (float(hot.step_score_quadratic[k].abs().max()) > 0.0) == on


# --- pricing -----------------------------------------------------------------------


def test_band_profile_prices_only_the_steps_inside_the_band() -> None:
    sigmas = [160.0, 60.0, 20.0, 6.0, 2.0, 0.5, 0.0]
    geometry = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    band = BandGateProfile(sigma_off_below=2.0, sigma_off_above=60.0)
    assert band.values(sigmas) == [0.0, 1.0, 1.0, 1.0, 1.0, 0.0]
    assert quadratic_for_ramp(geometry, sigmas, band) == pytest.approx(2 + 4 + 8 + 16)
    ungated = RampProfile(power=0.0)
    assert quadratic_for_ramp(geometry, sigmas, band) < quadratic_for_ramp(
        geometry, sigmas, ungated,
    )


def test_band_gate_reaches_the_deprecated_boltz_euler_sampler() -> None:
    """The kernel is a wrapper; the sampler that applies the gate sits inside it."""
    import warnings

    from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore
    from tests.mock_boltz_diffusion import GaussianPosteriorMockDiffusion

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from tps_cofolding.evaluation.tps.boltz_reverse_sde_kernel import (
            BoltzReverseSDEKernel,
        )

    core = BoltzSamplerCore(
        GaussianPosteriorMockDiffusion(mode_variance=100.0),
        torch.ones(1, 3, dtype=torch.float32),
        {},
        multiplicity=2,
    )
    core.build_schedule(8)
    kernel = BoltzReverseSDEKernel(core, n_steps=8, schedule_power=0.0)
    gate = TemperingGate(kind="band", sigma_off_below=5.0, sigma_off_above=60.0)
    apply_tempering_gate(gate, core, kernel)
    torch.manual_seed(0)
    path = kernel.generate_path(batch_size=2, score_scale=0.8)
    sigmas = [float(s) for s in path.sigmas.tolist()]
    inside = [5.0 <= sigmas[k] <= 60.0 for k in range(path.n_steps)]
    assert any(inside) and not all(inside)
    for k, on in enumerate(inside):
        tilted = float(path.step_score_quadratic[k].abs().max()) > 0.0
        assert tilted == on, (k, sigmas[k])


@pytest.mark.parametrize(
    "adjoint",
    [
        {"tempering_gate": {"kind": "band", "sigma_off_below": 0.3}},
        {"tempering_direction": "bandpass"},
    ],
)
def test_backends_that_cannot_apply_a_setting_refuse_it(adjoint) -> None:
    """DeCAF's sampler reads neither key. Accepting them would record a gate
    that was never applied, or run a band-pass amplitude along the drift."""
    with pytest.raises(ValueError, match="decaf"):
        refuse_unsupported_tempering({"adjoint_sde": adjoint}, backend="decaf")
    refuse_unsupported_tempering({"adjoint_sde": {"schedule_power": 2.0}}, backend="decaf")
    refuse_unsupported_tempering(None, backend="decaf")

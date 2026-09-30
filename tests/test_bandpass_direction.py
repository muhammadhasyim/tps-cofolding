"""Band-pass tilt direction ``D(x, sigma_k) - D(x, sigma_{k+1})``.

The drift direction heats every mode at every noise level, the noise shell
included. The band-pass direction is how the denoised structure changes with
the declared noise level at fixed input: it vanishes on modes that are still
noise, so the shell stays at nominal temperature and only resolved modes are
heated. It is a function of the state before the step's noise is drawn, so
the path weights stay exact.
"""

from __future__ import annotations

import math

import pytest
import torch

from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore
from tps_cofolding.backends.boltz.reverse_sde_sampler import TemperingGate
from tps_cofolding.backends.boltz.stochastic_heun import (
    reverse_sde_heun_innovation_step,
    reverse_sde_velocity,
)
from tps_cofolding.evaluation.tps.boltz_heun_kernel import BoltzHeunKernel
from tps_cofolding.evaluation.tps.oneopes_checkpoint import (
    CheckpointError,
    CompatibilitySpec,
)
from tps_cofolding.evaluation.tps.replica_config import replica_configs_from_campaign
from tps_cofolding.evaluation.tps.studies._kernel_build import (
    apply_tempering_direction,
    resolve_tempering_direction,
)
from tps_cofolding.evaluation.tps.tempering_theory import (
    bandpass_amplitude,
    harmonic_mode_temperature,
)
from tps_cofolding.physics.tilt import log_rn_increment_from_lq
from tests.mock_boltz_diffusion import GaussianPosteriorMockDiffusion

N_ATOMS = 3
MODE_VARIANCE = 100.0
KBT = 2.4943398


@pytest.fixture(autouse=True, scope="module")
def _single_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


class _Recording(GaussianPosteriorMockDiffusion):
    def __init__(self) -> None:
        super().__init__(mode_variance=MODE_VARIANCE)
        self.calls: list[tuple[int, list[float]]] = []

    def preconditioned_network_forward(
        self, noised_atom_coords, sigma, network_condition_kwargs=None,
    ):
        sig = torch.as_tensor(sigma, dtype=torch.float64).reshape(-1)
        self.calls.append((int(noised_atom_coords.shape[0]), sorted(set(sig.tolist()))))
        return super().preconditioned_network_forward(
            noised_atom_coords, sigma, network_condition_kwargs,
        )


def _kernel(
    n_steps: int = 8,
    *,
    direction: str = "bandpass",
    gate: TemperingGate | None = None,
    mock=None,
) -> BoltzHeunKernel:
    core = BoltzSamplerCore(
        mock if mock is not None else GaussianPosteriorMockDiffusion(MODE_VARIANCE),
        torch.ones(1, N_ATOMS, dtype=torch.float32),
        {},
        multiplicity=1,
        sampling_solver="stochastic_heun",
        record_tilt_direction=True,
    )
    core.build_schedule(n_steps)
    core.tempering_direction = direction
    core.tempering_gate = gate
    return BoltzHeunKernel(core, n_steps=n_steps, schedule_power=0.0)


def _sigmas(kernel: BoltzHeunKernel) -> list[float]:
    schedule = kernel.core.schedule
    return [float(s.sigma_tm) for s in schedule] + [float(schedule[-1].sigma_t)]


def _scale(beta: float) -> float:
    """Internal ``score_scale`` of a band-pass rung: shift is ``-theta(beta)``."""
    return 1.0 - bandpass_amplitude(beta)


# --- the step ----------------------------------------------------------------------


def test_step_tilts_along_the_direction_it_is_given() -> None:
    torch.manual_seed(1)
    x = torch.randn(2, 5, 3, dtype=torch.float64)
    z = torch.randn_like(x)
    direction = 0.1 * torch.randn_like(x)
    sigma, sigma_next, gamma = 1.7, 1.2, 0.8
    seen: list[torch.Tensor] = []

    def denoise(state, _sigma):
        seen.append(state.clone())
        return 0.3 * state

    step = reverse_sde_heun_innovation_step(
        x, 0.3 * x, sigma, sigma_next,
        denoise=denoise, score_scale=gamma, z=z, tilt_direction=direction,
    )
    h = sigma_next - sigma
    q = sigma**2 - sigma_next**2
    v0 = reverse_sde_velocity(x, 0.3 * x, sigma)
    eps = (gamma - 1.0) * direction + math.sqrt(q) * z
    assert torch.allclose(seen[0], x + h * v0 + eps, atol=1e-12)
    assert torch.equal(step.d_k, direction)
    assert torch.allclose(step.quadratic, (direction**2).sum((-2, -1)) / q)
    assert torch.allclose(step.linear, (eps * direction).sum((-2, -1)) / q)


# --- the sampler -------------------------------------------------------------------


def test_direction_is_the_change_of_the_denoised_structure_with_noise_level() -> None:
    kernel = _kernel()
    sigmas = _sigmas(kernel)
    torch.manual_seed(2)
    path = kernel.generate_path(batch_size=2, score_scale=_scale(0.7))
    for k in (1, 3, 5):
        x = path.trajectory[k].double()
        x = x - x.mean(dim=1, keepdim=True)
        signal = [MODE_VARIANCE / (MODE_VARIANCE + s * s) for s in sigmas[k : k + 2]]
        assert torch.allclose(
            path.step_tilt_dir[k].double(), x * (signal[0] - signal[1]), atol=1e-4,
        )


def test_final_step_to_zero_noise_carries_no_tilt() -> None:
    kernel = _kernel()
    torch.manual_seed(3)
    path = kernel.generate_path(batch_size=2, score_scale=_scale(0.7))
    assert float(path.step_tilt_dir[-1].abs().max()) == 0.0
    assert float(path.step_score_quadratic[-1].abs().max()) == 0.0


def test_one_extra_denoiser_call_only_where_the_tilt_is_on() -> None:
    mock = _Recording()
    gate = TemperingGate(kind="band", sigma_off_below=5.0, sigma_off_above=60.0)
    kernel = _kernel(gate=gate, mock=mock)
    sigmas = _sigmas(kernel)
    x0 = kernel.core.sample_initial_noise(batch_size=2)
    for k in range(len(sigmas) - 1):
        mock.calls.clear()
        kernel.core.single_forward_step_deterministic_identity(
            x0, k, score_scale=_scale(0.7), schedule_power=0.0,
        )
        levels = sorted({s for _rows, sig in mock.calls for s in sig}, reverse=True)
        rows = sum(n for n, _sig in mock.calls)
        last = k == len(sigmas) - 2
        inside = 5.0 <= sigmas[k] <= 60.0
        assert rows == 2 * (1 if last else 3 if inside else 2)
        assert levels[0] == pytest.approx(sigmas[k], rel=1e-6)


def test_drift_direction_makes_no_extra_call() -> None:
    mock = _Recording()
    kernel = _kernel(direction="drift", mock=mock)
    x0 = kernel.core.sample_initial_noise(batch_size=2)
    mock.calls.clear()
    kernel.core.single_forward_step_deterministic_identity(
        x0, 2, score_scale=0.85, schedule_power=0.0,
    )
    assert sum(n for n, _sig in mock.calls) == 4


class _ReusedOutput(GaussianPosteriorMockDiffusion):
    """A network that writes every answer into the same buffer.

    A compiled graph does this: the tensor a call returned is overwritten by
    the next call.
    """

    def __init__(self) -> None:
        super().__init__(mode_variance=MODE_VARIANCE)
        self._buffer: torch.Tensor | None = None

    def preconditioned_network_forward(
        self, noised_atom_coords, sigma, network_condition_kwargs=None,
    ):
        out = super().preconditioned_network_forward(
            noised_atom_coords, sigma, network_condition_kwargs,
        )
        if self._buffer is None or self._buffer.shape != out.shape:
            self._buffer = torch.empty_like(out)
        self._buffer.copy_(out)
        return self._buffer


def test_direction_survives_a_network_that_reuses_its_output() -> None:
    """With a padded batch the two noise levels are two calls."""
    batch = 2
    exact = _kernel(mock=GaussianPosteriorMockDiffusion(MODE_VARIANCE))
    reused = _kernel(mock=_ReusedOutput())
    for kernel in (exact, reused):
        kernel.core.compile_batch_pad = batch
    sigmas = _sigmas(exact)
    x = exact.core.sample_initial_noise(batch_size=batch)
    mask_3 = torch.ones(batch, N_ATOMS, 1)
    want_d, want_dir = exact.core._denoise_with_tilt_direction(
        x, sigmas[2], sigmas[3], c_gate=1.0, mask_3=mask_3,
    )
    got_d, got_dir = reused.core._denoise_with_tilt_direction(
        x, sigmas[2], sigmas[3], c_gate=1.0, mask_3=mask_3,
    )
    assert float(want_dir.abs().max()) > 0.0
    assert torch.allclose(got_d, want_d)
    assert torch.allclose(got_dir, want_dir)


def _moment(path) -> torch.Tensor:
    terminal = path.trajectory[-1].double()
    centred = terminal - terminal.mean(dim=1, keepdim=True)
    return centred.pow(2).mean(dim=(-2, -1))


@pytest.mark.parametrize("beta", [0.8, 0.6])
def test_bandpass_rung_reads_one_over_beta_with_a_nominal_noise_shell(beta) -> None:
    kernel = _kernel(n_steps=96)
    sigmas = _sigmas(kernel)
    torch.manual_seed(4)
    base = kernel.generate_path(batch_size=20000, score_scale=1.0)
    hot = kernel.generate_path(batch_size=20000, score_scale=_scale(beta))
    measured = float(_moment(hot).mean() / _moment(base).mean())
    predicted = harmonic_mode_temperature(
        sigmas, MODE_VARIANCE, shift=-bandpass_amplitude(beta), direction="bandpass",
    ).temperature
    assert measured == pytest.approx(predicted, rel=0.02)
    assert predicted == pytest.approx(1.0 / beta, rel=0.02)
    # While the mode is still noise (sigma^2 >> a) the shell is not heated.
    shell = hot.step_shell_quadratic.mean(dim=1) / base.step_shell_quadratic.mean(dim=1)
    noisy = [float(r) for r, s in zip(shell, sigmas) if s * s > 30.0 * MODE_VARIANCE]
    assert len(noisy) > 10
    assert max(abs(r - 1.0) for r in noisy) < 0.03


def test_bandpass_weights_reweight_the_rung_exactly() -> None:
    kernel = _kernel()
    beta, n = 0.6, 20000
    shift = -bandpass_amplitude(beta)
    torch.manual_seed(5)
    ref = _moment(kernel.generate_path(batch_size=n, score_scale=1.0))
    hot = kernel.generate_path(batch_size=n, score_scale=1.0 + shift)
    log_w = log_rn_increment_from_lq(
        hot.step_score_linear, hot.step_score_quadratic, scale=shift,
    ).sum(dim=0)
    weights = torch.exp(log_w - log_w.max())
    total = float(weights.sum())
    moment = _moment(hot)
    estimate = float((weights * moment).sum()) / total
    ess = total**2 / float((weights**2).sum())
    spread = float((weights * (moment - estimate) ** 2).sum()) / total
    tolerance = 4.0 * math.hypot(
        float(ref.std()) / math.sqrt(n), math.sqrt(spread / ess),
    )
    assert float(moment.mean()) > 1.2 * float(ref.mean())
    assert abs(estimate - float(ref.mean())) < tolerance


def test_bandpass_ladder_is_cheaper_than_the_drift_ladder() -> None:
    torch.manual_seed(6)
    drift = _kernel(n_steps=96, direction="drift").generate_path(
        batch_size=2000, score_scale=1.0,
    )
    band = _kernel(n_steps=96).generate_path(batch_size=2000, score_scale=1.0)
    q_drift = float(drift.step_score_quadratic.sum(dim=0).mean())
    q_band = float(band.step_score_quadratic.sum(dim=0).mean())
    # KL per unit (dT)^2 is Q/8 for the thermal drift tilt and Q/2 for band-pass.
    assert q_band / 2.0 < 0.5 * q_drift / 8.0


def test_legacy_placement_cannot_carry_a_bandpass_tilt() -> None:
    kernel = _kernel()
    kernel.core.tilt_placement = "legacy_corrector"
    x0 = kernel.core.sample_initial_noise(batch_size=1)
    with pytest.raises(ValueError, match="innovation"):
        kernel.core.single_forward_step_deterministic_identity(
            x0, 2, score_scale=_scale(0.7), schedule_power=0.0,
        )


# --- configuration -----------------------------------------------------------------


def _campaign(direction: str | None, *rungs: dict, preset: str = "thermal") -> dict:
    cfg: dict = {
        "replicas": {
            "preset": preset,
            "configs": [{"kbt": KBT, **r} for r in rungs],
        },
    }
    if direction is not None:
        cfg["adjoint_sde"] = {"tempering_direction": direction}
    return cfg


def test_direction_defaults_to_drift() -> None:
    assert resolve_tempering_direction(None) == "drift"
    assert resolve_tempering_direction({"adjoint_sde": {}}) == "drift"
    assert resolve_tempering_direction(_campaign("BandPass", {})) == "bandpass"
    with pytest.raises(ValueError, match="tempering_direction"):
        resolve_tempering_direction(_campaign("sideways", {}))


def test_bandpass_rungs_carry_the_calibrated_amplitude() -> None:
    cfg = replica_configs_from_campaign(_campaign("bandpass", {}, {"beta_scale": 0.7}))
    base, hot = cfg.replicas
    assert base.score_scale == 1.0
    assert hot.beta_scale == 0.7
    assert hot.score_scale == pytest.approx(1.0 - bandpass_amplitude(0.7))
    assert cfg.preset == "score"


def test_drift_rungs_are_unchanged_by_the_direction_key() -> None:
    cfg = replica_configs_from_campaign(_campaign("drift", {}, {"beta_scale": 0.7}))
    assert cfg.replicas[1].score_scale == pytest.approx(0.85)
    campaign = _campaign(None, {}, {"beta_scale": 0.7})
    campaign["rollout"] = {"integrator": "stochastic_heun"}
    cfg = replica_configs_from_campaign(campaign)
    assert cfg.replicas[1].score_scale == pytest.approx(0.85)
    # Without an integrator the campaign is Algorithm 18, where beta is the noise knob.
    cfg = replica_configs_from_campaign(_campaign(None, {}, {"beta_scale": 0.7}))
    assert cfg.replicas[1].score_scale == pytest.approx(0.7)
    assert cfg.replicas[1].noise_scale == pytest.approx(0.7 ** -0.5)


@pytest.mark.parametrize(
    ("campaign", "message"),
    [
        (_campaign("bandpass", {}, {"beta_scale": 0.7, "noise_scale": 1.1}), "noise_scale"),
        (_campaign("bandpass", {}, {"score_scale": 0.9}, preset="score"), "thermal"),
    ],
)
def test_bandpass_needs_a_thermal_ladder_at_fixed_variance(campaign, message) -> None:
    with pytest.raises(ValueError, match=message):
        replica_configs_from_campaign(campaign)


class _Core:
    tempering_direction = "drift"


class _Kernel:
    _tempering_direction = "drift"


def test_direction_is_applied_to_cores_and_kernels() -> None:
    core, kernel = _Core(), _Kernel()
    apply_tempering_direction("bandpass", core, kernel, None)
    assert core.tempering_direction == "bandpass"
    assert kernel._tempering_direction == "bandpass"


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


def test_direction_is_part_of_the_checkpoint_fingerprint() -> None:
    stored = _spec(tempering_direction="bandpass")
    restored = CompatibilitySpec.from_canonical_dict(stored.canonical_dict())
    assert restored.tempering_direction == "bandpass"
    with pytest.raises(CheckpointError, match="tempering_direction"):
        stored.validate_against(_spec())
    # Checkpoints written before the key existed used the drift direction.
    old = _spec().canonical_dict()
    del old["tempering_direction"]
    CompatibilitySpec.from_canonical_dict(old).validate_against(
        _spec(tempering_direction="drift"),
    )


# --- Euler kernel ------------------------------------------------------------------


def _euler_kernel(direction: str):
    from tps_cofolding.backends.of3p.kernel import build_of3p_session_from_modules
    from tps_cofolding.backends.of3p.sampler_core import OF3pConditioning
    from tps_cofolding.evaluation.tps.reverse_sde_kernel import (
        ScoreTemperingReverseSDEKernel,
    )

    cond = OF3pConditioning(
        batch={},
        s_inputs=torch.zeros(1, 2, dtype=torch.float64),
        s=torch.zeros(1, 2, dtype=torch.float64),
        z=torch.zeros(1, 2, 2, dtype=torch.float64),
        n_atoms=N_ATOMS,
        sigma_data=1.0,
        s_max=4.0,
        s_min=0.1,
        rho=1.0,
    )

    def _denoise(*, x_noisy, t_hat_noise_level, conditioning):
        del conditioning
        sig = torch.as_tensor(t_hat_noise_level, dtype=x_noisy.dtype).reshape(-1, 1, 1)
        return x_noisy / (1.0 + sig * sig)

    keys = [("A", i + 1, "CA") for i in range(N_ATOMS)]
    session = build_of3p_session_from_modules(
        _denoise,
        cond,
        n_atoms=N_ATOMS,
        num_sampling_steps=8,
        backend_atom_keys=keys,
        boltz_atom_keys=keys,
    )
    kernel = ScoreTemperingReverseSDEKernel(
        session, n_steps=8, schedule_power=0.0, record_tilt_direction=True,
    )
    kernel._tempering_direction = direction
    return kernel


def test_euler_kernel_tilts_along_the_bandpass_direction() -> None:
    kernel = _euler_kernel("bandpass")
    torch.manual_seed(8)
    path = kernel.generate_path(batch_size=2, score_scale=_scale(0.7))
    sigmas = [float(s) for s in path.sigmas.tolist()]
    k = 3
    x = path.trajectory[k].double()
    signal = [1.0 / (1.0 + s * s) for s in sigmas[k : k + 2]]
    assert torch.allclose(
        path.step_tilt_dir[k].double(), x * (signal[0] - signal[1]), atol=1e-5,
    )
    last = path.n_steps - 1
    if sigmas[-1] <= 0.0:
        assert float(path.step_tilt_dir[last].abs().max()) == 0.0
    drift = _euler_kernel("drift").generate_path(batch_size=2, score_scale=1.0)
    assert float(path.step_score_quadratic.sum()) < float(drift.step_score_quadratic.sum())

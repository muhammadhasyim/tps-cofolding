"""Band-pass tilt direction ``D(x, sigma_k) - D(x, sigma_{k+1})``.

The drift direction heats every mode at every noise level, the noise shell
included. The band-pass direction is how the denoised structure changes with
the declared noise level at fixed input: it vanishes on modes that are still
noise, so the shell stays at nominal temperature and only resolved modes are
heated. It is a function of the state before the step's noise is drawn, so
the path weights stay exact.
"""

from __future__ import annotations


import pytest
import torch

from tps_cofolding.backends.boltz2.sampler_core import BoltzSamplerCore
from tps_cofolding.enhanced.tempering.gate import TemperingGate
from tps_cofolding.backends.boltz2.kernel import BoltzHeunKernel
from tps_cofolding.io.checkpoint.compatibility import CheckpointError, CompatibilitySpec
from tps_cofolding.campaign.replicas import replica_configs_from_campaign
from tps_cofolding.enhanced.tempering.options import apply_tempering_direction, resolve_tempering_direction
from tps_cofolding.enhanced.tempering.spacing import bandpass_amplitude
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


# --- the sampler -------------------------------------------------------------------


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


def _moment(path) -> torch.Tensor:
    terminal = path.trajectory[-1].double()
    centred = terminal - terminal.mean(dim=1, keepdim=True)
    return centred.pow(2).mean(dim=(-2, -1))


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

"""``study.pcn.noise_frame`` and its checkpoint guard.

A swap hands a path to another rung. ``holder`` refreshes the path's noise as
the rung that now holds it sees it, which is what keeps every rung at its own
law. ``stored`` refreshes the noise as it was stored, which is what runs made
before the setting existed did; it is the only way to resume them unchanged.
"""

from __future__ import annotations

import pytest
import torch

from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore
from tps_cofolding.evaluation.tps.boltz_heun_kernel import BoltzHeunKernel
from tps_cofolding.evaluation.tps.oneopes_checkpoint import (
    CheckpointError,
    CompatibilitySpec,
)
from tps_cofolding.evaluation.tps.pcn import (
    NOISE_FRAMES,
    PCNConfig,
    pcn_config_from_dict,
    rung_base_draws,
)
from tps_cofolding.evaluation.tps.studies._kernel_build import (
    effective_pcn_noise_frame,
    enable_tilt_recording,
    resolve_pcn_noise_frame,
)
from tests.mock_boltz_diffusion import GaussianPosteriorMockDiffusion


def _campaign(frame: str | None = None, *, tempered: bool = True, placement: str | None = None):
    cfg: dict = {
        "replicas": {
            "configs": [{"kbt": 2.5}, {"kbt": 2.5, "score_scale": 0.9 if tempered else 1.0}],
        },
        "study": {},
        "adjoint_sde": {},
    }
    if frame is not None:
        cfg["study"]["pcn"] = {"rho": 0.8, "noise_frame": frame}
    if placement is not None:
        cfg["adjoint_sde"]["tilt_placement"] = placement
    return cfg


def test_the_two_frames() -> None:
    assert NOISE_FRAMES == frozenset({"holder", "stored"})


def test_noise_frame_defaults_to_the_holder_rung() -> None:
    assert resolve_pcn_noise_frame(None) == "holder"
    assert resolve_pcn_noise_frame({}) == "holder"
    assert resolve_pcn_noise_frame({"study": {"pcn": {"rho": 0.5}}}) == "holder"
    assert PCNConfig().noise_frame == "holder"


def test_noise_frame_is_read_from_the_pcn_block() -> None:
    assert resolve_pcn_noise_frame(_campaign("Stored")) == "stored"
    parsed = pcn_config_from_dict({"rho": 0.7, "noise_frame": "stored"})
    assert parsed.noise_frame == "stored" and parsed.rho == 0.7


@pytest.mark.parametrize("value", ["rung", "", 1, None])
def test_unknown_noise_frame_is_rejected(value) -> None:
    with pytest.raises(ValueError, match="noise_frame"):
        pcn_config_from_dict({"rho": 0.8, "noise_frame": value})
    with pytest.raises(ValueError, match="noise_frame"):
        resolve_pcn_noise_frame({"study": {"pcn": {"noise_frame": value}}})


def test_effective_frame_is_holder_only_for_a_tempered_ladder_that_asks_for_it() -> None:
    assert effective_pcn_noise_frame(_campaign()) == "holder"
    assert effective_pcn_noise_frame(_campaign("stored")) == "stored"
    # Nothing to convert on a ladder whose rungs all sample the base law.
    assert effective_pcn_noise_frame(_campaign(tempered=False)) == "stored"
    assert effective_pcn_noise_frame(None) == "stored"


def test_legacy_placement_cannot_use_the_holder_frame() -> None:
    """Under the legacy placement the Heun map depends on the rung, so noise
    converted to another rung does not reproduce the path."""
    with pytest.raises(ValueError, match="study.pcn.noise_frame: stored"):
        effective_pcn_noise_frame(
            _campaign(placement="legacy_corrector"), tilt_placement="legacy_corrector",
        )
    assert effective_pcn_noise_frame(
        _campaign("stored", placement="legacy_corrector"), tilt_placement="legacy_corrector",
    ) == "stored"
    # Untempered legacy campaigns have nothing to convert and nothing to refuse.
    assert effective_pcn_noise_frame(
        _campaign(tempered=False), tilt_placement="legacy_corrector",
    ) == "stored"


class _Core:
    record_tilt_direction = False


def test_tilt_directions_are_recorded_for_the_holder_frame_only() -> None:
    core = _Core()
    assert enable_tilt_recording(_campaign(), core) is True
    assert core.record_tilt_direction is True
    core = _Core()
    assert enable_tilt_recording(_campaign("stored"), core) is False
    assert core.record_tilt_direction is False


def test_stored_frame_leaves_paths_as_they_were_before_the_setting_existed() -> None:
    core = BoltzSamplerCore(
        GaussianPosteriorMockDiffusion(mode_variance=100.0),
        torch.ones(1, 4, dtype=torch.float32),
        {},
        multiplicity=1,
        sampling_solver="stochastic_heun",
    )
    core.build_schedule(8)
    core._always_record_score_tempering_stats = True
    enable_tilt_recording(_campaign("stored"), core)
    kernel = BoltzHeunKernel(core, n_steps=8, schedule_power=0.0)
    torch.manual_seed(3)
    path = kernel.generate_path(batch_size=5, score_scale=0.9)
    assert path.step_tilt_dir is None
    assert path.step_tilt_shift is None
    # The refresh then starts from the stored draws, whichever rung holds the path.
    assert torch.equal(rung_base_draws(path, shift=-0.3, noise_scale=1.0), path.step_eps)

    enable_tilt_recording(_campaign("holder"), core)
    torch.manual_seed(3)
    tagged = kernel.generate_path(batch_size=5, score_scale=0.9)
    assert tagged.step_tilt_dir is not None
    assert torch.equal(tagged.trajectory, path.trajectory)
    assert not torch.equal(
        rung_base_draws(tagged, shift=-0.3, noise_scale=1.0), tagged.step_eps,
    )


def _spec(**overrides) -> CompatibilitySpec:
    kwargs = dict(
        oneopes_mode="opes_explore",
        n_replicas=2,
        replica_configs=(
            {"kbt": 2.5, "bias_scale": 1.0, "score_scale": 1.0},
            {"kbt": 2.5, "bias_scale": 1.0, "score_scale": 0.9},
        ),
        exchange_interval=1,
        n_walkers_per_replica=1,
        master_seed=7,
        world_size=1,
        kernel_integrator="reverse_sde_euler",
        pcn_noise_frame="holder",
    )
    kwargs.update(overrides)
    return CompatibilitySpec(**kwargs)


def test_noise_frame_round_trips_through_the_manifest() -> None:
    for frame in ("holder", "stored"):
        spec = _spec(pcn_noise_frame=frame)
        restored = CompatibilitySpec.from_canonical_dict(spec.canonical_dict())
        restored.validate_against(spec)
        assert (restored.pcn_noise_frame or "stored") == frame


def test_checkpoints_without_the_key_were_written_with_stored_noise() -> None:
    old = _spec().canonical_dict()
    del old["pcn_noise_frame"]
    restored = CompatibilitySpec.from_canonical_dict(old)
    restored.validate_against(_spec(pcn_noise_frame="stored"))
    restored.validate_against(_spec(pcn_noise_frame=None))
    with pytest.raises(CheckpointError, match="pcn_noise_frame"):
        restored.validate_against(_spec(pcn_noise_frame="holder"))


def test_checkpoint_refuses_to_resume_under_the_other_frame() -> None:
    with pytest.raises(CheckpointError, match="pcn_noise_frame"):
        _spec(pcn_noise_frame="holder").validate_against(_spec(pcn_noise_frame="stored"))


def test_the_refusal_says_which_keys_resume_the_run_as_it_was_sampled() -> None:
    old = _spec(kernel_integrator="stochastic_heun").canonical_dict()
    del old["pcn_noise_frame"]
    del old["tilt_placement"]
    restored = CompatibilitySpec.from_canonical_dict(old)
    runtime = _spec(
        kernel_integrator="stochastic_heun", tilt_placement="innovation",
        pcn_noise_frame="holder",
    )
    with pytest.raises(CheckpointError) as raised:
        restored.validate_against(runtime)
    message = str(raised.value)
    assert "adjoint_sde.tilt_placement: legacy_corrector" in message
    assert "study.pcn.noise_frame: stored" in message

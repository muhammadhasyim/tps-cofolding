"""``adjoint_sde.tilt_placement`` and its checkpoint guard.

The placement changes every tempered stochastic-Heun step, so a checkpoint
written under one placement must not resume under the other.
"""

from __future__ import annotations

import pytest

from tps_cofolding.backends.boltz.stochastic_heun import TILT_PLACEMENTS
from tps_cofolding.evaluation.tps import tempering_theory
from tps_cofolding.evaluation.tps.oneopes_checkpoint import (
    CheckpointError,
    CompatibilitySpec,
)
from tps_cofolding.evaluation.tps.studies._kernel_build import (
    campaign_has_tempered_rungs,
    enable_tilt_recording,
    resolve_tilt_placement,
)


def _ladder(*rungs: dict) -> dict:
    return {"replicas": {"configs": [{"kbt": 2.5, **rung} for rung in rungs]}}


def test_untempered_campaigns_have_no_tempered_rungs() -> None:
    assert not campaign_has_tempered_rungs(None)
    assert not campaign_has_tempered_rungs({})
    assert not campaign_has_tempered_rungs(_ladder({}, {"score_scale": 1.0}))
    assert not campaign_has_tempered_rungs(_ladder({"noise_scale": 1.0, "n_walkers": 8}))


def test_any_tempering_knob_makes_a_tempered_ladder() -> None:
    assert campaign_has_tempered_rungs(_ladder({}, {"score_scale": 0.9}))
    assert campaign_has_tempered_rungs(_ladder({}, {"noise_scale": 1.1}))
    assert campaign_has_tempered_rungs(_ladder({}, {"beta_scale": 0.8}))


class _Core:
    record_tilt_direction = False


class _EulerKernel:
    _record_tilt_direction = False


class _Wrapped:
    def __init__(self) -> None:
        self.inner = _EulerKernel()


def test_tilt_recording_follows_the_ladder() -> None:
    tempered = _ladder({}, {"score_scale": 0.9})
    core, plain, wrapped = _Core(), _EulerKernel(), _Wrapped()
    enable_tilt_recording(tempered, core, plain, wrapped, None)
    assert core.record_tilt_direction is True
    assert plain._record_tilt_direction is True
    assert wrapped.inner._record_tilt_direction is True

    core, plain = _Core(), _EulerKernel()
    enable_tilt_recording(_ladder({}), core, plain)
    assert core.record_tilt_direction is False
    assert plain._record_tilt_direction is False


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
        kernel_integrator="stochastic_heun",
        tilt_placement="innovation",
    )
    kwargs.update(overrides)
    return CompatibilitySpec(**kwargs)


def test_placement_defaults_to_the_exact_one() -> None:
    assert resolve_tilt_placement(None) == "innovation"
    assert resolve_tilt_placement({}) == "innovation"
    assert resolve_tilt_placement({"adjoint_sde": {"schedule_power": 0.0}}) == "innovation"


def test_placement_is_read_from_adjoint_sde() -> None:
    cfg = {"adjoint_sde": {"tilt_placement": "Legacy_Corrector"}}
    assert resolve_tilt_placement(cfg) == "legacy_corrector"


def test_unknown_placement_is_rejected_at_config_time() -> None:
    with pytest.raises(ValueError, match="tilt_placement"):
        resolve_tilt_placement({"adjoint_sde": {"tilt_placement": "predictor"}})


def test_theory_and_sampler_agree_on_placement_names() -> None:
    assert tempering_theory.TILT_PLACEMENTS == TILT_PLACEMENTS


def test_placement_round_trips_through_the_manifest() -> None:
    spec = _spec(tilt_placement="legacy_corrector")
    restored = CompatibilitySpec.from_canonical_dict(spec.canonical_dict())
    assert restored.tilt_placement == "legacy_corrector"
    restored.validate_against(spec)


def test_checkpoint_refuses_to_resume_under_another_placement() -> None:
    stored = _spec(tilt_placement="legacy_corrector")
    with pytest.raises(CheckpointError, match="tilt_placement"):
        stored.validate_against(_spec(tilt_placement="innovation"))


def test_heun_checkpoints_without_the_key_were_written_under_the_legacy_placement() -> None:
    old = _spec().canonical_dict()
    del old["tilt_placement"]
    restored = CompatibilitySpec.from_canonical_dict(old)
    assert restored.tilt_placement == "legacy_corrector"
    with pytest.raises(CheckpointError, match="tilt_placement"):
        restored.validate_against(_spec())
    restored.validate_against(_spec(tilt_placement="legacy_corrector"))


@pytest.mark.parametrize("integrator", ["reverse_sde_euler", "heun_churn", None])
def test_kernels_without_a_heun_predictor_record_no_placement(integrator) -> None:
    old = _spec(kernel_integrator=integrator, tilt_placement=None).canonical_dict()
    del old["tilt_placement"]
    restored = CompatibilitySpec.from_canonical_dict(old)
    assert restored.tilt_placement is None
    restored.validate_against(_spec(kernel_integrator=integrator, tilt_placement=None))

"""Checkpoint fingerprint for the AF3 Algorithm 18 sampler."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from tps_cofolding.evaluation.tps.oneopes_checkpoint import (
    CheckpointError,
    CompatibilitySpec,
)

#: SHA-256 of ``_legacy_spec().canonical_dict()`` computed BEFORE the
#: ``sampler_params`` / ``pcn_augmentation`` fields existed. A manifest written
#: by an older run must keep this fingerprint.
LEGACY_FINGERPRINT = "4ab2e2184f7633bcf84b1417b3e0f1a25b4399a0497b9f14cd48b82fac57c445"

AF3_PARAMS = {
    "gamma_0": 0.8,
    "gamma_min": 1.0,
    "lambda_": 1.003,
    "eta": 1.5,
    "rho": 7.0,
    "sigma_min": 0.0004,
    "sigma_max": 160.0,
    "sigma_data": 16.0,
    "align_to_denoised": True,
    "augmentation": "keep",
}


def _legacy_spec(**overrides) -> CompatibilitySpec:
    kwargs = {
        "oneopes_mode": "torch",
        "n_replicas": 2,
        "replica_configs": (
            {
                "kbt": 2.5,
                "bias_scale": 1.0,
                "multithermal_temp_max": None,
                "score_scale": 1.0,
                "noise_scale": 1.0,
            },
            {
                "kbt": 2.5,
                "bias_scale": 1.0,
                "multithermal_temp_max": None,
                "score_scale": 0.95,
                "noise_scale": 1.0,
            },
        ),
        "exchange_interval": 1,
        "n_walkers_per_replica": 1,
        "master_seed": 42,
        "world_size": 1,
        "path_shape": (4, 1, 2, 3),
        "replica_tempering_mode": "score_tempering",
        "kernel_integrator": "stochastic_heun",
        "schedule_power": 2.0,
        "sigma_min_stop": 0.032,
        "sigma_tempering_max": 1.0,
        "sigma_tempering_min": 0.1,
        "tilt_placement": "innovation",
        "pcn_noise_frame": "holder",
        "pcn_prob": 0.3,
        "pcn_rho": 0.8,
        "pcn_full_seed": False,
    }
    kwargs.update(overrides)
    return CompatibilitySpec(**kwargs)


def _af3_spec(**overrides) -> CompatibilitySpec:
    kwargs = {
        "kernel_integrator": "af3",
        "tilt_placement": None,
        "tempering_direction": "prefix_velocity",
        "sampler_params": dict(AF3_PARAMS),
        "pcn_augmentation": "keep",
    }
    kwargs.update(overrides)
    return _legacy_spec(**kwargs)


def _through_json(spec: CompatibilitySpec) -> CompatibilitySpec:
    return CompatibilitySpec.from_canonical_dict(
        json.loads(json.dumps(spec.canonical_dict())),
    )


def test_legacy_spec_fingerprint_is_byte_identical() -> None:
    spec = _legacy_spec()
    canonical = spec.canonical_dict()
    assert "sampler_params" not in canonical
    assert "pcn_augmentation" not in canonical
    assert spec.fingerprint() == LEGACY_FINGERPRINT


def test_keep_augmentation_and_no_sampler_params_leave_legacy_hash() -> None:
    # canonical None == "keep": an explicit "keep" hashes like an old manifest.
    assert _legacy_spec(pcn_augmentation="keep").fingerprint() == LEGACY_FINGERPRINT


def test_old_manifest_reads_as_none() -> None:
    spec = CompatibilitySpec.from_canonical_dict(_legacy_spec().canonical_dict())
    assert spec.sampler_params is None
    assert spec.pcn_augmentation is None
    assert spec.canonical_dict() == _legacy_spec().canonical_dict()
    assert spec.fingerprint() == LEGACY_FINGERPRINT


def test_sampler_params_round_trip_and_fingerprint_stable() -> None:
    spec = _af3_spec()
    canonical = spec.canonical_dict()
    assert canonical["sampler_params"] == AF3_PARAMS
    back = _through_json(spec)
    assert back.sampler_params == AF3_PARAMS
    assert back.canonical_dict() == canonical
    assert back.fingerprint() == spec.fingerprint()
    assert spec.fingerprint() != LEGACY_FINGERPRINT


def test_sampler_params_floats_are_rounded_to_12_significant_digits() -> None:
    noisy = dict(AF3_PARAMS, sigma_min=0.0004 * (1 + 3e-16), gamma_0=0.8 + 1e-16)
    spec = _af3_spec(sampler_params=noisy)
    assert spec.canonical_dict()["sampler_params"] == AF3_PARAMS
    assert spec.fingerprint() == _af3_spec().fingerprint()
    # A genuinely different value survives the rounding.
    other = _af3_spec(sampler_params=dict(AF3_PARAMS, sigma_min=0.0005))
    assert other.fingerprint() != _af3_spec().fingerprint()


def test_redraw_augmentation_round_trips() -> None:
    spec = _af3_spec(pcn_augmentation="redraw")
    assert spec.canonical_dict()["pcn_augmentation"] == "redraw"
    assert _through_json(spec).pcn_augmentation == "redraw"
    assert spec.fingerprint() != _af3_spec().fingerprint()


def test_af3_manifest_without_direction_reads_as_prefix_velocity() -> None:
    canonical = _af3_spec().canonical_dict()
    canonical["tempering_direction"] = None
    assert CompatibilitySpec.from_canonical_dict(canonical).tempering_direction == (
        "prefix_velocity"
    )
    canonical.pop("tempering_direction")
    assert CompatibilitySpec.from_canonical_dict(canonical).tempering_direction == (
        "prefix_velocity"
    )


def test_reverse_sde_manifest_without_direction_stays_drift() -> None:
    canonical = _legacy_spec(kernel_integrator="reverse_sde_euler").canonical_dict()
    spec = CompatibilitySpec.from_canonical_dict(canonical)
    assert spec.tempering_direction != "prefix_velocity"
    # None and "drift" are the same thing on the reverse-SDE kernel.
    assert spec.canonical_dict() == replace(spec, tempering_direction="drift").canonical_dict()


def test_af3_pre_noise_score_direction_is_kept() -> None:
    spec = _af3_spec(tempering_direction="pre_noise_score")
    assert _through_json(spec).tempering_direction == "pre_noise_score"


def test_matching_af3_specs_validate() -> None:
    _through_json(_af3_spec()).validate_against(_af3_spec())


@pytest.mark.parametrize(
    "stored",
    ["stochastic_heun", "heun_churn", "reverse_sde_euler"],
)
def test_integrator_mismatch_names_yaml_key_and_stored_value(stored: str) -> None:
    checkpoint = _legacy_spec(kernel_integrator=stored)
    with pytest.raises(CheckpointError) as err:
        checkpoint.validate_against(_af3_spec())
    message = str(err.value)
    assert "kernel_integrator" in message
    assert "rollout.integrator" in message
    assert f"rollout.integrator: {stored}" in message


def test_sampler_params_alignment_mismatch_names_the_entry() -> None:
    checkpoint = _af3_spec(sampler_params=dict(AF3_PARAMS, align_to_denoised=False))
    with pytest.raises(CheckpointError) as err:
        checkpoint.validate_against(_af3_spec())
    message = str(err.value)
    assert "sampler_params" in message
    assert "align_to_denoised" in message
    assert "gamma_0" not in message


def test_sampler_params_sigma_min_mismatch_names_the_entry() -> None:
    checkpoint = _af3_spec(sampler_params=dict(AF3_PARAMS, sigma_min=0.002))
    with pytest.raises(CheckpointError) as err:
        _af3_spec().validate_against(checkpoint)
    message = str(err.value)
    assert "sigma_min" in message
    assert "align_to_denoised" not in message


def test_pcn_augmentation_mismatch_names_yaml_key() -> None:
    checkpoint = _af3_spec(pcn_augmentation="redraw")
    with pytest.raises(CheckpointError) as err:
        checkpoint.validate_against(_af3_spec(pcn_augmentation="keep"))
    message = str(err.value)
    assert "pcn_augmentation" in message
    assert "study.pcn.augmentation" in message
    assert "redraw" in message


def test_old_checkpoint_matches_runtime_keep_but_not_redraw() -> None:
    old = _legacy_spec()
    old.validate_against(_legacy_spec(pcn_augmentation="keep"))
    with pytest.raises(CheckpointError, match="study.pcn.augmentation"):
        old.validate_against(_legacy_spec(pcn_augmentation="redraw"))


def test_replace_keeps_new_fields() -> None:
    spec = replace(_af3_spec(), master_seed=7)
    assert spec.sampler_params == AF3_PARAMS
    assert spec.pcn_augmentation == "keep"


def test_build_compatibility_spec_threads_sampler_params_and_augmentation() -> None:
    from tps_cofolding.evaluation.tps.replica_config import (
        ReplicaConfig,
        ReplicaExchangeConfig,
    )
    from tps_cofolding.evaluation.tps.studies.oneopes import _build_compatibility_spec

    replica_cfg = ReplicaExchangeConfig(
        replicas=(ReplicaConfig(kbt=2.5), ReplicaConfig(kbt=2.5)),
        exchange_interval=1,
    )
    common = {
        "explore_mode": "torch",
        "replica_cfg": replica_cfg,
        "bias_engine": "torch",
        "leading_pace": 1,
        "exchange_interval": 1,
        "n_walkers": 1,
        "master_seed": 3,
        "world_size": 1,
        "collect_replica0_interval": 1,
        "shared_explore": False,
        "leading_ndim": 1,
        "aux_names": (),
        "deterministic": False,
    }
    spec = _build_compatibility_spec(
        **common,
        kernel_integrator="af3",
        sampler_params=dict(AF3_PARAMS),
        pcn_augmentation="redraw",
    )
    assert spec.sampler_params == AF3_PARAMS
    assert spec.pcn_augmentation == "redraw"
    bare = _build_compatibility_spec(**common)
    assert bare.sampler_params is None
    assert bare.pcn_augmentation is None

"""Pooled-FES routing for every path-tempered ladder, not just score/noise.

The showcase noise track runs ``mode: fdt_tempering``. Before this gate existed,
the study driver keyed pooled output on ``score_tempering or noise_tempering``
only, so an FDT run silently fell back to replica-0 samples: it wrote
``replica0_reweight_fes.json`` instead of a pooled file and left
``normalize_per_replica`` off. That discards the six hot rungs the ladder was
planned for and makes the pooled ESS diagnostic unavailable.

Both knobs must key on :data:`PATH_TEMPERING_MODES` instead.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from tps_cofolding.evaluation.tps.oneopes_fes import (
    ReplicaCVSample,
    pooled_fes_filename,
    resolve_pooling_policy,
    reweight_log_weights_for_samples,
    reweight_log_weights_pooled,
    should_normalize_per_replica,
)
from tps_cofolding.evaluation.tps.replica_config import MW_MODE, PATH_TEMPERING_MODES


@pytest.mark.parametrize("mode", sorted(PATH_TEMPERING_MODES))
def test_every_path_tempered_mode_normalizes_per_replica(mode: str) -> None:
    """Pooling rungs with different path weights needs equal replica mass."""
    assert should_normalize_per_replica(mode) is True


@pytest.mark.parametrize("mode", ["cv_tempering", "cv_umbrella", None, ""])
def test_bias_only_modes_do_not_normalize(mode: str | None) -> None:
    """Replicas differing only by bias share one law; per-replica mass is wrong."""
    assert should_normalize_per_replica(mode) is False


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("score_tempering", "all_replicas_score_reweight_fes.json"),
        ("noise_tempering_edm", "all_replicas_noise_reweight_fes.json"),
        ("fdt_tempering", "all_replicas_noise_reweight_fes.json"),
        ("joint_tempering", "all_replicas_joint_reweight_fes.json"),
        ("cv_tempering", "replica0_reweight_fes.json"),
        (None, "replica0_reweight_fes.json"),
    ],
)
def test_pooled_fes_filename_covers_every_mode(mode: str | None, expected: str) -> None:
    """FDT is a variance ladder, so it shares the noise consumer filename."""
    assert pooled_fes_filename(mode) == expected


@pytest.mark.parametrize("mode", sorted(PATH_TEMPERING_MODES))
def test_pooled_filename_is_an_all_replica_file_for_path_modes(mode: str) -> None:
    assert pooled_fes_filename(mode).startswith("all_replicas_")


def _two_rung_rows() -> list[ReplicaCVSample]:
    """Rung 1 carries a large constant path weight, so raw pooling lets it win."""
    rows: list[ReplicaCVSample] = []
    for step in range(4):
        rows.append(
            ReplicaCVSample(
                replica_idx=0,
                mc_step=step,
                cv=(0.1 * step,),
                explore_bias_kbt=0.0,
                log_path_weight=0.0,
                tempering_mode="fdt_tempering",
            ),
        )
        rows.append(
            ReplicaCVSample(
                replica_idx=1,
                mc_step=step,
                cv=(1.0 + 0.1 * step,),
                explore_bias_kbt=0.0,
                log_path_weight=20.0,
                tempering_mode="fdt_tempering",
            ),
        )
    return rows


def test_fdt_normalization_equalizes_replica_mass() -> None:
    """Without normalization the hot rung's offset swamps the base rung."""
    rows = _two_rung_rows()
    raw = reweight_log_weights_for_samples(
        rows, kbt0=1.0, tempering_mode="fdt_tempering", normalize_per_replica=False,
    )
    normalized = reweight_log_weights_for_samples(
        rows, kbt0=1.0, tempering_mode="fdt_tempering", normalize_per_replica=True,
    )
    ridx = np.asarray([r.replica_idx for r in rows])

    raw_mass_0 = float(np.exp(raw[ridx == 0]).sum())
    raw_mass_1 = float(np.exp(raw[ridx == 1]).sum())
    assert raw_mass_1 > 1e6 * raw_mass_0

    for rid in (0, 1):
        mass = float(np.exp(normalized[ridx == rid]).sum())
        assert mass == pytest.approx(1.0)


# --- resolve_pooling_policy: the SNIS policy must match the bias topology --


@pytest.mark.parametrize("mode", sorted(PATH_TEMPERING_MODES - {MW_MODE}))
def test_non_mw_path_tempering_always_pools_globally(mode: str) -> None:
    """Score/noise/fdt/joint ladders always run one shared kernel set."""
    assert resolve_pooling_policy(mode, bias_sharing="global") == "opes_global"
    assert resolve_pooling_policy(mode, bias_sharing="per_group") == "opes_global"


def test_mw_global_bias_sharing_pools_globally() -> None:
    assert resolve_pooling_policy(MW_MODE, bias_sharing="global") == "opes_global"


def test_mw_per_group_bias_sharing_restricts_to_r0() -> None:
    """Independent per-group kernels have no common cross-rung normalizer."""
    assert resolve_pooling_policy(MW_MODE, bias_sharing="per_group") == "opes_r0"


@pytest.mark.parametrize("mode", ["cv_tempering", "cv_umbrella", None, ""])
def test_bias_only_modes_never_pool(mode: str | None) -> None:
    assert resolve_pooling_policy(mode, bias_sharing="per_group") == "none"


# --- reweight_log_weights_pooled: full-length, -inf-excluded policies -----


def _mw_two_group_rows() -> list[ReplicaCVSample]:
    """Group 0 (base) and group 1 (hot, large constant path weight)."""
    rows: list[ReplicaCVSample] = []
    for step in range(6):
        rows.append(
            ReplicaCVSample(
                replica_idx=0,
                mc_step=step,
                cv=(0.1 * step,),
                explore_bias_kbt=0.0,
                log_path_weight=0.0,
                tempering_mode=MW_MODE,
            ),
        )
        rows.append(
            ReplicaCVSample(
                replica_idx=1,
                mc_step=step,
                cv=(1.0 + 0.1 * step,),
                explore_bias_kbt=0.0,
                log_path_weight=20.0,
                tempering_mode=MW_MODE,
            ),
        )
    return rows


def test_opes_r0_keeps_only_replica_zero() -> None:
    rows = _mw_two_group_rows()
    log_w = reweight_log_weights_pooled(rows, kbt0=1.0, policy="opes_r0")
    ridx = np.asarray([r.replica_idx for r in rows])
    assert np.all(np.isfinite(log_w[ridx == 0]))
    assert np.all(np.isneginf(log_w[ridx == 1]))


def test_opes_global_keeps_every_finite_rung_unnormalized() -> None:
    rows = _mw_two_group_rows()
    log_w = reweight_log_weights_pooled(rows, kbt0=1.0, policy="opes_global")
    assert np.all(np.isfinite(log_w))
    ridx = np.asarray([r.replica_idx for r in rows])
    # Unlike equal_rung_legacy, the hot rung's huge path weight survives raw.
    assert float(np.max(log_w[ridx == 1])) > float(np.max(log_w[ridx == 0])) + 10.0


def test_equal_rung_legacy_matches_normalize_log_weights_per_replica() -> None:
    rows = _mw_two_group_rows()
    log_w = reweight_log_weights_pooled(rows, kbt0=1.0, policy="equal_rung_legacy")
    ridx = np.asarray([r.replica_idx for r in rows])
    for rid in (0, 1):
        mass = float(np.exp(log_w[ridx == rid]).sum())
        assert mass == pytest.approx(1.0)


def test_pooled_burnin_is_per_rung_by_mc_step_not_position() -> None:
    """Interleaved storage order must not corrupt which samples burn in.

    Both rungs here have identical trajectories offset by a constant, so a
    correct per-rung burn-in drops exactly the first sample of each rung
    regardless of how the rows are interleaved in storage.
    """
    rows = _mw_two_group_rows()
    log_w = reweight_log_weights_pooled(
        rows, kbt0=1.0, policy="opes_global", burnin_fraction=1.0 / 6.0,
    )
    for row, value in zip(rows, log_w):
        if row.mc_step == 0:
            assert math.isinf(value) and value < 0
        else:
            assert math.isfinite(value)


def test_pooled_unknown_policy_is_rejected() -> None:
    rows = _mw_two_group_rows()
    with pytest.raises(ValueError, match="policy"):
        reweight_log_weights_pooled(rows, kbt0=1.0, policy="bogus")


def test_pooled_empty_input_returns_empty_array() -> None:
    log_w = reweight_log_weights_pooled([], kbt0=1.0, policy="opes_global")
    assert log_w.shape == (0,)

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

import pytest

from tps_cofolding.evaluation.tps.oneopes_fes import (
    ReplicaCVSample,
    pooled_fes_filename,
    reweight_log_weights_for_samples,
    should_normalize_per_replica,
)
from tps_cofolding.evaluation.tps.replica_config import PATH_TEMPERING_MODES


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
    import numpy as np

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

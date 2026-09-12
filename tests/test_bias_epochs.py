"""Bias-epoch snapshots and the adiabaticity check that validates using them.

Epoch MBAR treats the run as a sequence of fixed biases. That is a fiction --
the bias moved continuously -- and the fiction is only harmless when the bias
moved slower than the sampler relaxed. These tests cover both halves: getting
the historical biases back off disk, and deciding whether they were slow
enough to be treated as static.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from tps_cofolding.evaluation.tps.bias_epochs import (
    BIAS_EPOCH_DIRNAME,
    BiasEpoch,
    adiabaticity_report,
    assign_sample_epochs,
    discover_bias_epochs,
    epoch_bias_kbt_fn,
    integrated_autocorrelation_time,
    write_bias_epoch_snapshot,
)
from tps_cofolding.evaluation.tps.oneopes_fes import ReplicaCVSample
from tps_cofolding.evaluation.tps.studies.oneopes import _maybe_write_bias_epoch
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.bias.reweighting import evaluate_bias_kbt


def _bias_with_kernels(centers: tuple[float, ...], *, kbt: float = 2.5) -> TorchOPESBias:
    bias = TorchOPESBias(ndim=1, kbt=kbt, barrier=5.0, biasfactor=10.0, device="cpu")
    for center in centers:
        bias._add_kernel(  # noqa: SLF001
            torch.tensor([center], dtype=torch.float64),
            torch.tensor([0.3], dtype=torch.float64),
            1.0,
        )
    return bias


# --- snapshots on disk ----------------------------------------------------


def test_snapshots_live_outside_the_pruned_checkpoint_tree(tmp_path: Path) -> None:
    """Generation dirs are rotated away; these have to outlive them."""
    path = write_bias_epoch_snapshot(
        _bias_with_kernels((0.0,)), tmp_path, epoch_index=0, mc_step=100,
    )
    assert path.parent == tmp_path / BIAS_EPOCH_DIRNAME
    assert "checkpoints" not in path.parts
    assert path.is_file()


def test_snapshots_are_discovered_in_step_order(tmp_path: Path) -> None:
    for index, mc_step in enumerate((0, 250, 90)):
        write_bias_epoch_snapshot(
            _bias_with_kernels((0.1 * index,)),
            tmp_path,
            epoch_index=index,
            mc_step=mc_step,
        )
    found = discover_bias_epochs(tmp_path)
    assert [epoch.mc_step for epoch in found] == [0, 90, 250]
    assert [epoch.index for epoch in found] == [0, 1, 2]


def test_rewriting_an_epoch_replaces_rather_than_duplicates(tmp_path: Path) -> None:
    """Resume replays rounds, so the same epoch can be written twice."""
    write_bias_epoch_snapshot(_bias_with_kernels((0.0,)), tmp_path, epoch_index=0, mc_step=10)
    write_bias_epoch_snapshot(_bias_with_kernels((1.0,)), tmp_path, epoch_index=0, mc_step=10)
    assert len(discover_bias_epochs(tmp_path)) == 1


def test_no_snapshot_directory_yields_no_epochs(tmp_path: Path) -> None:
    assert discover_bias_epochs(tmp_path) == []


# --- the checkpoint-hook gate ---------------------------------------------


def test_snapshots_are_off_unless_a_stride_is_configured(tmp_path: Path) -> None:
    """In-flight runs must not start writing files they never used to."""
    _maybe_write_bias_epoch(
        _bias_with_kernels((0.0,)), tmp_path, mc_step=100, stride=0,
    )
    assert discover_bias_epochs(tmp_path) == []


def test_the_stride_sets_the_epoch_boundaries(tmp_path: Path) -> None:
    for mc_step in (0, 40, 99, 100, 150, 200):
        _maybe_write_bias_epoch(
            _bias_with_kernels((0.01 * mc_step,)), tmp_path, mc_step=mc_step, stride=100,
        )
    found = discover_bias_epochs(tmp_path)
    # One snapshot per stride window, taken at the first checkpoint inside it.
    assert [epoch.mc_step for epoch in found] == [0, 100, 200]


def test_a_bias_that_cannot_snapshot_is_skipped(tmp_path: Path) -> None:
    _maybe_write_bias_epoch(object(), tmp_path, mc_step=0, stride=100)
    assert discover_bias_epochs(tmp_path) == []


def test_restored_bias_reproduces_the_original(tmp_path: Path) -> None:
    bias = _bias_with_kernels((-0.4, 0.2, 0.9))
    write_bias_epoch_snapshot(bias, tmp_path, epoch_index=0, mc_step=0)
    epochs = discover_bias_epochs(tmp_path)

    cv = np.array([[-0.4], [0.0], [0.5], [2.0]])
    restored = epoch_bias_kbt_fn(epochs)(0, cv)
    expected = [
        evaluate_bias_kbt(bias, torch.tensor(row, dtype=torch.float64)) for row in cv
    ]
    np.testing.assert_allclose(restored, expected, atol=1e-12)


def test_batch_evaluation_matches_the_scalar_reference(tmp_path: Path) -> None:
    """The vectorised path must not drift from ``evaluate_bias_kbt``."""
    bias = _bias_with_kernels(tuple(np.linspace(-1.5, 1.5, 40)))
    write_bias_epoch_snapshot(bias, tmp_path, epoch_index=0, mc_step=0)
    cv = np.linspace(-2.5, 2.5, 97).reshape(-1, 1)

    batched = epoch_bias_kbt_fn(discover_bias_epochs(tmp_path))(0, cv)
    scalar = [
        evaluate_bias_kbt(bias, torch.tensor(row, dtype=torch.float64)) for row in cv
    ]
    np.testing.assert_allclose(batched, scalar, atol=1e-10)


def test_unknown_epoch_is_rejected(tmp_path: Path) -> None:
    write_bias_epoch_snapshot(_bias_with_kernels((0.0,)), tmp_path, epoch_index=0, mc_step=0)
    with pytest.raises(KeyError, match="epoch 4"):
        epoch_bias_kbt_fn(discover_bias_epochs(tmp_path))(4, np.zeros((2, 1)))


# --- multi-CV dumps against a lower-dimensional bias ----------------------


def _bias_2d_with_kernels(centers: tuple[tuple[float, float], ...]) -> TorchOPESBias:
    bias = TorchOPESBias(ndim=2, kbt=2.5, barrier=5.0, biasfactor=10.0, device="cpu")
    for cx, cy in centers:
        bias._add_kernel(  # noqa: SLF001
            torch.tensor([cx, cy], dtype=torch.float64),
            torch.tensor([0.3, 0.3], dtype=torch.float64),
            1.0,
        )
    return bias


def test_six_cv_dump_evaluates_against_a_two_dim_bias(tmp_path: Path) -> None:
    """The production case: ``dump_cvs`` is wider than the bias.

    The Boltz cells bias two CVs but dump six, and
    ``stored_replica0_cv_names`` puts the bias CVs first, so the epoch bias fn
    has to take the leading columns. Passing all six raised "The size of
    tensor a (6) must match the size of tensor b (2)", which
    ``_mbar_fes_kwargs`` swallowed into a warning -- dropping epoch MBAR for
    the whole run while still writing a plausible FES.
    """
    bias = _bias_2d_with_kernels(((0.0, 0.0), (0.5, -0.3)))
    write_bias_epoch_snapshot(bias, tmp_path, epoch_index=0, mc_step=0)
    epochs = discover_bias_epochs(tmp_path)

    # (ligand_rmsd, ligand_pocket_dist) then four dump-only extras.
    cv_six = np.array(
        [
            [0.0, 0.0, 11.0, 0.4, 1.2, -2.0],
            [0.5, -0.3, 7.0, 0.1, 0.3, 1.5],
            [2.0, 1.0, 3.0, 0.9, 2.9, 0.0],
        ],
    )
    values = epoch_bias_kbt_fn(epochs)(0, cv_six)

    assert values.shape == (3,)
    assert np.all(np.isfinite(values))
    # Identical to evaluating only the two columns the bias actually acts on.
    expected = epoch_bias_kbt_fn(epochs)(0, cv_six[:, :2])
    np.testing.assert_allclose(values, expected, atol=1e-12)


def test_a_dump_narrower_than_the_bias_is_an_error(tmp_path: Path) -> None:
    """Too few CVs cannot be padded away -- that is a real config mismatch."""
    write_bias_epoch_snapshot(
        _bias_2d_with_kernels(((0.0, 0.0),)), tmp_path, epoch_index=0, mc_step=0,
    )
    epochs = discover_bias_epochs(tmp_path)
    with pytest.raises(ValueError, match="needs 2 CV"):
        epoch_bias_kbt_fn(epochs)(0, np.zeros((4, 1)))


def test_adiabaticity_report_handles_six_cv_rows(tmp_path: Path) -> None:
    """``adiabaticity_report`` feeds the same fn, so it must survive too."""
    for index in range(2):
        write_bias_epoch_snapshot(
            _bias_2d_with_kernels(((0.1 * index, 0.0),)),
            tmp_path,
            epoch_index=index,
            mc_step=100 * index,
        )
    epochs = discover_bias_epochs(tmp_path)
    assert len(epochs) == 2

    rows = [
        ReplicaCVSample(
            replica_idx=0,
            mc_step=step,
            cv=(0.1, 0.2, 9.0, 0.5, 1.0, 0.3),
            explore_bias_kbt=0.0,
        )
        for step in (0, 50, 100, 150)
    ]
    report = adiabaticity_report(rows, epochs)
    assert report["n_epochs"] == 2
    assert math.isfinite(report["delta_max"])


# --- assigning samples to epochs ------------------------------------------


def _rows(mc_steps: tuple[int, ...]) -> list[ReplicaCVSample]:
    return [
        ReplicaCVSample(replica_idx=0, mc_step=step, cv=(0.0,), explore_bias_kbt=0.0)
        for step in mc_steps
    ]


def test_a_sample_gets_the_most_recent_earlier_snapshot() -> None:
    epochs = [
        BiasEpoch(index=0, mc_step=0, path=Path("a")),
        BiasEpoch(index=1, mc_step=100, path=Path("b")),
        BiasEpoch(index=2, mc_step=200, path=Path("c")),
    ]
    assigned = assign_sample_epochs(_rows((0, 50, 100, 150, 999)), epochs)
    np.testing.assert_array_equal(assigned, [0, 0, 1, 1, 2])


def test_samples_before_the_first_snapshot_take_the_earliest() -> None:
    epochs = [BiasEpoch(index=0, mc_step=500, path=Path("a"))]
    np.testing.assert_array_equal(assign_sample_epochs(_rows((1, 2)), epochs), [0, 0])


def test_no_epochs_means_a_single_implicit_epoch() -> None:
    np.testing.assert_array_equal(assign_sample_epochs(_rows((1, 7)), []), [0, 0])


# --- autocorrelation ------------------------------------------------------


def test_white_noise_has_unit_autocorrelation_time() -> None:
    series = np.random.default_rng(0).normal(size=8000)
    assert integrated_autocorrelation_time(series) == pytest.approx(1.0, abs=0.4)


def test_a_slow_random_walk_has_a_long_autocorrelation_time() -> None:
    rng = np.random.default_rng(1)
    noise = rng.normal(size=8000)
    series = np.zeros_like(noise)
    for i in range(1, series.size):
        series[i] = 0.95 * series[i - 1] + noise[i]
    # tau_int -> (1 + rho) / (1 - rho) = 39 for an AR(1) process.
    assert integrated_autocorrelation_time(series) > 10.0


def test_a_constant_series_has_no_meaningful_timescale() -> None:
    assert integrated_autocorrelation_time(np.ones(50)) == pytest.approx(1.0)


def test_too_short_a_series_is_not_extrapolated() -> None:
    assert math.isnan(integrated_autocorrelation_time(np.array([1.0, 2.0])))


# --- adiabaticity ---------------------------------------------------------


def _drifting_epochs(tmp_path: Path, shifts: tuple[float, ...]) -> list[BiasEpoch]:
    for index, shift in enumerate(shifts):
        write_bias_epoch_snapshot(
            _bias_with_kernels((shift,)),
            tmp_path,
            epoch_index=index,
            mc_step=100 * index,
        )
    return discover_bias_epochs(tmp_path)


def _rows_with_cv(values: np.ndarray) -> list[ReplicaCVSample]:
    return [
        ReplicaCVSample(
            replica_idx=0, mc_step=step, cv=(float(v),), explore_bias_kbt=0.0,
        )
        for step, v in enumerate(values)
    ]


def _fast_sampler(n: int = 300, seed: int = 2) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=n)


def _slow_sampler(n: int = 300, seed: int = 3, rho: float = 0.995) -> np.ndarray:
    """AR(1) with ``tau_int = (1 + rho) / (1 - rho)``, here about 400 steps."""
    noise = np.random.default_rng(seed).normal(size=n)
    series = np.zeros(n)
    for i in range(1, n):
        series[i] = rho * series[i - 1] + noise[i]
    return series


def test_a_barely_moving_bias_is_adiabatic(tmp_path: Path) -> None:
    epochs = _drifting_epochs(tmp_path, (0.0, 0.0005, 0.001))
    report = adiabaticity_report(_rows_with_cv(_fast_sampler()), epochs)
    assert report["adiabatic_ok"] is True
    assert report["epsilon_max"] < report["threshold"]


def test_a_lurching_bias_outruns_a_slow_sampler(tmp_path: Path) -> None:
    epochs = _drifting_epochs(tmp_path, (0.0, 1.5, -1.5))
    report = adiabaticity_report(_rows_with_cv(_slow_sampler()), epochs)
    assert report["adiabatic_ok"] is False
    assert report["delta_max"] > 0.0


def test_the_same_lurching_bias_is_fine_for_a_fast_sampler(tmp_path: Path) -> None:
    """Adiabaticity is a ratio of timescales, not a property of the bias.

    Identical bias drift to the test above; only the sampler changed.
    """
    epochs = _drifting_epochs(tmp_path, (0.0, 1.5, -1.5))
    report = adiabaticity_report(_rows_with_cv(_fast_sampler()), epochs)
    assert report["adiabatic_ok"] is True
    assert report["delta_max"] > 0.0


def test_a_slow_sampler_alone_does_not_trip_the_flag(tmp_path: Path) -> None:
    """The mirror image: no drift to lag behind, however slow the sampler."""
    epochs = _drifting_epochs(tmp_path, (0.0, 0.0, 0.0))
    report = adiabaticity_report(_rows_with_cv(_slow_sampler()), epochs)
    assert report["adiabatic_ok"] is True
    assert report["delta_max"] == pytest.approx(0.0, abs=1e-12)


def test_report_carries_the_per_epoch_drift(tmp_path: Path) -> None:
    epochs = _drifting_epochs(tmp_path, (0.0, 0.5, 1.0))
    rows = [
        ReplicaCVSample(replica_idx=0, mc_step=s, cv=(0.1 * s,), explore_bias_kbt=0.0)
        for s in range(30)
    ]
    report = adiabaticity_report(rows, epochs)
    assert len(report["delta_kbt"]) == len(epochs) - 1
    assert report["n_epochs"] == len(epochs)
    assert report["tau_int"] > 0.0


def test_a_single_epoch_is_trivially_adiabatic(tmp_path: Path) -> None:
    """Freeze-then-static needs no drift check: there is no drift."""
    epochs = _drifting_epochs(tmp_path, (0.0,))
    rows = _rows(tuple(range(10)))
    report = adiabaticity_report(rows, epochs)
    assert report["adiabatic_ok"] is True
    assert report["delta_kbt"] == []
    assert report["delta_max"] == 0.0

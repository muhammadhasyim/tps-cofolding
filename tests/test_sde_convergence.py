"""Tests for the SDE step-count convergence gate.

The gate's whole job is a judgement call -- "did the FES stop moving?" -- so the
tests that matter most are the ones that check the judgement against cases where
the answer is known by construction. Samples are drawn from analytic
distributions and the verdict is required to say "converged" when two draws come
from the *same* law and "not converged" when one comes from a visibly different
one. The remaining tests pin the pieces that judgement rests on: that the FES is
the analytic one, that an unvisited bin is ``inf`` rather than a silent ``nan``,
that the bootstrap error carries the Poisson scale and shrinks as
``1/sqrt(N)``, and that a degenerate weight set is reported instead of being
allowed to pass by having no resolving power.
"""

from __future__ import annotations

import json
from pathlib import Path

import check_sde_convergence as cli
import numpy as np
import pytest
import yaml
from scipy.special import erfinv

from tps_cofolding.evaluation.fes_histogram import compute_fes_1d
from tps_cofolding.evaluation.tps.sde_convergence import (
    DEFAULT_N_BOOTSTRAP,
    FAMILY_WISE_ALPHA,
    MIN_BIN_EFFECTIVE_COUNT,
    MIN_COMPARED_BINS,
    FesGrid,
    StepCell,
    assess_step_counts,
    bootstrap_fes_stderr,
    effective_sample_size,
    fes_convergence_verdict,
    weighted_fes_1d,
    z_critical_bonferroni,
)

SEED = 20260911

# Two sample sizes, so the "same distribution" case is also a test that the
# verdict is not fooled by the two curves having different error bars.
N_SMALL = 20_000
N_LARGE = 60_000

# 8 kT wide at 0.125 kT per bin: wide enough that the Gaussian's tails fall
# outside, which is what exercises the empty-bin handling.
GAUSSIAN_GRID = FesGrid(grid_min=-4.0, grid_max=4.0, n_bins=64)

# Bins this well populated carry a sampling error of kT/sqrt(2000) = 0.022 kT,
# two orders below the shape checks' tolerance, so a failure there is a real
# disagreement with the analytic curve and not thin-tail noise.
RICH_BIN_COUNT = 2000.0

# Replicates for the tests. Fewer than DEFAULT_N_BOOTSTRAP to keep the suite
# quick; the standard deviation over 200 replicates knows itself to 5%, which is
# inside every tolerance asserted below.
TEST_N_BOOT = 200


def _gaussian(n: int, *, seed: int, mean: float = 0.0, sigma: float = 1.0) -> np.ndarray:
    """``n`` draws from ``N(mean, sigma^2)``, whose FES is ``(x - mean)^2 / 2 sigma^2``."""
    return np.random.default_rng(seed).normal(mean, sigma, size=n)


def _double_well(n: int, *, seed: int) -> np.ndarray:
    """Equal mixture of ``N(-1.5, 0.5^2)`` and ``N(+1.5, 0.5^2)``.

    A two-basin density with a barrier between them, i.e. the shape the gate
    actually meets, and one whose FES is known in closed form.
    """
    rng = np.random.default_rng(seed)
    basin = rng.integers(0, 2, size=n)
    centres = np.where(basin == 0, -1.5, 1.5)
    return centres + rng.normal(0.0, 0.5, size=n)


def _stderr(
    values: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    grid: FesGrid = GAUSSIAN_GRID,
    seed: int = SEED,
) -> np.ndarray:
    """Bootstrap error at the suite's replicate count."""
    return bootstrap_fes_stderr(
        values, weights, grid=grid, n_boot=TEST_N_BOOT, seed=seed,
    )


def _verdict(
    coarse_values: np.ndarray,
    fine_values: np.ndarray,
    *,
    coarse_weights: np.ndarray | None = None,
    fine_weights: np.ndarray | None = None,
    grid: FesGrid = GAUSSIAN_GRID,
):
    """FES both sample sets, bootstrap both, and return the verdict."""
    coarse = weighted_fes_1d(coarse_values, coarse_weights, grid=grid)
    fine = weighted_fes_1d(fine_values, fine_weights, grid=grid)
    return fes_convergence_verdict(
        coarse,
        fine,
        stderr_coarse=_stderr(coarse_values, coarse_weights, grid=grid),
        stderr_fine=_stderr(fine_values, fine_weights, grid=grid),
    )


def _write_cell(
    report_dir: Path,
    n_steps: int,
    values: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    grid: FesGrid = GAUSSIAN_GRID,
    kbt: float = 1.0,
    reweight_cv: str = "test_cv",
) -> Path:
    """Write one step count's cell file in the layout ``report`` mode reads."""
    cell_dir = report_dir / f"steps_{n_steps}"
    cell_dir.mkdir(parents=True, exist_ok=True)
    path = cell_dir / cli.CV_SAMPLES_NAME
    w = np.ones(values.size) if weights is None else np.asarray(weights)
    path.write_text(
        json.dumps(
            {
                "n_sde_steps": n_steps,
                "reweight_cv": reweight_cv,
                "kbt": kbt,
                "grid": {
                    "grid_min": grid.grid_min,
                    "grid_max": grid.grid_max,
                    "n_bins": grid.n_bins,
                },
                "values": values.tolist(),
                "weights": w.tolist(),
            },
        ),
        encoding="utf-8",
    )
    return path


# --------------------------------------------------------------------------
# The weighted FES estimator
# --------------------------------------------------------------------------


def test_the_fes_recovers_the_analytic_gaussian_shape() -> None:
    """``F(x) = x^2/2`` for standard normal samples, up to the offset."""
    fes = weighted_fes_1d(_gaussian(N_LARGE, seed=SEED), grid=GAUSSIAN_GRID)
    rich = fes.bin_effective_count >= RICH_BIN_COUNT
    assert rich.sum() >= 10

    centres = GAUSSIAN_GRID.centers[rich]
    analytic = 0.5 * centres**2
    residual = (fes.fes[rich] - analytic) - np.mean(fes.fes[rich] - analytic)
    # The histogram's own discretization bias is (dx^2/24) F'' = 6.5e-4 kT at
    # dx = 0.125, far below the 0.022 kT sampling error of a RICH_BIN_COUNT bin.
    assert np.max(np.abs(residual)) < 0.1


def test_importance_weights_recover_the_reweighted_target() -> None:
    """Exponentially tilting ``N(0,1)`` by ``e^{-x/2}`` must give ``N(-1/2, 1)``.

    ``e^{-x^2/2} e^{-x/2} propto e^{-(x + 1/2)^2 / 2}``, so the weighted FES has
    to be a parabola about ``-0.5``. This is the only test that the weights enter
    the estimator the right way round; an unweighted or inverted histogram
    centres the parabola somewhere else.
    """
    values = _gaussian(120_000, seed=SEED + 1)
    weights = np.exp(-0.5 * values)
    fes = weighted_fes_1d(values, weights, grid=GAUSSIAN_GRID)

    rich = fes.bin_effective_count >= RICH_BIN_COUNT
    assert rich.sum() >= 10
    centres = GAUSSIAN_GRID.centers[rich]
    analytic = 0.5 * (centres + 0.5) ** 2
    residual = (fes.fes[rich] - analytic) - np.mean(fes.fes[rich] - analytic)
    assert np.max(np.abs(residual)) < 0.1


def test_unvisited_bins_are_infinite_and_never_nan() -> None:
    """An empty bin has zero probability, so its free energy is ``+inf``.

    ``compute_fes_1d`` marks empty bins ``nan``, which would silently poison the
    masking and the min/max reductions the comparison runs. The conversion is the
    single most load-bearing adaptation this module makes to it.
    """
    # Occupies only the right half of the grid, leaving the left half empty.
    fes = weighted_fes_1d(_gaussian(5_000, seed=SEED, mean=2.5, sigma=0.3),
                          grid=GAUSSIAN_GRID)
    assert not np.isnan(fes.fes).any()
    assert np.isposinf(fes.fes[~fes.occupied]).all()
    assert np.isfinite(fes.fes[fes.occupied]).all()
    assert (~fes.occupied).sum() > 0
    # An unvisited bin is also not adequately populated, so it cannot be compared.
    assert not fes.adequately_populated()[~fes.occupied].any()


def test_the_offset_convention_only_shifts_the_curve() -> None:
    """A FES is defined up to a constant, so the two conventions must differ by one."""
    values = _gaussian(N_LARGE, seed=SEED)
    min_offset = weighted_fes_1d(values, grid=GAUSSIAN_GRID, offset="min")
    mean_offset = weighted_fes_1d(
        values, grid=GAUSSIAN_GRID, offset="weighted_mean",
    )

    assert np.isclose(min_offset.fes[min_offset.occupied].min(), 0.0)
    occupied = min_offset.occupied
    difference = min_offset.fes[occupied] - mean_offset.fes[occupied]
    assert np.allclose(difference, difference[0])
    # Not the same constant, or the test would pass for a broken implementation.
    assert abs(float(difference[0])) > 1e-6


def test_an_unknown_offset_convention_is_refused() -> None:
    with pytest.raises(ValueError, match="offset must be one of"):
        weighted_fes_1d(_gaussian(100, seed=SEED), grid=GAUSSIAN_GRID, offset="zero")


def test_the_curve_agrees_with_the_repo_fes_helper() -> None:
    """Pin the reuse: this module must not become a second FES implementation.

    ``compute_fes_1d`` is the repo's weighted-histogram estimator and is what
    computes the curve here, so the two must agree up to the additive offset this
    module re-applies. If they ever diverge, one of the two has drifted.
    """
    values = _gaussian(N_LARGE, seed=SEED)
    weights = np.exp(-0.3 * values)
    mine = weighted_fes_1d(values, weights, grid=GAUSSIAN_GRID)
    _, theirs = compute_fes_1d(
        values,
        weights,
        n_bins=GAUSSIAN_GRID.n_bins,
        kbt=1.0,
        value_min=GAUSSIAN_GRID.grid_min,
        value_max=GAUSSIAN_GRID.grid_max,
    )
    shared = mine.occupied & np.isfinite(theirs)
    difference = mine.fes[shared] - theirs[shared]
    assert np.allclose(difference, difference[0], atol=1e-12)


def test_a_negative_weight_is_refused() -> None:
    """A negative importance weight is a bug upstream, not a small probability."""
    values = _gaussian(100, seed=SEED)
    weights = np.ones(100)
    weights[7] = -1.0
    with pytest.raises(ValueError, match="non-negative"):
        weighted_fes_1d(values, weights, grid=GAUSSIAN_GRID)


def test_a_weight_length_mismatch_is_refused() -> None:
    with pytest.raises(ValueError, match="99 entries but there are 100"):
        weighted_fes_1d(
            _gaussian(100, seed=SEED), np.ones(99), grid=GAUSSIAN_GRID,
        )


def test_samples_entirely_outside_the_grid_are_reported() -> None:
    """A grid that misses the CV means the YAML and the run disagree; say so."""
    with pytest.raises(ValueError, match="no samples carry weight inside the grid"):
        weighted_fes_1d(
            _gaussian(1_000, seed=SEED, mean=50.0), grid=GAUSSIAN_GRID,
        )


def test_out_of_grid_samples_are_counted_not_clipped() -> None:
    """Samples past the edge must not pile up in the edge bin."""
    values = np.concatenate([_gaussian(5_000, seed=SEED), np.full(500, 9.0)])
    fes = weighted_fes_1d(values, grid=GAUSSIAN_GRID)
    assert fes.n_samples == 5_500
    assert fes.n_in_grid < 5_500
    assert float(fes.bin_weight.sum()) == pytest.approx(float(fes.n_in_grid))


# --------------------------------------------------------------------------
# Effective sample size
# --------------------------------------------------------------------------


def test_ess_is_n_for_uniform_weights() -> None:
    assert effective_sample_size(np.ones(512)) == pytest.approx(512.0)
    # Any common factor cancels, which is what lets self-normalized OPES
    # weights be passed unnormalized.
    assert effective_sample_size(np.full(512, 3.7)) == pytest.approx(512.0)


def test_ess_is_one_for_a_single_dominant_weight() -> None:
    """One weight carrying all the mass behaves like one sample."""
    weights = np.full(512, 1e-6)
    weights[0] = 1.0
    # Exactly 1.00102 for these numbers; the remaining 511 tiny weights carry a
    # little real mass, so the answer is just above one rather than exactly one.
    assert effective_sample_size(weights) == pytest.approx(1.0, abs=2e-3)


def test_all_zero_weights_are_refused() -> None:
    """No ESS exists, and substituting one would hide a broken reweighting."""
    with pytest.raises(ValueError, match="every importance weight is zero"):
        effective_sample_size(np.zeros(64))


def test_empty_weights_are_refused() -> None:
    with pytest.raises(ValueError, match="no importance weights"):
        effective_sample_size(np.array([]))


def test_a_bins_effective_count_is_its_raw_count_when_unweighted() -> None:
    """The per-bin Kish count must reduce to the textbook count, or the population
    floor of MIN_BIN_EFFECTIVE_COUNT does not mean what its docstring claims."""
    values = _gaussian(N_SMALL, seed=SEED)
    fes = weighted_fes_1d(values, grid=GAUSSIAN_GRID)
    raw, _ = np.histogram(values, bins=GAUSSIAN_GRID.edges)
    assert np.allclose(fes.bin_effective_count, raw.astype(float))


# --------------------------------------------------------------------------
# The bootstrap error
# --------------------------------------------------------------------------


def test_the_bootstrap_error_shrinks_as_one_over_sqrt_n() -> None:
    """Quadrupling the samples must halve the error bar."""
    small = _gaussian(N_SMALL, seed=SEED)
    large = _gaussian(4 * N_SMALL, seed=SEED + 1)
    stderr_small = _stderr(small)
    stderr_large = _stderr(large)

    fes_small = weighted_fes_1d(small, grid=GAUSSIAN_GRID)
    rich = fes_small.bin_effective_count >= 200.0
    ratio = float(np.median(stderr_small[rich] / stderr_large[rich]))
    assert ratio == pytest.approx(2.0, rel=0.1)


def test_the_bootstrap_error_tracks_the_analytic_poisson_scale() -> None:
    """For unweighted samples the error of ``-ln(m/N)`` is ``1/sqrt(m)``.

    A bin holding ``m`` of ``N`` samples has ``sd(m) = sqrt(m)`` to leading order,
    so ``sd(F) = kT sd(m)/m = kT/sqrt(m)``. This is the test that the bootstrap
    measures the right thing and not merely something that shrinks; it is checked
    only on well-populated bins, because the delta-method step above is itself an
    expansion in ``1/sqrt(m)``.
    """
    values = _gaussian(N_LARGE, seed=SEED)
    fes = weighted_fes_1d(values, grid=GAUSSIAN_GRID)
    stderr = _stderr(values)

    rich = fes.bin_effective_count >= 1_000.0
    assert rich.sum() >= 8
    analytic = 1.0 / np.sqrt(fes.bin_effective_count[rich])
    # 15%: the bootstrap's own replicate noise is 5% at TEST_N_BOOT, and the
    # fitted offset removes a little variance that the per-bin Poisson formula
    # still contains, which biases the ratio slightly below one.
    assert float(np.median(stderr[rich] / analytic)) == pytest.approx(1.0, rel=0.15)


def test_the_bootstrap_is_reproducible_under_a_fixed_seed() -> None:
    """A gate input that changes between two runs of the same analysis is unusable."""
    values = _gaussian(N_SMALL, seed=SEED)
    first = _stderr(values, seed=7)
    second = _stderr(values, seed=7)
    assert np.array_equal(first, second)
    # And the seed actually does something.
    assert not np.array_equal(first, _stderr(values, seed=8))


def test_the_bootstrap_needs_at_least_two_replicates() -> None:
    with pytest.raises(ValueError, match="n_boot must be at least 2"):
        bootstrap_fes_stderr(
            _gaussian(1_000, seed=SEED), grid=GAUSSIAN_GRID, n_boot=1, seed=SEED,
        )


def test_the_bootstrap_error_is_infinite_where_it_is_not_estimable() -> None:
    """An unvisited bin gets ``inf``, not a small number that would let it pass."""
    values = _gaussian(5_000, seed=SEED, mean=2.5, sigma=0.3)
    stderr = _stderr(values)
    fes = weighted_fes_1d(values, grid=GAUSSIAN_GRID)
    assert np.isposinf(stderr[~fes.occupied]).all()
    assert not np.isnan(stderr).any()


def test_a_degenerate_weight_set_is_reported_rather_than_silently_passed() -> None:
    """Heavy-tailed weights are the real OPES failure mode, and must not pass.

    ``w = e^{beta V}`` with ``sd(beta V) = 6`` puts essentially all the mass on a
    handful of samples. Such a curve agrees with *anything*, because it resolves
    nothing, so a gate that only asked "is the deviation small?" would wave it
    through. The comparable bin set has to collapse and the ESS has to reach the
    verdict, which is what this checks.
    """
    rng = np.random.default_rng(SEED)
    values = rng.normal(0.0, 1.0, size=N_SMALL)
    weights = np.exp(rng.normal(0.0, 6.0, size=N_SMALL))
    fes = weighted_fes_1d(values, weights, grid=GAUSSIAN_GRID)

    # 20 000 samples worth an effective 3.7 of them.
    assert fes.ess_fraction < 1e-3
    # The same samples unweighted populate 50 bins; the weights leave too few to
    # carry a verdict at all.
    unweighted = weighted_fes_1d(values, grid=GAUSSIAN_GRID)
    assert int(unweighted.adequately_populated().sum()) > 40
    assert int(fes.adequately_populated().sum()) < MIN_COMPARED_BINS

    verdict = _verdict(
        values, _gaussian(N_LARGE, seed=SEED + 1), coarse_weights=weights,
    )
    assert not verdict.converged
    assert "no resolving power" in verdict.reason
    assert verdict.ess_fraction_coarse < 1e-3


def test_no_bin_above_the_floor_leaves_the_bootstrap_with_no_anchor() -> None:
    """Every bin below the population floor must raise, naming the ESS.

    Constructed rather than sampled: five samples in every bin exactly, so no bin
    can reach the floor of ten by luck of the seed. The bootstrap offset has to be
    anchored on *some* believable bin set, and when there is none the right answer
    is to say so rather than to anchor on noise.
    """
    values = np.repeat(GAUSSIAN_GRID.centers, 5)
    fes = weighted_fes_1d(values, grid=GAUSSIAN_GRID)
    assert fes.bin_effective_count.max() == pytest.approx(5.0)
    assert not fes.adequately_populated().any()

    with pytest.raises(ValueError, match="ESS"):
        bootstrap_fes_stderr(
            values, grid=GAUSSIAN_GRID, n_boot=TEST_N_BOOT, seed=SEED,
        )


# --------------------------------------------------------------------------
# The critical value
# --------------------------------------------------------------------------


def test_the_critical_value_is_the_bonferroni_normal_quantile() -> None:
    """Cross-check the quantile against the erf identity, not against itself.

    The two-sided normal quantile at per-bin level ``alpha/n`` is
    ``sqrt(2) erfinv(1 - alpha/n)``. Computing it through ``erfinv`` rather than
    through the same ``norm.isf`` the module calls makes this an independent
    check on the correction, including the factor of two for two-sidedness --
    which is the easiest thing to get wrong here and would silently halve the
    threshold.
    """
    assert z_critical_bonferroni(1, 0.05) == pytest.approx(1.959963985, rel=1e-9)
    for n_bins in (1, 2, 10, 60, 100):
        expected = np.sqrt(2.0) * erfinv(1.0 - 0.05 / n_bins)
        assert z_critical_bonferroni(n_bins, 0.05) == pytest.approx(
            float(expected), rel=1e-9,
        )
    # Monotone in the bin count: more chances to look discrepant, higher bar.
    counts = [1, 2, 10, 60, 100]
    values = [z_critical_bonferroni(c) for c in counts]
    assert values == sorted(values)


def test_the_critical_value_refuses_a_nonsense_level() -> None:
    with pytest.raises(ValueError, match="alpha must lie in"):
        z_critical_bonferroni(10, 1.5)
    with pytest.raises(ValueError, match="n_tests must be at least 1"):
        z_critical_bonferroni(0)


# --------------------------------------------------------------------------
# The verdict, against distributions whose answer is known
# --------------------------------------------------------------------------


def test_two_draws_from_one_distribution_are_called_converged() -> None:
    """The headline calibration test: same law, different sample sizes and seeds.

    If this fails the gate rejects a converged integrator, which is the expensive
    kind of error -- it would send the campaign off to raise step counts that were
    already fine.
    """
    verdict = _verdict(
        _gaussian(N_SMALL, seed=SEED),
        _gaussian(N_LARGE, seed=SEED + 1),
    )
    assert verdict.converged, verdict.reason
    assert verdict.n_bins_compared >= MIN_COMPARED_BINS
    assert verdict.max_z <= verdict.z_critical
    # The test had power: it could have caught a deviation well under 1 kT.
    assert verdict.detectable_deviation < 1.0


def test_a_visibly_shifted_distribution_is_called_not_converged() -> None:
    """A 0.3-sigma shift moves the FES by ~0.3 kT at the shoulders, which is far
    above the ~0.02 kT error bar at these sample sizes and must be caught."""
    verdict = _verdict(
        _gaussian(N_LARGE, seed=SEED),
        _gaussian(N_LARGE, seed=SEED + 1, mean=0.3),
    )
    assert not verdict.converged
    assert verdict.max_z > verdict.z_critical
    assert "above the Bonferroni bound" in verdict.reason


def test_a_wider_distribution_is_called_not_converged() -> None:
    """A pure width change leaves the mean alone, so this catches a comparison
    that only looks at a summary statistic rather than at every bin."""
    verdict = _verdict(
        _gaussian(N_LARGE, seed=SEED),
        _gaussian(N_LARGE, seed=SEED + 1, sigma=1.15),
    )
    assert not verdict.converged


def test_a_constant_shift_between_two_curves_does_not_fail_the_gate() -> None:
    """A free energy is defined up to a constant, so adding one must change nothing.

    This is what makes the fitted offset load-bearing: without it the gate would
    fail every pair of runs that happened to normalize differently.
    """
    coarse_values = _gaussian(N_SMALL, seed=SEED)
    fine_values = _gaussian(N_LARGE, seed=SEED + 1)
    coarse = weighted_fes_1d(coarse_values, grid=GAUSSIAN_GRID)
    fine = weighted_fes_1d(fine_values, grid=GAUSSIAN_GRID)
    stderr_coarse = _stderr(coarse_values)
    stderr_fine = _stderr(fine_values)

    baseline = fes_convergence_verdict(
        coarse, fine, stderr_coarse=stderr_coarse, stderr_fine=stderr_fine,
    )
    shifted = fes_convergence_verdict(
        weighted_fes_1d(coarse_values, grid=GAUSSIAN_GRID, offset="weighted_mean"),
        fine,
        stderr_coarse=stderr_coarse,
        stderr_fine=stderr_fine,
    )
    assert shifted.converged == baseline.converged
    assert shifted.max_z == pytest.approx(baseline.max_z, rel=1e-9)
    assert shifted.max_abs_deviation == pytest.approx(
        baseline.max_abs_deviation, rel=1e-9,
    )
    # The fitted constant is the only thing that moved.
    assert shifted.offset_shift != pytest.approx(baseline.offset_shift)


def test_a_double_well_with_a_reweighted_basin_is_called_not_converged() -> None:
    """Deepening one basin by 0.4 kT changes the barrier the campaign reports.

    A step-count change that shifts the relative depth of two basins is exactly
    the failure this gate exists to catch, and it is not detectable from the
    barrier position or the mean of the CV. The null draw from the same double
    well is checked in the same test so a "not converged" cannot come from the
    double well itself being hard to sample.
    """
    grid = FesGrid(grid_min=-4.0, grid_max=4.0, n_bins=48)
    reference = _double_well(N_LARGE, seed=SEED)
    null = _double_well(N_LARGE, seed=SEED + 1)
    assert _verdict(reference, null, grid=grid).converged

    perturbed = _double_well(N_LARGE, seed=SEED + 2)
    # exp(+0.4) on the right basin only: a relative depth change, no shift.
    weights = np.where(perturbed > 0.0, np.exp(0.4), 1.0)
    verdict = _verdict(
        reference, perturbed, fine_weights=weights, grid=grid,
    )
    assert not verdict.converged
    assert verdict.max_abs_deviation > 0.2


def test_only_bins_populated_in_both_curves_are_compared() -> None:
    """A bin one run never visited carries no information about the difference."""
    left = _gaussian(N_LARGE, seed=SEED, mean=-1.0, sigma=0.4)
    right = _gaussian(N_LARGE, seed=SEED + 1, mean=1.0, sigma=0.4)
    coarse = weighted_fes_1d(left, grid=GAUSSIAN_GRID)
    fine = weighted_fes_1d(right, grid=GAUSSIAN_GRID)
    shared = coarse.adequately_populated() & fine.adequately_populated()

    verdict = fes_convergence_verdict(
        coarse, fine, stderr_coarse=_stderr(left), stderr_fine=_stderr(right),
    )
    assert verdict.n_bins_compared <= int(shared.sum())
    assert verdict.n_bins_compared < int(coarse.adequately_populated().sum())


def test_too_few_shared_bins_is_reported_rather_than_passed() -> None:
    """Two curves with no overlap must fail loudly, not agree vacuously.

    With no bin populated in both, there is nothing to compare, and a comparison
    with nothing to compare is the archetypal silent pass.
    """
    left = _gaussian(N_SMALL, seed=SEED, mean=-3.0, sigma=0.1)
    right = _gaussian(N_SMALL, seed=SEED + 1, mean=3.0, sigma=0.1)
    coarse = weighted_fes_1d(left, grid=GAUSSIAN_GRID)
    fine = weighted_fes_1d(right, grid=GAUSSIAN_GRID)
    assert not (coarse.adequately_populated() & fine.adequately_populated()).any()

    verdict = fes_convergence_verdict(
        coarse, fine, stderr_coarse=_stderr(left), stderr_fine=_stderr(right),
    )
    assert not verdict.converged
    assert verdict.n_bins_compared < MIN_COMPARED_BINS
    assert "no resolving power" in verdict.reason
    assert np.isnan(verdict.max_z)
    # The ESS is reported so the reader can tell "too short" from "no overlap".
    assert "ESS" in verdict.reason


def test_curves_on_different_grids_are_refused() -> None:
    """A bin-by-bin comparison across different binnings is meaningless."""
    values = _gaussian(N_SMALL, seed=SEED)
    coarse = weighted_fes_1d(values, grid=GAUSSIAN_GRID)
    fine = weighted_fes_1d(
        values, grid=FesGrid(grid_min=-4.0, grid_max=4.0, n_bins=32),
    )
    with pytest.raises(ValueError, match="same bin grid"):
        fes_convergence_verdict(
            coarse,
            fine,
            stderr_coarse=np.ones(GAUSSIAN_GRID.n_bins),
            stderr_fine=np.ones(32),
        )


def test_curves_at_different_temperatures_are_refused() -> None:
    """kT sets the energy unit; mixing two makes the deviation unitless nonsense."""
    values = _gaussian(N_SMALL, seed=SEED)
    with pytest.raises(ValueError, match="same kt"):
        fes_convergence_verdict(
            weighted_fes_1d(values, grid=GAUSSIAN_GRID, kt=1.0),
            weighted_fes_1d(values, grid=GAUSSIAN_GRID, kt=2.5),
            stderr_coarse=np.ones(GAUSSIAN_GRID.n_bins),
            stderr_fine=np.ones(GAUSSIAN_GRID.n_bins),
        )


def test_a_mismatched_stderr_array_is_refused() -> None:
    values = _gaussian(N_SMALL, seed=SEED)
    fes = weighted_fes_1d(values, grid=GAUSSIAN_GRID)
    with pytest.raises(ValueError, match="stderr_coarse has 5 entries"):
        fes_convergence_verdict(
            fes,
            fes,
            stderr_coarse=np.ones(5),
            stderr_fine=np.ones(GAUSSIAN_GRID.n_bins),
        )


def test_the_population_floor_is_the_normal_approximation_rule() -> None:
    """Pin MIN_BIN_EFFECTIVE_COUNT to the rule its provenance comment claims.

    Cochran's expected-count rule puts the floor for a normal approximation to a
    cell count at 5; 10 is the stricter value in common use. If someone retunes
    this constant to make a run pass, this test says so.
    """
    assert MIN_BIN_EFFECTIVE_COUNT == 10.0
    assert FAMILY_WISE_ALPHA == 0.05
    assert DEFAULT_N_BOOTSTRAP >= 200

    values = _gaussian(N_SMALL, seed=SEED)
    fes = weighted_fes_1d(values, grid=GAUSSIAN_GRID)
    raw, _ = np.histogram(values, bins=GAUSSIAN_GRID.edges)
    assert np.array_equal(fes.adequately_populated(), raw >= 10)


# --------------------------------------------------------------------------
# The step-count ladder
# --------------------------------------------------------------------------


def test_the_assessment_compares_the_two_largest_step_counts() -> None:
    """A coarse cell that disagrees is expected; the gate turns on the top pair.

    The coarse cell here is deliberately drawn from a shifted distribution, so a
    gate that tested the wrong pair would come out "not converged".
    """
    cells = [
        StepCell(100, _gaussian(N_SMALL, seed=SEED, mean=0.5), np.ones(N_SMALL)),
        StepCell(200, _gaussian(N_SMALL, seed=SEED + 1), np.ones(N_SMALL)),
        StepCell(400, _gaussian(N_LARGE, seed=SEED + 2), np.ones(N_LARGE)),
    ]
    result = assess_step_counts(
        cells, grid=GAUSSIAN_GRID, n_boot=TEST_N_BOOT, seed=SEED,
    )
    assert result.step_counts == (100, 200, 400)
    assert (result.coarse_steps, result.fine_steps) == (200, 400)
    assert set(result.fes_by_step) == {100, 200, 400}
    assert result.verdict.converged, result.verdict.reason


def test_the_assessment_needs_two_step_counts() -> None:
    with pytest.raises(ValueError, match="two step counts"):
        assess_step_counts(
            [StepCell(200, _gaussian(100, seed=SEED), np.ones(100))],
            grid=GAUSSIAN_GRID,
            seed=SEED,
        )


def test_a_repeated_step_count_is_refused() -> None:
    """Two cells at one step count cannot bracket a limit."""
    values = _gaussian(1_000, seed=SEED)
    with pytest.raises(ValueError, match="duplicate step count"):
        assess_step_counts(
            [
                StepCell(200, values, np.ones(1_000)),
                StepCell(200, values, np.ones(1_000)),
            ],
            grid=GAUSSIAN_GRID,
            seed=SEED,
        )


# --------------------------------------------------------------------------
# The grid
# --------------------------------------------------------------------------


def test_the_grid_comes_from_the_campaign_reweight_block() -> None:
    """The gate's curve must be the one the campaign reports, on the same bins."""
    grid = FesGrid.from_fes_cfg(
        {"grid_min": 0.0, "grid_max": 10.0, "n_bins": 100, "reweight_cv": "rmsd"},
    )
    assert (grid.grid_min, grid.grid_max, grid.n_bins) == (0.0, 10.0, 100)
    assert grid.bin_width == pytest.approx(0.1)
    assert grid.centers[0] == pytest.approx(0.05)
    assert grid.edges.size == 101


def test_a_missing_grid_key_is_refused() -> None:
    """A defaulted grid would silently compare the cells on a window nobody chose."""
    with pytest.raises(ValueError, match=r"\['n_bins'\]"):
        FesGrid.from_fes_cfg({"grid_min": 0.0, "grid_max": 10.0})


def test_a_degenerate_grid_is_refused() -> None:
    with pytest.raises(ValueError, match="grid_max must exceed grid_min"):
        FesGrid(grid_min=5.0, grid_max=5.0, n_bins=10)
    with pytest.raises(ValueError, match="n_bins must be at least 1"):
        FesGrid(grid_min=0.0, grid_max=1.0, n_bins=0)


# --------------------------------------------------------------------------
# Extraction from a run's CV dump, which needs neither a GPU nor a model
# --------------------------------------------------------------------------


def _write_cv_dump(
    run_dir: Path,
    *,
    stored_cv_names: tuple[str, ...] = ("rmsd_to_state1", "rmsd_to_state2"),
    n_replicas: int = 3,
    n_steps: int = 40,
) -> Path:
    """A minimal ``all_replicas_cv_dump.json`` in the study's own schema."""
    rng = np.random.default_rng(SEED)
    samples = []
    for replica_idx in range(n_replicas):
        for mc_step in range(n_steps):
            samples.append(
                {
                    "replica_idx": replica_idx,
                    "mc_step": mc_step,
                    "cv": [
                        float(rng.uniform(0.0, 10.0))
                        for _ in range(len(stored_cv_names))
                    ],
                    "explore_bias_kbt": float(rng.uniform(0.0, 1.0)),
                    "log_path_weight": float(rng.normal(0.0, 0.5)),
                    "replica_score_scale": 1.0 - 0.1 * replica_idx,
                    "tempering_mode": "score",
                },
            )
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / cli.CV_DUMP_NAME
    path.write_text(
        json.dumps(
            {
                "tempering_mode": "score",
                "stored_cv_names": list(stored_cv_names),
                "dump_cvs": list(stored_cv_names),
                "replica_ladder": [
                    {"replica_idx": i, "bias_scale": 1.0} for i in range(n_replicas)
                ],
                "samples": samples,
            },
        ),
        encoding="utf-8",
    )
    return path


def test_extraction_uses_the_per_group_pooling_policy(tmp_path: Path) -> None:
    """A ``per_group`` ladder must reweight as ``opes_r0``, not ``opes_global``.

    The CV dump records ``tempering_mode`` and ``replica_ladder`` but *not*
    ``bias_sharing``, so a reader that takes the policy from the dump alone lands
    on ``opes_global`` and hands every rung equal mass -- a wrong FES rather than
    a noisy one. This pins the policy to the campaign's own ``bias_sharing``.
    """
    run_dir = tmp_path / "run"
    _write_cv_dump(run_dir)
    values, weights, meta = cli.extract_cv_samples(
        run_dir,
        reweight_cv="rmsd_to_state1",
        burnin_fraction=0.1,
        bias_sharing="per_group",
    )
    assert meta["pooling_policy"] == "opes_r0"
    assert meta["cv_column"] == 0
    # opes_r0 keeps only the untempered rung, post burn-in: 40 steps, 10% cut.
    assert values.size == 36
    assert values.size == weights.size
    assert np.all(weights >= 0.0)

    # The same dump read as a global ladder keeps all three rungs, which is the
    # difference the bias_sharing argument is there to make.
    _, _, global_meta = cli.extract_cv_samples(
        run_dir,
        reweight_cv="rmsd_to_state1",
        burnin_fraction=0.1,
        bias_sharing="global",
    )
    assert global_meta["pooling_policy"] == "opes_global"
    assert global_meta["n_samples_reweighted"] == 108


def test_extraction_resolves_the_second_cv_column(tmp_path: Path) -> None:
    """The reweight CV need not be column 0."""
    run_dir = tmp_path / "run"
    _write_cv_dump(run_dir)
    _, _, meta = cli.extract_cv_samples(
        run_dir,
        reweight_cv="rmsd_to_state2",
        burnin_fraction=0.0,
        bias_sharing="per_group",
    )
    assert meta["cv_column"] == 1


def test_extraction_refuses_a_cv_that_was_not_dumped(tmp_path: Path) -> None:
    """No silent fall back to column 0, which would compare the wrong observable.

    ``oneopes._resolve_reweight_cv_index`` does fall back with a warning, which is
    defensible for a plot but would make this gate report a verdict about a CV
    nobody asked about.
    """
    run_dir = tmp_path / "run"
    _write_cv_dump(run_dir)
    with pytest.raises(ValueError, match="is not among the dumped CVs"):
        cli.extract_cv_samples(
            run_dir,
            reweight_cv="d_asp3n_gly7o",
            burnin_fraction=0.0,
            bias_sharing="per_group",
        )


def test_extraction_says_which_artifact_is_missing(tmp_path: Path) -> None:
    """The study swallows CV-dump failures, so the gate must fail loudly here."""
    with pytest.raises(FileNotFoundError, match=cli.CV_DUMP_NAME):
        cli.extract_cv_samples(
            tmp_path / "run",
            reweight_cv="rmsd_to_state1",
            burnin_fraction=0.0,
            bias_sharing="per_group",
        )


def test_the_cell_campaign_pins_both_step_count_keys(tmp_path: Path) -> None:
    """Patching only ``rollout.n_sde_steps`` would not change what Boltz integrates.

    ``_resolved_n_steps`` reads ``system.diffusion_steps``, and the Boltz
    stochastic-Heun kernel only rebuilds its schedule when the session has not
    already built one -- which it always has. Both keys therefore have to move
    together, and they have to agree, or the run records one count while
    integrating another.
    """
    campaign = {
        "system": {"diffusion_steps": 64, "boltz_yaml": "data/x.yaml"},
        "rollout": {"n_sde_steps": 64, "integrator": "stochastic_heun"},
        "bias": {"kbt": 2.49434},
        "study": {"fes": {"reweight_cv": "cv", "grid_min": 0.0, "grid_max": 1.0,
                          "n_bins": 10}},
    }
    destination = tmp_path / "campaign.yaml"
    cli._write_cell_campaign(campaign, n_sde_steps=128, destination=destination)

    patched = yaml.safe_load(destination.read_text(encoding="utf-8"))
    assert patched["system"]["diffusion_steps"] == 128
    assert patched["rollout"]["n_sde_steps"] == 128
    # Everything else survives, including the integrator the cell must keep.
    assert patched["rollout"]["integrator"] == "stochastic_heun"
    assert patched["bias"] == campaign["bias"]
    assert patched["study"] == campaign["study"]
    # The original is untouched, so the campaign on disk is never rewritten.
    assert campaign["system"]["diffusion_steps"] == 64


# --------------------------------------------------------------------------
# The report-mode CLI, which needs neither a GPU nor a model
# --------------------------------------------------------------------------


def test_report_mode_exits_zero_when_the_fes_has_stopped_moving(
    tmp_path: Path,
) -> None:
    _write_cell(tmp_path, 100, _gaussian(N_SMALL, seed=SEED, mean=0.5))
    _write_cell(tmp_path, 200, _gaussian(N_SMALL, seed=SEED + 1))
    _write_cell(tmp_path, 400, _gaussian(N_LARGE, seed=SEED + 2))
    report_json = tmp_path / "verdict.json"

    exit_code = cli.main(
        [
            "report",
            "--report-dir",
            str(tmp_path),
            "--report-json",
            str(report_json),
            "--n-boot",
            str(TEST_N_BOOT),
            "--seed",
            str(SEED),
        ],
    )
    assert exit_code == 0

    payload = json.loads(report_json.read_text(encoding="utf-8"))
    assert payload["step_counts"] == [100, 200, 400]
    assert payload["compared"] == [200, 400]
    assert payload["verdict"]["converged"] is True
    assert payload["reweight_cv"] == "test_cv"
    # The per-step-count curves are written out so the profiles can be plotted.
    assert set(payload["fes_by_step"]) == {"100", "200", "400"}


def test_report_mode_exits_nonzero_when_the_fes_is_still_moving(
    tmp_path: Path,
) -> None:
    """A gate that cannot fail is not a gate."""
    _write_cell(tmp_path, 200, _gaussian(N_LARGE, seed=SEED))
    _write_cell(tmp_path, 400, _gaussian(N_LARGE, seed=SEED + 1, mean=0.3))
    assert cli.main(
        [
            "report",
            "--report-dir",
            str(tmp_path),
            "--n-boot",
            str(TEST_N_BOOT),
            "--seed",
            str(SEED),
        ],
    ) == 1


def test_report_mode_refuses_cells_that_disagree_about_the_grid(
    tmp_path: Path,
) -> None:
    """Two cells binned differently are not comparable, and the gate must not try."""
    _write_cell(tmp_path, 200, _gaussian(N_SMALL, seed=SEED))
    _write_cell(
        tmp_path,
        400,
        _gaussian(N_SMALL, seed=SEED + 1),
        grid=FesGrid(grid_min=-4.0, grid_max=4.0, n_bins=32),
    )
    with pytest.raises(ValueError, match="disagree about the reweight-FES grid"):
        cli.main(["report", "--report-dir", str(tmp_path), "--seed", str(SEED)])


def test_report_mode_refuses_cells_that_disagree_about_the_cv(
    tmp_path: Path,
) -> None:
    """Comparing two different CVs bin by bin is meaningless."""
    _write_cell(tmp_path, 200, _gaussian(N_SMALL, seed=SEED), reweight_cv="rmsd")
    _write_cell(
        tmp_path, 400, _gaussian(N_SMALL, seed=SEED + 1), reweight_cv="d_asp3n_gly7o",
    )
    with pytest.raises(ValueError, match="disagree about the reweight CV"):
        cli.main(["report", "--report-dir", str(tmp_path), "--seed", str(SEED)])


def test_report_mode_says_what_is_missing_when_there_are_no_cells(
    tmp_path: Path,
) -> None:
    """No fallback, no empty-but-successful report: name the file that is absent."""
    with pytest.raises(FileNotFoundError, match=cli.CV_SAMPLES_NAME):
        cli.main(["report", "--report-dir", str(tmp_path), "--seed", str(SEED)])


def test_report_mode_carries_the_campaign_temperature_into_the_energy_unit(
    tmp_path: Path,
) -> None:
    """The cells record ``bias.kbt`` in kJ/mol, so the FES must come out in kJ/mol."""
    kbt = 2.4943398
    _write_cell(tmp_path, 200, _gaussian(N_SMALL, seed=SEED), kbt=kbt)
    _write_cell(tmp_path, 400, _gaussian(N_LARGE, seed=SEED + 1), kbt=kbt)
    report_json = tmp_path / "verdict.json"
    cli.main(
        [
            "report",
            "--report-dir",
            str(tmp_path),
            "--report-json",
            str(report_json),
            "--n-boot",
            str(TEST_N_BOOT),
            "--seed",
            str(SEED),
        ],
    )
    payload = json.loads(report_json.read_text(encoding="utf-8"))
    assert payload["kbt"] == pytest.approx(kbt)
    # Same samples as the kT=1 case, so every energy simply scales by kbt.
    assert payload["verdict"]["median_combined_stderr"] > 0.01 * kbt

"""Two-sample distributional agreement between the IID arm and a reference draw.

The tests that matter here are the ones that validate the *decision*, not the
plumbing: a shifted reference must be rejected, an identical one must not, and
the family-wise correction must actually suppress the false positive a
six-marginal comparison would otherwise produce roughly a quarter of the time.
"""

from __future__ import annotations

import numpy as np
import pytest

from tps_cofolding.evaluation.tps.iid_validation import (
    DEFAULT_ALPHA,
    compare_marginals,
    ks_critical_statistic,
    smallest_detectable_shift,
)

RNG_SEED = 20260911


def _normal(n: int, *, loc: float = 0.0, scale: float = 1.0, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(loc=loc, scale=scale, size=n)


def _stack(*columns: np.ndarray) -> np.ndarray:
    return np.column_stack(columns)


# --- the decision itself ------------------------------------------------------


def test_the_same_distribution_is_not_rejected() -> None:
    names = ("cv_a", "cv_b")
    arm = _stack(_normal(4000, seed=1), _normal(4000, seed=2))
    ref = _stack(_normal(4000, seed=3), _normal(4000, seed=4))

    verdict = compare_marginals(arm, ref, cv_names=names)

    assert verdict.agrees, verdict.failing_names
    assert verdict.failing_names == ()


def test_a_shifted_marginal_is_rejected_and_named() -> None:
    """The whole point: a subtly still-biased arm must not pass."""
    names = ("unbiased_cv", "shifted_cv")
    arm = _stack(_normal(4000, seed=1), _normal(4000, seed=2))
    ref = _stack(_normal(4000, seed=3), _normal(4000, loc=0.25, seed=4))

    verdict = compare_marginals(arm, ref, cv_names=names)

    assert not verdict.agrees
    assert verdict.failing_names == ("shifted_cv",)


def test_a_scale_difference_is_caught_not_only_a_shift() -> None:
    """A bias that widens the ensemble leaves the mean alone; KS still sees it."""
    arm = _stack(_normal(4000, scale=1.0, seed=1))
    ref = _stack(_normal(4000, scale=1.4, seed=2))

    verdict = compare_marginals(arm, ref, cv_names=("width",))

    assert not verdict.agrees
    assert verdict.failing_names == ("width",)


# --- family-wise error, which a six-CV comparison cannot ignore ---------------


def test_holm_suppresses_the_false_positive_of_many_marginals() -> None:
    """Six independent marginals at alpha=0.05 reject ~26% of the time uncorrected.

    Measured rather than argued. The corrected rate is itself a binomial estimate,
    so it is compared against alpha with a three-sigma Monte Carlo allowance --
    asserting a point estimate lands at or below alpha would make this flaky
    without making it stricter.
    """
    names = tuple(f"cv_{i}" for i in range(6))
    rng = np.random.default_rng(RNG_SEED)
    n_trials = 1000
    uncorrected = 0
    corrected = 0
    for _ in range(n_trials):
        arm = rng.normal(size=(400, 6))
        ref = rng.normal(size=(400, 6))
        verdict = compare_marginals(arm, ref, cv_names=names)
        if min(c.p_value for c in verdict.comparisons) < DEFAULT_ALPHA:
            uncorrected += 1
        if not verdict.agrees:
            corrected += 1

    tolerance = 3.0 * np.sqrt(DEFAULT_ALPHA * (1.0 - DEFAULT_ALPHA) / n_trials)
    assert uncorrected / n_trials > 2.0 * DEFAULT_ALPHA
    assert corrected / n_trials <= DEFAULT_ALPHA + tolerance
    assert corrected < uncorrected


def test_holm_still_rejects_a_marginal_that_is_clearly_wrong() -> None:
    """The correction must cost power against a real effect, not eliminate it."""
    names = tuple(f"cv_{i}" for i in range(6))
    rng = np.random.default_rng(RNG_SEED)
    arm = rng.normal(size=(4000, 6))
    ref = rng.normal(size=(4000, 6))
    ref[:, 3] += 0.3

    verdict = compare_marginals(arm, ref, cv_names=names)

    assert not verdict.agrees
    assert verdict.failing_names == ("cv_3",)


# --- power, so that "passed" is not vacuous ----------------------------------


def test_the_critical_statistic_matches_the_asymptotic_form() -> None:
    # D_crit = sqrt(-ln(alpha/2) / 2) * sqrt((n + m) / (n m)).
    n, m, alpha = 500, 800, 0.05
    expected = np.sqrt(-np.log(alpha / 2.0) / 2.0) * np.sqrt((n + m) / (n * m))
    assert ks_critical_statistic(n, m, alpha=alpha) == pytest.approx(expected)


def test_the_detectable_shift_shrinks_as_the_square_root_of_n() -> None:
    """Quadrupling both sample sizes roughly halves the detectable shift.

    Only roughly: the critical statistic scales exactly as ``1/sqrt(n)`` but the
    shift is ``2 sqrt(2) erfinv(D)``, and ``erfinv`` is linear only near zero. The
    0.2% residual at these sizes is that curvature, so the tolerance is loose on
    purpose rather than tightened until it passes.
    """
    small = smallest_detectable_shift(500, 500, alpha=0.05)
    large = smallest_detectable_shift(2000, 2000, alpha=0.05)
    assert large == pytest.approx(small / 2.0, rel=5.0e-3)
    assert large < small / 2.0, "curvature must make the larger sample stricter"


def test_the_verdict_reports_what_it_could_have_detected() -> None:
    """A non-significant p-value is not evidence of agreement on its own."""
    arm = _stack(_normal(600, seed=1))
    ref = _stack(_normal(900, seed=2))

    verdict = compare_marginals(arm, ref, cv_names=("cv",))
    only = verdict.comparisons[0]

    assert only.n_arm == 600
    assert only.n_reference == 900
    assert only.critical_statistic == pytest.approx(
        ks_critical_statistic(600, 900, alpha=DEFAULT_ALPHA),
    )
    assert 0.0 < only.critical_statistic < 1.0


def test_a_sample_too_small_to_detect_anything_is_refused() -> None:
    """Better to say the test has no power than to report a passing p-value."""
    arm = _stack(_normal(5, seed=1))
    ref = _stack(_normal(5, seed=2))
    with pytest.raises(ValueError, match="too few samples"):
        compare_marginals(arm, ref, cv_names=("cv",))


# --- input validation --------------------------------------------------------


def test_mismatched_column_count_is_rejected() -> None:
    arm = np.zeros((100, 2))
    ref = np.zeros((100, 3))
    with pytest.raises(ValueError, match="same number of CV columns"):
        compare_marginals(arm, ref, cv_names=("a", "b"))


def test_a_name_per_column_is_required() -> None:
    with pytest.raises(ValueError, match="one name per CV column"):
        compare_marginals(np.zeros((100, 2)), np.zeros((100, 2)), cv_names=("only",))


def test_non_finite_samples_are_refused_rather_than_dropped() -> None:
    """A NaN CV means a broken rollout; silently discarding it biases the test."""
    arm = _stack(_normal(200, seed=1))
    arm[7, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        compare_marginals(arm, _stack(_normal(200, seed=2)), cv_names=("cv",))


def test_one_dimensional_input_is_treated_as_a_single_cv() -> None:
    arm = _normal(500, seed=1)
    ref = _normal(500, seed=2)
    verdict = compare_marginals(arm, ref, cv_names=("cv",))
    assert len(verdict.comparisons) == 1
    assert verdict.agrees

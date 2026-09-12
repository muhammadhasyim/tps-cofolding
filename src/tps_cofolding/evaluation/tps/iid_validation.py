"""Two-sample tests that the unbiased arm really is unbiased.

The unbiased arm of the ablation matrix runs with ``bias.method: none`` and
regenerates every path from step 0, so successive rounds are meant to be
independent draws from the model. A smoke test cannot distinguish that from an
arm that is still subtly biased -- both produce samples and both write
artifacts. What distinguishes them is whether the per-CV marginals agree with an
independent reference draw, and that is a distributional question.

Three things make the naive version of that comparison misleading, and each is
handled explicitly here.

**Many marginals.** The Boltz cells dump six CVs. Six independent tests at
:data:`DEFAULT_ALPHA` reject a true null roughly a quarter of the time, so an
uncorrected per-CV threshold would fail correct arms far more often than its
nominal rate. Holm's step-down correction is applied across the marginals of one
comparison; it controls the family-wise rate without assuming the CVs are
independent, which they are not (``ligand_rmsd`` and ``rmsd_to_bound`` see much
the same motion).

**Power.** A large p-value is not evidence of agreement; it is the absence of
evidence against it. A comparison of 20 samples against 20 will pass almost
whatever the arm does. Every comparison therefore reports the critical KS
statistic at its own sample sizes, and :func:`smallest_detectable_shift` turns
that into the mean displacement of a unit-variance CV the test could have
resolved. Read the pass together with that number.

**Independence.** The KS test needs IID samples on both sides. That holds for
this arm only because each round regenerates all walkers from step 0: walkers
within a round do not share a trajectory and rounds do not chain. It would not
hold for a shooting chain, where consecutive rounds are correlated by
construction and the test would be anticonservative.

References
----------
Holm, S. (1979). A simple sequentially rejective multiple test procedure.
*Scandinavian Journal of Statistics* 6, 65-70.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import erfinv
from scipy.stats import ks_2samp

__all__ = [
    "DEFAULT_ALPHA",
    "MIN_SAMPLES_PER_ARM",
    "DistributionalVerdict",
    "MarginalComparison",
    "compare_marginals",
    "holm_rejections",
    "ks_critical_statistic",
    "smallest_detectable_shift",
]

#: Family-wise significance level for one arm-versus-reference comparison. 0.05
#: is the conventional choice and is stated rather than tuned: picking alpha
#: after seeing the p-values would make the test meaningless.
DEFAULT_ALPHA = 0.05

#: Fewest samples per side. At the KS critical statistic for n = m = 30 the test
#: can only resolve a shift of roughly 0.35 standard deviations, so anything
#: smaller cannot support a claim of agreement and is refused instead of passed.
MIN_SAMPLES_PER_ARM = 30


@dataclass(frozen=True)
class MarginalComparison:
    """One CV marginal, arm against reference.

    Parameters
    ----------
    name
        CV name, as it appears in ``study.fes.dump_cvs``.
    n_arm, n_reference
        Sample counts on each side (dimensionless).
    statistic
        Two-sample Kolmogorov-Smirnov statistic, the supremum absolute
        difference of the two empirical CDFs (dimensionless, in [0, 1]).
    p_value
        Probability of a statistic at least this large under the null that both
        samples come from one distribution.
    critical_statistic
        Statistic that would have been significant at the family-wise alpha for
        these sample sizes. Smaller means more power.
    """

    name: str
    n_arm: int
    n_reference: int
    statistic: float
    p_value: float
    critical_statistic: float

    @property
    def detectable_shift(self) -> float:
        """Mean shift of a unit-variance CV this comparison could have resolved."""
        return smallest_detectable_shift(self.n_arm, self.n_reference)


@dataclass(frozen=True)
class DistributionalVerdict:
    """Outcome of comparing every marginal of one arm against one reference.

    Parameters
    ----------
    comparisons
        Per-CV results, in the order the CV names were given.
    alpha
        Family-wise significance level applied across ``comparisons``.
    rejected
        Per-comparison rejection flags after the Holm correction, aligned with
        ``comparisons``.
    """

    comparisons: tuple[MarginalComparison, ...]
    alpha: float
    rejected: tuple[bool, ...]

    @property
    def agrees(self) -> bool:
        """True when no marginal was rejected at the family-wise level."""
        return not any(self.rejected)

    @property
    def failing_names(self) -> tuple[str, ...]:
        """Names of the rejected marginals, in input order."""
        return tuple(
            comparison.name
            for comparison, is_rejected in zip(self.comparisons, self.rejected)
            if is_rejected
        )

    @property
    def worst_detectable_shift(self) -> float:
        """Largest per-marginal detectable shift, i.e. the weakest comparison."""
        return max(comparison.detectable_shift for comparison in self.comparisons)


def ks_critical_statistic(n: int, m: int, *, alpha: float = DEFAULT_ALPHA) -> float:
    r"""Asymptotic two-sample KS critical value.

    :math:`D_{\alpha} = \sqrt{-\ln(\alpha/2)/2}\,\sqrt{(n+m)/(nm)}`, the standard
    large-sample form. Used only to report power, never to make the decision --
    the decision uses the exact p-value from :func:`scipy.stats.ks_2samp`.

    Parameters
    ----------
    n, m
        Sample counts on each side (dimensionless), both positive.
    alpha
        Significance level.

    Returns
    -------
    float
        Critical statistic (dimensionless).
    """
    if n <= 0 or m <= 0:
        raise ValueError(f"sample counts must be positive; got n={n}, m={m}")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0, 1); got {alpha}")
    coefficient = math.sqrt(-math.log(alpha / 2.0) / 2.0)
    return coefficient * math.sqrt((n + m) / (n * m))


def smallest_detectable_shift(
    n: int,
    m: int,
    *,
    alpha: float = DEFAULT_ALPHA,
) -> float:
    r"""Mean shift of a unit-variance Gaussian CV the test could resolve.

    Two unit Gaussians separated by :math:`\delta` have CDF supremum distance
    :math:`2\Phi(\delta/2) - 1`, so inverting the critical statistic gives
    :math:`\delta = 2\,\Phi^{-1}((D_{\alpha}+1)/2)`. This is a yardstick for
    reading a pass, not a claim that any CV is Gaussian: it answers "how blind
    was this test?" in units a reader can compare against a CV's own spread.

    Parameters
    ----------
    n, m
        Sample counts on each side (dimensionless).
    alpha
        Significance level.

    Returns
    -------
    float
        Shift in standard deviations of the CV.
    """
    critical = ks_critical_statistic(n, m, alpha=alpha)
    if critical >= 1.0:
        return math.inf
    return 2.0 * math.sqrt(2.0) * float(erfinv(critical))


def holm_rejections(
    p_values: tuple[float, ...],
    *,
    alpha: float = DEFAULT_ALPHA,
) -> tuple[bool, ...]:
    """Holm step-down rejections at a family-wise level.

    Sort the p-values ascending and compare the ``i``-th against
    ``alpha / (k - i)``; stop at the first non-rejection and accept the rest.
    Valid without assuming the tests are independent, which matters because
    several dump CVs track the same motion.

    Parameters
    ----------
    p_values
        One p-value per marginal.
    alpha
        Family-wise significance level.

    Returns
    -------
    tuple of bool
        Rejection flags aligned with ``p_values``.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0, 1); got {alpha}")
    count = len(p_values)
    if count == 0:
        return ()
    order = sorted(range(count), key=lambda i: p_values[i])
    rejected = [False] * count
    for rank, index in enumerate(order):
        if p_values[index] <= alpha / (count - rank):
            rejected[index] = True
        else:
            break
    return tuple(rejected)


def _as_columns(samples: np.ndarray, *, label: str) -> np.ndarray:
    array = np.asarray(samples, dtype=np.float64)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2:
        raise ValueError(f"{label} samples must be 1-D or 2-D; got shape {array.shape}")
    if not np.isfinite(array).all():
        bad = int(np.count_nonzero(~np.isfinite(array)))
        raise ValueError(
            f"{label} samples contain {bad} non-finite value(s); a NaN CV means a "
            "broken rollout and dropping those rows would bias the comparison",
        )
    return array


def compare_marginals(
    arm_samples: np.ndarray,
    reference_samples: np.ndarray,
    *,
    cv_names: tuple[str, ...],
    alpha: float = DEFAULT_ALPHA,
) -> DistributionalVerdict:
    """Two-sample KS per CV marginal, with a family-wise correction.

    Parameters
    ----------
    arm_samples
        Samples from the unbiased arm, shape ``(N, n_cv)`` or ``(N,)``.
    reference_samples
        Independent reference draw on the same CVs, shape ``(M, n_cv)``.
    cv_names
        One name per CV column, in column order.
    alpha
        Family-wise significance level across the marginals.

    Returns
    -------
    DistributionalVerdict
        Per-marginal statistics plus the corrected decision.

    Raises
    ------
    ValueError
        Column counts disagree, names do not match columns, samples are
        non-finite, or either side has fewer than
        :data:`MIN_SAMPLES_PER_ARM` rows.
    """
    arm = _as_columns(arm_samples, label="arm")
    reference = _as_columns(reference_samples, label="reference")
    if arm.shape[1] != reference.shape[1]:
        raise ValueError(
            "arm and reference must have the same number of CV columns; got "
            f"{arm.shape[1]} and {reference.shape[1]}",
        )
    if len(cv_names) != arm.shape[1]:
        raise ValueError(
            f"need one name per CV column; got {len(cv_names)} names for "
            f"{arm.shape[1]} columns",
        )
    n_arm, n_reference = int(arm.shape[0]), int(reference.shape[0])
    if min(n_arm, n_reference) < MIN_SAMPLES_PER_ARM:
        raise ValueError(
            f"too few samples to support a claim of agreement: arm has {n_arm}, "
            f"reference has {n_reference}, minimum is {MIN_SAMPLES_PER_ARM}. At "
            "these sizes the test would pass almost regardless of the arm.",
        )

    comparisons: list[MarginalComparison] = []
    for column, name in enumerate(cv_names):
        result = ks_2samp(arm[:, column], reference[:, column])
        comparisons.append(
            MarginalComparison(
                name=str(name),
                n_arm=n_arm,
                n_reference=n_reference,
                statistic=float(result.statistic),
                p_value=float(result.pvalue),
                critical_statistic=ks_critical_statistic(
                    n_arm, n_reference, alpha=alpha,
                ),
            ),
        )
    rejected = holm_rejections(
        tuple(comparison.p_value for comparison in comparisons), alpha=alpha,
    )
    return DistributionalVerdict(
        comparisons=tuple(comparisons), alpha=float(alpha), rejected=rejected,
    )

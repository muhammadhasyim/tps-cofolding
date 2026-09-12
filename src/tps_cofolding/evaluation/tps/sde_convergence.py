"""Decide whether a reweighted 1-D FES has stopped moving with SDE step count.

The campaign reads free energies off two backends whose step counts are not
comparable as numbers: Boltz spans 3.44 log-sigma units at 64 steps (37 NFE per
log-sigma unit) while OF3p spans 12.9 at 200 (15.5 NFE per log-sigma unit).
Putting the two on one absolute scale is therefore not underwritten by matching
``n_sde_steps``; it is underwritten by each backend's discretization error
being negligible at the step count it will actually run. That is a statement
about the *observable*, so it is tested on the observable: the 1-D FES along
the reweight CV must stop changing, within Monte Carlo error, between the two
largest step counts tried.

What "stop changing" means here
------------------------------
Each cell yields terminal CV samples with importance weights, so the FES on a
fixed bin grid is

.. math::

    F(x_b) = -k_{\\mathrm B}T \\ln \\hat p(x_b), \\qquad
    \\hat p(x_b) \\propto \\sum_{i \\in b} w_i ,

defined only up to an additive constant. Two curves are compared by aligning
that constant, forming the per-bin difference, and asking whether it is
consistent with the bootstrap error of the difference. The test statistic is
the standardized deviation

.. math::

    z_b = \\frac{|F_a(x_b) - F_b(x_b)|}
               {\\sqrt{s_a(x_b)^2 + s_b(x_b)^2}} ,

and the verdict is a non-rejection of "no discretization difference" at a
family-wise level over the compared bins. A non-rejection is only meaningful
if the test had power, which is why the combined error scale and the weights'
effective sample size are part of the returned result rather than hidden: two
badly degenerate weight sets agree to any tolerance because neither resolves
anything, and that must read as a failure, not a pass.

Reuse
-----
The histogram and the logarithm are
:func:`~tps_cofolding.evaluation.fes_histogram.compute_fes_1d`, the repo's
weighted-histogram FES estimator, so this module does not introduce a second
one. Three things are added on top of it: empty bins become ``+inf`` rather
than ``nan`` (an unvisited bin has zero probability, which is a free energy,
not a missing number), the additive offset becomes explicit and selectable,
and each bin's summed weight and effective count are returned because the
adequacy mask and the bootstrap need them.

References
----------
Cochran, *Biometrics* **10**, 417 (1954) (expected-count rule for a normal
approximation to a cell count); Efron & Tibshirani, *An Introduction to the
Bootstrap*, Chapman & Hall (1993), ch. 6 (bootstrap standard errors).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import norm

from tps_cofolding.evaluation.fes_histogram import compute_fes_1d

__all__ = [
    "DEFAULT_N_BOOTSTRAP",
    "FAMILY_WISE_ALPHA",
    "MIN_BIN_EFFECTIVE_COUNT",
    "MIN_COMPARED_BINS",
    "ConvergenceVerdict",
    "FesGrid",
    "StepCell",
    "StepCountAssessment",
    "WeightedFes",
    "assess_step_counts",
    "bootstrap_fes_stderr",
    "effective_sample_size",
    "fes_convergence_verdict",
    "weighted_fes_1d",
    "z_critical_bonferroni",
]

#: Family-wise false-positive rate for the per-bin deviation test. 0.05 is the
#: conventional level and is used here for the usual reason: the gate is run a
#: handful of times by hand, not swept, so there is no multiple-testing burden
#: beyond the bins themselves, and those are corrected for explicitly by
#: :func:`z_critical_bonferroni`. The level enters only through the critical
#: value, which is reported alongside the statistic so a reader can apply a
#: different one without re-running anything.
FAMILY_WISE_ALPHA = 0.05

#: Fewest effective samples a bin must carry, in *both* curves, to enter the
#: comparison. ``F = -kT ln p`` is compared against a bootstrap standard error,
#: and both the error estimate and its Gaussian interpretation rest on the
#: normal approximation to the bin's own weight mass. Cochran's rule puts the
#: floor for that approximation at ~5 expected counts per cell; 10 is the
#: stricter value in common use and is what is applied here, since a bin at the
#: floor already carries ~1/sqrt(10) = 32% relative error in ``p`` and is not
#: informative about a discretization difference either way. For unweighted
#: samples the per-bin effective count *is* the raw count, so this reduces
#: exactly to the textbook rule.
MIN_BIN_EFFECTIVE_COUNT = 10.0

#: Fewest bins that may carry a verdict. One bin says nothing about a curve --
#: the additive offset is fitted on the compared bins, so a single bin has zero
#: residual degrees of freedom and its deviation is identically zero.
MIN_COMPARED_BINS = 2

#: Bootstrap replicates. The standard deviation over ``B`` replicates carries a
#: relative standard error of about ``1 / sqrt(2 (B - 1))``, so ``B = 400``
#: knows its own error bar to ~3.5%. That is an order of magnitude below the
#: ~32% intrinsic per-bin error at :data:`MIN_BIN_EFFECTIVE_COUNT`, i.e. the
#: replicate count is not the limiting source of noise in the verdict.
DEFAULT_N_BOOTSTRAP = 400

_OFFSET_CONVENTIONS = ("min", "weighted_mean")


@dataclass(frozen=True)
class FesGrid:
    """A fixed 1-D bin grid shared by every step count being compared.

    The grid must not be derived from the samples: two curves binned on their
    own observed ranges are not comparable bin by bin, and the whole gate is a
    bin-by-bin comparison. Taking it from the campaign's own ``study.fes``
    block also means the gate's curve is the one the campaign will report.

    Parameters
    ----------
    grid_min, grid_max :
        Outer edges of the grid, in the reweight CV's own units (Angstrom for
        the ``rmsd_to_*`` and heavy-atom-distance CVs used by this campaign).
    n_bins :
        Number of bins between those edges.
    """

    grid_min: float
    grid_max: float
    n_bins: int

    def __post_init__(self) -> None:
        if not np.isfinite(self.grid_min) or not np.isfinite(self.grid_max):
            raise ValueError(
                f"grid bounds must be finite; got [{self.grid_min}, {self.grid_max}]",
            )
        if self.grid_max <= self.grid_min:
            raise ValueError(
                f"grid_max must exceed grid_min; got grid_min={self.grid_min}, "
                f"grid_max={self.grid_max}",
            )
        if int(self.n_bins) < 1:
            raise ValueError(f"n_bins must be at least 1; got {self.n_bins}")

    @property
    def bin_width(self) -> float:
        """Bin width in CV units."""
        return (float(self.grid_max) - float(self.grid_min)) / float(self.n_bins)

    @property
    def edges(self) -> np.ndarray:
        """``n_bins + 1`` bin edges, matching ``compute_fes_1d``'s own grid."""
        return np.linspace(
            float(self.grid_min), float(self.grid_max), int(self.n_bins) + 1,
        )

    @property
    def centers(self) -> np.ndarray:
        """``n_bins`` bin centers in CV units."""
        edges = self.edges
        return 0.5 * (edges[:-1] + edges[1:])

    @classmethod
    def from_fes_cfg(cls, fes_cfg: Mapping[str, Any]) -> FesGrid:
        """Build from a campaign ``study.fes`` block.

        Reads ``grid_min``, ``grid_max`` and ``n_bins`` -- the same three keys
        the study's own reweight FES uses. Every one is required: a defaulted
        grid would silently compare the cells on a window nobody chose.
        """
        missing = [
            key for key in ("grid_min", "grid_max", "n_bins") if fes_cfg.get(key) is None
        ]
        if missing:
            raise ValueError(
                "study.fes is missing the reweight-FES grid key(s) "
                f"{missing}; the convergence gate needs grid_min, grid_max and "
                "n_bins to bin every step count identically",
            )
        return cls(
            grid_min=float(fes_cfg["grid_min"]),
            grid_max=float(fes_cfg["grid_max"]),
            n_bins=int(fes_cfg["n_bins"]),
        )


def effective_sample_size(weights: Sequence[float] | np.ndarray) -> float:
    """Kish effective sample size ``(sum w)^2 / sum w^2``.

    Parameters
    ----------
    weights :
        Non-negative importance weights, unnormalized. Any common factor
        cancels, so self-normalized OPES weights may be passed as they are.

    Returns
    -------
    float
        Effective count between 1 and ``len(weights)``. Equals the length for
        uniform weights and 1 when a single weight carries all the mass.

    Raises
    ------
    ValueError
        If the weights are empty, non-finite, negative, or all zero. An
        all-zero weight set has no ESS to report and is a bug upstream, not a
        value to substitute a default for.
    """
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    if w.size == 0:
        raise ValueError("no importance weights supplied")
    if not np.all(np.isfinite(w)):
        raise ValueError("importance weights must all be finite")
    if np.any(w < 0.0):
        raise ValueError(
            f"importance weights must be non-negative; got a minimum of {w.min()}",
        )
    total = float(w.sum())
    if total <= 0.0:
        raise ValueError("every importance weight is zero; nothing to reweight")
    return float(total * total / float((w * w).sum()))


@dataclass(frozen=True)
class WeightedFes:
    """One step count's reweighted 1-D FES on a fixed grid.

    Attributes
    ----------
    grid :
        The shared bin grid.
    kt :
        Thermal energy in the FES's energy unit (kJ/mol for the campaign's
        ``bias.kbt``). ``kt = 1`` returns ``F / k_B T``.
    fes :
        ``(n_bins,)`` free energy in the same unit as ``kt``, ``+inf`` on bins
        no sample visited, offset by the convention named in ``offset``.
    bin_weight :
        ``(n_bins,)`` summed importance weight per bin, dimensionless.
    bin_effective_count :
        ``(n_bins,)`` per-bin Kish count ``(sum w)^2 / sum w^2``, i.e. how many
        independent samples the bin behaves like. Equals the raw count for
        uniform weights.
    n_samples :
        Samples supplied.
    n_in_grid :
        Samples that landed inside ``[grid_min, grid_max]``. The remainder
        contribute to nothing and are reported rather than absorbed.
    ess :
        Kish ESS over the in-grid weights.
    offset :
        ``"min"`` or ``"weighted_mean"``; see :func:`weighted_fes_1d`.
    """

    grid: FesGrid
    kt: float
    fes: np.ndarray
    bin_weight: np.ndarray
    bin_effective_count: np.ndarray
    n_samples: int
    n_in_grid: int
    ess: float
    offset: str

    @property
    def occupied(self) -> np.ndarray:
        """``(n_bins,)`` bool: bins carrying any weight at all."""
        return self.bin_weight > 0.0

    @property
    def ess_fraction(self) -> float:
        """ESS as a fraction of the in-grid sample count."""
        if self.n_in_grid <= 0:
            raise ValueError("no samples landed inside the grid")
        return float(self.ess) / float(self.n_in_grid)

    def adequately_populated(
        self,
        min_effective_count: float = MIN_BIN_EFFECTIVE_COUNT,
    ) -> np.ndarray:
        """``(n_bins,)`` bool: bins whose error bar is worth believing.

        See :data:`MIN_BIN_EFFECTIVE_COUNT` for where the floor comes from.
        """
        return self.bin_effective_count >= float(min_effective_count)


def _validate_samples(
    values: Sequence[float] | np.ndarray,
    weights: Sequence[float] | np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(values, weights)`` as float64, or explain what is wrong."""
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    if x.size == 0:
        raise ValueError("no CV samples supplied")
    if weights is None:
        w = np.ones(x.size, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
    if w.shape != x.shape:
        raise ValueError(
            f"weights has {w.size} entries but there are {x.size} CV samples",
        )
    if not np.all(np.isfinite(w)):
        raise ValueError("importance weights must all be finite")
    if np.any(w < 0.0):
        raise ValueError(
            f"importance weights must be non-negative; got a minimum of {w.min()}",
        )
    return x, w


def _fes_curve(
    values: np.ndarray,
    weights: np.ndarray,
    *,
    grid: FesGrid,
    kt: float,
) -> np.ndarray:
    """``-kt ln p`` on ``grid``, ``+inf`` on empty bins, min-to-zero.

    The histogram and the logarithm are
    :func:`~tps_cofolding.evaluation.fes_histogram.compute_fes_1d`; this
    wrapper only turns its ``nan`` empty-bin marker into ``+inf``. ``nan``
    would poison the masking and the min/max reductions the comparison runs,
    and it misstates the physics: a bin with zero estimated probability has
    infinite free energy.

    ``compute_fes_1d`` normalizes by the largest bin rather than by the
    density, which differs from ``-kt ln p`` by a constant on a uniform grid.
    Both are re-offset explicitly downstream, so the difference never survives
    into a comparison.
    """
    _, curve = compute_fes_1d(
        values,
        weights,
        n_bins=int(grid.n_bins),
        kbt=float(kt),
        value_min=float(grid.grid_min),
        value_max=float(grid.grid_max),
    )
    return np.where(np.isfinite(curve), curve, np.inf)


def _anchor_weights(
    bin_effective_count: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """Minimum-variance weights for the additive offset, summing to 1.

    An offset has to be subtracted from a free energy before two of them can be
    compared, and whatever statistic supplies it injects its *own* sampling
    error into every bin. Three candidates and their injected error, for a
    curve whose bin ``b`` holds ``m_b`` effective samples so that
    ``s_b = kT / sqrt(m_b)``:

    ``min over occupied bins``
        A single-bin statistic, so it injects that bin's full error -- and the
        minimum tends to land in a *well*-populated bin only by luck. It is
        also biased low, because the minimum of noisy values sits below the
        minimum of their means.
    ``unweighted mean over occupied bins``
        Injects ``sqrt(sum_b s_b^2) / M``, which the sparse tail dominates: a
        bin at :data:`MIN_BIN_EFFECTIVE_COUNT` contributes 14 times the
        variance of a bin holding 2000 samples, so the tail's noise ends up on
        the bins that were measured best.
    ``mean weighted by m_b`` (this function)
        Since ``s_b^2 = kT^2 / m_b``, weighting by ``m_b`` is inverse-variance
        weighting, which is the minimum-variance linear estimator of a
        constant. Its injected error is ``kT / sqrt(sum_b m_b)``, i.e. the
        error of the *total* count -- negligible against any single bin's.

    The weights are taken from a fixed point estimate, never recomputed per
    bootstrap replicate, so the alignment stays one fixed linear functional of
    the curve rather than a nonlinear statistic with its own extra spread.
    """
    anchor = np.where(mask, np.maximum(bin_effective_count, 0.0), 0.0)
    total = float(anchor.sum())
    if total <= 0.0:
        raise ValueError(
            "the offset anchor has no weight: no masked bin carries any "
            "effective samples",
        )
    return anchor / total


def _align_to_anchor(curve: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    """Subtract ``curve``'s anchor-weighted mean, or return all-``inf``.

    A bootstrap replicate can empty a bin the anchor gives weight to, which
    would make the weighted mean ``inf``. The anchor is then renormalized over
    the bins that replicate does occupy. The dropped weight is bounded by the
    anchor weight of a bin at :data:`MIN_BIN_EFFECTIVE_COUNT`, and a bin only
    empties with probability ``e^-10 = 4.5e-5``, so this shifts the offset by
    far less than its own standard error.
    """
    usable = (anchor > 0.0) & np.isfinite(curve)
    mass = float(anchor[usable].sum())
    if mass <= 0.0:
        return np.full_like(curve, np.inf)
    offset = float((anchor[usable] * curve[usable]).sum() / mass)
    return curve - offset


def weighted_fes_1d(
    values: Sequence[float] | np.ndarray,
    weights: Sequence[float] | np.ndarray | None = None,
    *,
    grid: FesGrid,
    kt: float = 1.0,
    offset: str = "min",
) -> WeightedFes:
    """Weighted-histogram FES of one step count's CV samples.

    Parameters
    ----------
    values :
        Reweight-CV samples in CV units. Samples outside ``grid`` are counted
        and reported, not clipped into the edge bins.
    weights :
        Non-negative importance weights, or ``None`` for uniform. Pass the
        exponentiated OPES log-weights; any common factor cancels.
    grid :
        Shared bin grid. Must be identical across the step counts compared.
    kt :
        Thermal energy in the desired output energy unit; ``1.0`` returns
        ``F / k_B T``.
    offset :
        ``"min"`` puts the minimum occupied bin at zero, matching the
        ``mintozero`` convention used by the rest of the repo's FES artifacts,
        which is why it is the default: a curve written out from here is then
        directly comparable with an ``*_reweight_fes.json`` from a full run.
        ``"weighted_mean"`` instead puts the minimum-variance offset at zero
        (see :func:`_anchor_weights`), which is the better anchor for plotting
        two curves on top of each other. The stored convention cannot change a
        verdict: :func:`fes_convergence_verdict` fits the relative offset of
        the pair from the data and so is blind to any constant.

    Returns
    -------
    WeightedFes

    Raises
    ------
    ValueError
        If the samples or weights are unusable, or if no sample lands inside
        the grid, which means the grid and the run disagree about the CV.
    """
    if offset not in _OFFSET_CONVENTIONS:
        raise ValueError(
            f"offset must be one of {_OFFSET_CONVENTIONS}; got {offset!r}",
        )
    x, w = _validate_samples(values, weights)
    edges = grid.edges
    bin_weight, _ = np.histogram(x, bins=edges, weights=w)
    bin_weight_sq, _ = np.histogram(x, bins=edges, weights=w * w)
    if float(bin_weight.sum()) <= 0.0:
        raise ValueError(
            f"no samples carry weight inside the grid "
            f"[{grid.grid_min}, {grid.grid_max}]; observed CV range is "
            f"[{float(x.min())}, {float(x.max())}]",
        )

    curve = _fes_curve(x, w, grid=grid, kt=kt)
    occupied = bin_weight > 0.0
    if not np.array_equal(np.isfinite(curve), occupied):
        raise RuntimeError(
            "compute_fes_1d's occupied bins disagree with the weight histogram; "
            "the two are binned on the same edges and must agree",
        )
    effective_count = np.where(
        bin_weight_sq > 0.0,
        bin_weight * bin_weight / np.where(bin_weight_sq > 0.0, bin_weight_sq, 1.0),
        0.0,
    )
    if offset == "min":
        curve = curve - float(curve[occupied].min())
    else:
        curve = _align_to_anchor(
            curve, _anchor_weights(effective_count, occupied),
        )

    in_grid = (x >= float(grid.grid_min)) & (x <= float(grid.grid_max))
    return WeightedFes(
        grid=grid,
        kt=float(kt),
        fes=curve,
        bin_weight=bin_weight.astype(np.float64),
        bin_effective_count=effective_count.astype(np.float64),
        n_samples=int(x.size),
        n_in_grid=int(np.count_nonzero(in_grid)),
        ess=effective_sample_size(w[in_grid]),
        offset=offset,
    )


def bootstrap_fes_stderr(
    values: Sequence[float] | np.ndarray,
    weights: Sequence[float] | np.ndarray | None = None,
    *,
    grid: FesGrid,
    kt: float = 1.0,
    n_boot: int = DEFAULT_N_BOOTSTRAP,
    seed: int,
    reference_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Per-bin Monte Carlo standard error of the FES, by resampling samples.

    Each replicate draws ``n`` ``(value, weight)`` pairs with replacement,
    rebuilds the FES on the *same* grid, and aligns it to the mean over a
    *fixed* reference bin set. Both fixings matter: a per-replicate grid or a
    per-replicate offset set would let the replicate spread absorb variation
    that is not error in the curve's shape.

    The alignment uses the minimum-variance offset of :func:`_anchor_weights`
    over the adequately populated bins, with the weights frozen at the point
    estimate. That matters quantitatively: an unweighted mean over every
    occupied bin injects the sparse tail's noise into the offset, which
    inflated the error on the best-measured bins by 15-25% in the Gaussian
    reference case, i.e. it blunted the test exactly where it should be
    sharpest.

    The result is therefore the error of the curve's *shape*. The overall
    normalization's uncertainty -- ``1/sqrt(ESS)`` for self-normalized weights,
    common to every bin -- is removed by the alignment, exactly as the relative
    offset is fitted out in :func:`fes_convergence_verdict`.

    Parameters
    ----------
    values, weights, grid, kt :
        As in :func:`weighted_fes_1d`.
    n_boot :
        Replicates. See :data:`DEFAULT_N_BOOTSTRAP` for how the default is
        sized against the intrinsic per-bin error.
    seed :
        Required, not defaulted: an error bar that changes between two runs of
        the same analysis is not a usable gate input.
    reference_mask :
        ``(n_bins,)`` bool bin set used to anchor each replicate's additive
        offset. Defaults to the point estimate's adequately populated bins.

    Returns
    -------
    numpy.ndarray
        ``(n_bins,)`` standard error in the same unit as ``kt``. ``+inf`` on
        bins where fewer than two replicates produced a finite value, i.e.
        where the error is not estimable rather than small.
    """
    if int(n_boot) < 2:
        raise ValueError(
            f"n_boot must be at least 2 to form a standard deviation; got {n_boot}",
        )
    x, w = _validate_samples(values, weights)
    point = weighted_fes_1d(x, w, grid=grid, kt=kt)
    if reference_mask is None:
        mask = point.adequately_populated()
        if not mask.any():
            raise ValueError(
                "no bin reaches "
                f"{MIN_BIN_EFFECTIVE_COUNT:g} effective samples, so there is no "
                "bin set to anchor the bootstrap offset on; the weights have "
                f"ESS {point.ess:.2f} over {point.n_in_grid} in-grid samples",
            )
    else:
        mask = np.asarray(reference_mask, dtype=bool).reshape(-1)
        if mask.shape != (int(grid.n_bins),):
            raise ValueError(
                f"reference_mask has {mask.size} entries but the grid has "
                f"{grid.n_bins} bins",
            )

    anchor = _anchor_weights(point.bin_effective_count, mask)
    in_grid = (x >= float(grid.grid_min)) & (x <= float(grid.grid_max))
    rng = np.random.default_rng(int(seed))
    n = int(x.size)
    replicates = np.full((int(n_boot), int(grid.n_bins)), np.nan, dtype=np.float64)
    for b in range(int(n_boot)):
        pick = rng.integers(0, n, size=n)
        # A replicate that happens to draw no in-grid weight has no curve at
        # all; it is recorded as missing rather than given a substitute, and
        # the per-bin count of finite replicates below reflects that.
        if float(w[pick][in_grid[pick]].sum()) <= 0.0:
            continue
        curve = _fes_curve(x[pick], w[pick], grid=grid, kt=kt)
        replicates[b] = _align_to_anchor(curve, anchor)

    finite = np.isfinite(replicates)
    n_finite = finite.sum(axis=0)
    stderr = np.full(int(grid.n_bins), np.inf, dtype=np.float64)
    estimable = n_finite >= 2
    for bin_idx in np.flatnonzero(estimable):
        column = replicates[finite[:, bin_idx], bin_idx]
        stderr[bin_idx] = float(np.std(column, ddof=1))
    return stderr


def z_critical_bonferroni(n_tests: int, alpha: float = FAMILY_WISE_ALPHA) -> float:
    """Two-sided normal quantile at family-wise level ``alpha`` over ``n_tests``.

    The gate asks one question -- did the curve move anywhere? -- of every
    compared bin at once, so the per-bin level has to be ``alpha / n_tests`` or
    a curve with 60 bins would fail at level 0.05 about 95% of the time by
    chance alone. Bonferroni is used rather than a sharper correction because
    the bins are not independent: they share samples and a fitted offset, and
    Bonferroni needs no independence assumption. Its conservatism raises the
    threshold, which makes the *rejection* harder, so the reported
    ``max_z / z_critical`` ratio should be read alongside the raw deviation and
    the error scale rather than as the whole story.

    Parameters
    ----------
    n_tests :
        Bins entering the comparison.
    alpha :
        Family-wise false-positive rate.

    Returns
    -------
    float
        Critical value for ``|z|``.
    """
    if int(n_tests) < 1:
        raise ValueError(f"n_tests must be at least 1; got {n_tests}")
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError(f"alpha must lie in (0, 1); got {alpha}")
    return float(norm.isf(0.5 * float(alpha) / float(n_tests)))


@dataclass(frozen=True)
class ConvergenceVerdict:
    """Whether two FES curves differ by more than their Monte Carlo error.

    Attributes
    ----------
    n_bins_compared :
        Bins adequately populated in both curves and carrying an estimable
        error in both. Everything below is computed over exactly these.
    max_abs_deviation, mean_abs_deviation :
        Largest and mean ``|Delta F|`` after fitting out the relative additive
        offset, in the curves' energy unit.
    offset_shift :
        The fitted constant subtracted from the raw difference, in the curves'
        energy unit. A free energy is undetermined by exactly this much, so it
        is reported rather than hidden.
    combined_stderr_at_max :
        Standard error of the *offset-corrected* difference at the bin
        achieving ``max_abs_deviation``.
    median_combined_stderr :
        Median of that error over the compared bins.
    detectable_deviation :
        ``z_critical`` times ``median_combined_stderr``: the smallest
        single-bin deviation this comparison could have rejected, in the
        curves' energy unit. A verdict of "converged" alongside a large value
        here means the test had little power, not that the integrator is fine,
        and it is reported for exactly that reason. It is deliberately *not*
        turned into a pass/fail condition of its own: that would need a
        physical tolerance in kT, and no such number is derivable from the
        sampling statistics alone. Whether the achieved resolution is fine
        enough for the free-energy differences the campaign reports is a
        judgement about those differences, so it is left to the reader who
        knows them.
    max_z, mean_z :
        The same deviations in units of that standard error.
    z_critical, family_wise_alpha :
        The threshold ``max_z`` was tested against, and the level it came from.
    ess_coarse, ess_fine, ess_fraction_coarse, ess_fraction_fine :
        Kish ESS of each curve's weights, absolute and as a fraction of its
        in-grid sample count.
    converged :
        ``True`` only when there were enough compared bins and ``max_z`` did
        not exceed ``z_critical``.
    reason :
        One line saying which condition decided it.
    """

    n_bins_compared: int
    max_abs_deviation: float
    mean_abs_deviation: float
    offset_shift: float
    combined_stderr_at_max: float
    median_combined_stderr: float
    detectable_deviation: float
    max_z: float
    mean_z: float
    z_critical: float
    family_wise_alpha: float
    ess_coarse: float
    ess_fine: float
    ess_fraction_coarse: float
    ess_fraction_fine: float
    converged: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready copy for a report file."""
        return {
            "n_bins_compared": int(self.n_bins_compared),
            "max_abs_deviation": float(self.max_abs_deviation),
            "mean_abs_deviation": float(self.mean_abs_deviation),
            "offset_shift": float(self.offset_shift),
            "combined_stderr_at_max": float(self.combined_stderr_at_max),
            "median_combined_stderr": float(self.median_combined_stderr),
            "detectable_deviation": float(self.detectable_deviation),
            "max_z": float(self.max_z),
            "mean_z": float(self.mean_z),
            "z_critical": float(self.z_critical),
            "family_wise_alpha": float(self.family_wise_alpha),
            "ess_coarse": float(self.ess_coarse),
            "ess_fine": float(self.ess_fine),
            "ess_fraction_coarse": float(self.ess_fraction_coarse),
            "ess_fraction_fine": float(self.ess_fraction_fine),
            "converged": bool(self.converged),
            "reason": str(self.reason),
        }


def fes_convergence_verdict(
    coarse: WeightedFes,
    fine: WeightedFes,
    *,
    stderr_coarse: np.ndarray,
    stderr_fine: np.ndarray,
    alpha: float = FAMILY_WISE_ALPHA,
    min_bin_effective_count: float = MIN_BIN_EFFECTIVE_COUNT,
) -> ConvergenceVerdict:
    """Test two FES curves for a difference beyond Monte Carlo error.

    The comparison is restricted to bins adequately populated in *both* curves
    (see :data:`MIN_BIN_EFFECTIVE_COUNT`) with an estimable, strictly positive
    error in both. Over that bin set the raw difference
    ``d_b = F_coarse(x_b) - F_fine(x_b)`` has variance
    ``s_b^2 = s_coarse,b^2 + s_fine,b^2`` -- the errors add in quadrature
    because the two cells are separate rollouts, so their sampling errors are
    independent.

    A free energy is undetermined up to a constant, so the difference is only
    meaningful after one constant is removed. Rather than re-offsetting each
    curve by some convention, the constant is *estimated* from the pair as the
    minimum-variance (inverse-variance-weighted) mean of ``d``,

    .. math::

        \\hat c = \\frac{\\sum_b d_b / s_b^2}{\\sum_b 1 / s_b^2} ,
        \\qquad v = \\Big(\\sum_b 1/s_b^2\\Big)^{-1} ,

    which is the textbook estimator of a common shift between two noisy
    curves. Fitting it costs exactly one degree of freedom, and the cost is
    available in closed form rather than as an approximation: for
    ``D_b = d_b - \\hat c``, independence across bins gives

    .. math::

        \\operatorname{Var}(D_b) = s_b^2 - v ,

    which is what standardizes the deviation. ``v <= s_b^2 / 2`` for two or
    more bins, so the correction is well defined wherever the verdict is
    issued. Bootstrap resampling does induce a weak negative correlation
    between bins (of order ``p_b p_j``, since the replicate's total count is
    fixed), which this exact expression neglects; at the bin occupancies the
    gate compares that term is three orders of magnitude below ``s_b^2``.

    Parameters
    ----------
    coarse, fine :
        The two curves, conventionally the lower and higher step count. The
        test is symmetric; the names only fix which ESS is reported as which.
    stderr_coarse, stderr_fine :
        Per-bin standard errors from :func:`bootstrap_fes_stderr`, in the same
        energy unit as the curves.
    alpha :
        Family-wise level for the critical value.
    min_bin_effective_count :
        Per-bin population floor.

    Returns
    -------
    ConvergenceVerdict

    Raises
    ------
    ValueError
        If the curves were built on different grids or at different ``kt``,
        either of which makes a bin-by-bin difference meaningless, or if an
        error array does not match the grid.
    """
    if coarse.grid != fine.grid:
        raise ValueError(
            "the two curves must share the same bin grid; got "
            f"{coarse.grid} and {fine.grid}",
        )
    if not np.isclose(coarse.kt, fine.kt):
        raise ValueError(
            f"the two curves must share the same kt; got {coarse.kt} and {fine.kt}",
        )
    n_bins = int(coarse.grid.n_bins)
    s_coarse = np.asarray(stderr_coarse, dtype=np.float64).reshape(-1)
    s_fine = np.asarray(stderr_fine, dtype=np.float64).reshape(-1)
    for name, arr in (("stderr_coarse", s_coarse), ("stderr_fine", s_fine)):
        if arr.size != n_bins:
            raise ValueError(
                f"{name} has {arr.size} entries but the grid has {n_bins} bins",
            )

    mask = (
        coarse.adequately_populated(min_bin_effective_count)
        & fine.adequately_populated(min_bin_effective_count)
        & np.isfinite(coarse.fes)
        & np.isfinite(fine.fes)
        & np.isfinite(s_coarse)
        & np.isfinite(s_fine)
        & (s_coarse > 0.0)
        & (s_fine > 0.0)
    )
    n_compared = int(np.count_nonzero(mask))
    ess_coarse = float(coarse.ess)
    ess_fine = float(fine.ess)
    if n_compared < MIN_COMPARED_BINS:
        return ConvergenceVerdict(
            n_bins_compared=n_compared,
            max_abs_deviation=float("nan"),
            mean_abs_deviation=float("nan"),
            offset_shift=float("nan"),
            combined_stderr_at_max=float("nan"),
            median_combined_stderr=float("nan"),
            detectable_deviation=float("nan"),
            max_z=float("nan"),
            mean_z=float("nan"),
            z_critical=float("nan"),
            family_wise_alpha=float(alpha),
            ess_coarse=ess_coarse,
            ess_fine=ess_fine,
            ess_fraction_coarse=coarse.ess_fraction,
            ess_fraction_fine=fine.ess_fraction,
            converged=False,
            reason=(
                f"only {n_compared} bins are populated to "
                f"{min_bin_effective_count:g} effective samples in both curves "
                f"with an estimable error (need {MIN_COMPARED_BINS}); the "
                f"comparison has no resolving power. ESS is "
                f"{ess_coarse:.1f} and {ess_fine:.1f} over "
                f"{coarse.n_in_grid} and {fine.n_in_grid} in-grid samples"
            ),
        )

    raw = coarse.fes[mask] - fine.fes[mask]
    variance = s_coarse[mask] ** 2 + s_fine[mask] ** 2
    precision = 1.0 / variance
    offset_variance = 1.0 / float(precision.sum())
    offset_shift = float((raw * precision).sum()) * offset_variance
    deviation = np.abs(raw - offset_shift)
    difference_stderr = np.sqrt(variance - offset_variance)
    z = deviation / difference_stderr
    arg_max = int(np.argmax(z))
    max_z = float(z[arg_max])
    z_crit = z_critical_bonferroni(n_compared, alpha)
    median_stderr = float(np.median(difference_stderr))
    detectable = z_crit * median_stderr
    converged = max_z <= z_crit
    if converged:
        reason = (
            f"largest standardized deviation {max_z:.2f} over {n_compared} bins "
            f"is within the Bonferroni bound {z_crit:.2f} at family-wise "
            f"alpha={alpha:g}; a deviation above {detectable:.3f} in a typical "
            "bin would have been detected"
        )
    else:
        reason = (
            f"standardized deviation reaches {max_z:.2f} over {n_compared} bins, "
            f"above the Bonferroni bound {z_crit:.2f} at family-wise "
            f"alpha={alpha:g}; largest deviation "
            f"{float(deviation[arg_max]):.3f} against an error of "
            f"{float(difference_stderr[arg_max]):.3f}"
        )
    return ConvergenceVerdict(
        n_bins_compared=n_compared,
        max_abs_deviation=float(deviation[arg_max]),
        mean_abs_deviation=float(deviation.mean()),
        offset_shift=offset_shift,
        combined_stderr_at_max=float(difference_stderr[arg_max]),
        median_combined_stderr=median_stderr,
        detectable_deviation=detectable,
        max_z=max_z,
        mean_z=float(z.mean()),
        z_critical=z_crit,
        family_wise_alpha=float(alpha),
        ess_coarse=ess_coarse,
        ess_fine=ess_fine,
        ess_fraction_coarse=coarse.ess_fraction,
        ess_fraction_fine=fine.ess_fraction,
        converged=bool(converged),
        reason=reason,
    )


@dataclass(frozen=True)
class StepCell:
    """One step count's extracted reweight-CV samples.

    Attributes
    ----------
    n_sde_steps :
        Integrator steps the cell ran.
    values :
        Reweight-CV samples in CV units.
    weights :
        Non-negative importance weights, same length as ``values``.
    """

    n_sde_steps: int
    values: np.ndarray
    weights: np.ndarray


@dataclass(frozen=True)
class StepCountAssessment:
    """FES per step count plus the verdict on the top two.

    The top two are what the gate turns on: the sequence of curves is a
    refinement sequence, so agreement between the two finest discretizations is
    the evidence that the limit has been reached. A coarse cell that disagrees
    is expected and is not itself a failure -- it is what makes the agreement
    at the top meaningful.
    """

    grid: FesGrid
    kt: float
    step_counts: tuple[int, ...]
    fes_by_step: dict[int, WeightedFes]
    stderr_by_step: dict[int, np.ndarray]
    coarse_steps: int
    fine_steps: int
    verdict: ConvergenceVerdict


def assess_step_counts(
    cells: Sequence[StepCell],
    *,
    grid: FesGrid,
    kt: float = 1.0,
    n_boot: int = DEFAULT_N_BOOTSTRAP,
    seed: int,
    alpha: float = FAMILY_WISE_ALPHA,
    min_bin_effective_count: float = MIN_BIN_EFFECTIVE_COUNT,
) -> StepCountAssessment:
    """Build every cell's FES on one grid and test the two largest step counts.

    Every cell gets the same bootstrap ``seed``, so the replicate draws are
    generated the same way for each; the cells' own sample sets differ, which
    is the variation being measured.

    Parameters
    ----------
    cells :
        At least two cells with distinct step counts.
    grid, kt, n_boot, seed :
        As in :func:`weighted_fes_1d` and :func:`bootstrap_fes_stderr`.
    alpha, min_bin_effective_count :
        Passed through to :func:`fes_convergence_verdict`.

    Returns
    -------
    StepCountAssessment
    """
    if len(cells) < 2:
        raise ValueError(
            f"need at least two step counts to test convergence; got {len(cells)}",
        )
    counts = [int(cell.n_sde_steps) for cell in cells]
    duplicates = sorted({c for c in counts if counts.count(c) > 1})
    if duplicates:
        raise ValueError(f"duplicate step count(s) {duplicates} among the cells")

    ordered = sorted(cells, key=lambda cell: int(cell.n_sde_steps))
    fes_by_step: dict[int, WeightedFes] = {}
    stderr_by_step: dict[int, np.ndarray] = {}
    for cell in ordered:
        steps = int(cell.n_sde_steps)
        fes_by_step[steps] = weighted_fes_1d(
            cell.values, cell.weights, grid=grid, kt=kt,
        )
        stderr_by_step[steps] = bootstrap_fes_stderr(
            cell.values,
            cell.weights,
            grid=grid,
            kt=kt,
            n_boot=n_boot,
            seed=seed,
            reference_mask=fes_by_step[steps].adequately_populated(
                min_bin_effective_count,
            ),
        )

    coarse_steps = int(ordered[-2].n_sde_steps)
    fine_steps = int(ordered[-1].n_sde_steps)
    verdict = fes_convergence_verdict(
        fes_by_step[coarse_steps],
        fes_by_step[fine_steps],
        stderr_coarse=stderr_by_step[coarse_steps],
        stderr_fine=stderr_by_step[fine_steps],
        alpha=alpha,
        min_bin_effective_count=min_bin_effective_count,
    )
    return StepCountAssessment(
        grid=grid,
        kt=float(kt),
        step_counts=tuple(int(cell.n_sde_steps) for cell in ordered),
        fes_by_step=fes_by_step,
        stderr_by_step=stderr_by_step,
        coarse_steps=coarse_steps,
        fine_steps=fine_steps,
        verdict=verdict,
    )

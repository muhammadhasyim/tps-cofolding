"""Thresholds of the analysis: the landscape (pooled surface, states, strings, agreement across methods) and the
comparison of methods (coverage, error, scaling laws, the walk of the walkers).

Every number that decides what counts as supported, as a state or as a transition state, and every threshold and
fit window of the comparison of methods, is a field of one of the frozen dataclasses below. The defaults are the values used for the paper; change one with
:func:`dataclasses.replace` or :meth:`LandscapeSettings.with_overrides`. Lengths on the plane are in bins of the
analysis grid unless stated, and values of the landscape ``F = -ln p`` are dimensionless.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

__all__ = [
    "ComparisonSettings",
    "ConsensusSettings",
    "ContactSettings",
    "ConvergenceSettings",
    "DrawnSurfaceSettings",
    "ExtensionSettings",
    "HandednessSettings",
    "LandscapeSettings",
    "PoolingSettings",
    "ScalingSettings",
    "SectionSettings",
    "SpreadingSettings",
    "StateSettings",
    "StringSettings",
    "WalkModelSettings",
    "WalkSettings",
]


@dataclass(frozen=True)
class PoolingSettings:
    """The pooled surface of several cells (:mod:`tps_cofolding.analysis.pooling`).

    Attributes
    ----------
    n_bins :
        Bins per axis of the analysis grid.
    sigma :
        Width of the Gaussian kernel that smooths every cell's weighted histogram, in bins.
    min_ess :
        A bin is supported when the pooled effective number of samples under the kernel is at least this (or
        when independent draws reach it, see ``iid_min``).
    method_ess :
        A biased cell counts in a bin (for the test against independent draws, for the method spread and for
        "seen by two methods") when it holds at least this many effective samples there.
    max_unc :
        Bins whose combined uncertainty of ``F`` (statistical error and method spread, in quadrature) exceeds
        this are left out.
    iid_min :
        Independent draws "reach" a bin when their effective number under the kernel is at least this; such bins
        form the layer supported by independent draws.
    iid_verify :
        Effective number of independent draws needed in a bin to test a biased cell there.
    iid_z, iid_delta :
        A biased cell passes the test in a bin when its log-density agrees with that of the independent draws
        within ``iid_z`` standard errors or within ``iid_delta``.
    n_boot, boot_seed :
        Number of bootstrap surfaces and the seed of their random stream.
    n_blocks :
        A biased cell is resampled in this many blocks of consecutive rounds (its samples are correlated along
        the run); independent draws are resampled one by one.
    pad, extent_q :
        The full grid runs from the least ``extent_q`` to the greatest ``1 - extent_q`` quantile of any cell,
        widened by ``pad`` of its width on either side.
    core_q, core_pad, core_zoom :
        The core view runs from the least weighted ``core_q`` to the greatest weighted ``1 - core_q`` quantile
        of any cell, widened by ``core_pad``, and is at most ``core_zoom`` times finer than the full grid on
        each axis.
    """

    n_bins: int = 120
    sigma: float = 2.0
    min_ess: float = 5.0
    method_ess: float = 3.0
    max_unc: float = 2.0
    iid_min: float = 0.5
    iid_verify: float = 5.0
    iid_z: float = 3.0
    iid_delta: float = 0.5
    n_boot: int = 20
    boot_seed: int = 7
    n_blocks: int = 20
    pad: float = 0.03
    extent_q: float = 1e-5
    core_q: float = 0.002
    core_pad: float = 0.08
    core_zoom: float = 4.0


@dataclass(frozen=True)
class StateSettings:
    """Minima of a surface and the spline they are refined on (:mod:`tps_cofolding.analysis.states`).

    Attributes
    ----------
    min_state_ess :
        Effective number of samples a state's bin must hold.
    merge :
        A minimum is a state only if the lowest level at which it joins a deeper minimum lies at least
        ``max(merge, merge_errors * err)`` above it; shallower ones merge into the deeper minimum.
    merge_errors :
        The factor of the statistical error in that rule.
    persist :
        Fraction of the bootstrap surfaces in which a state's hollow (and a transition state's maximum) must
        still be there.
    r_state :
        Radius of the disk used for the hollow test where the surface gives no region of its own.
    wall_slope :
        Outside the support the spline is fed the nearest supported value plus this much per bin, so that it is
        continuous at the boundary and does not overshoot into false hollows.
    refine_bins :
        Newton's method must end within this distance of where it started.
    newton_iters, newton_tol, newton_step, newton_gradient :
        Newton's method on the spline: iterations, the step length at which it has converged, the longest step
        it may take, and the gradient norm accepted when the iterations run out.
    """

    min_state_ess: float = 5.0
    merge: float = 1.0
    merge_errors: float = 3.0
    persist: float = 0.8
    r_state: int = 3
    wall_slope: float = 1.0
    refine_bins: float = 2.0
    newton_iters: int = 80
    newton_tol: float = 1e-4
    newton_step: float = 0.5
    newton_gradient: float = 1e-3


@dataclass(frozen=True)
class StringSettings:
    """Routes and strings between minima and what is read off them (:mod:`tps_cofolding.analysis.strings`).

    Attributes
    ----------
    n_images, dt, tol, max_iters, max_step :
        Zero-temperature string: number of images, step of the descent (bins squared per unit of ``F``), the
        largest displacement of an image at which the string has converged, the iteration limit, and the longest
        step of an image.
    smooth :
        Width of the Gaussian that smooths the surface for the gradient of a string with free ends.
    slack, tau :
        The valley route may use bins up to ``slack`` above the level at which its two ends connect, and costs
        ``exp(F / tau)`` per unit length.
    prom :
        A maximum of ``F`` along a string is a candidate transition state when its topographic prominence is at
        least this.
    prom_errors :
        ... and at least this many statistical errors.
    align :
        The direction of negative curvature must lie along the string: ``|cos| >= align``.
    curv_z :
        A curvature ``lambda`` is significant when it changes ``F`` by ``curv_z`` errors over one kernel width,
        ``|lambda| sigma^2 / 2 >= curv_z * err``.
    fd_ratio :
        Eigenvalues of the spline Hessian and of the finite-difference Hessian must agree within this factor.
    flat_band, flat_len :
        A stretch of the string whose ``F`` stays within ``flat_band`` over at least ``flat_len`` bins of arc
        length is a plateau.
    r_ts :
        A maximum is looked for within this many images of its place when a bootstrap surface is tested.
    dedupe_bins :
        Saddles of two strings that refine to points this close are one saddle.
    """

    n_images: int = 60
    dt: float = 0.02
    tol: float = 1e-4
    max_iters: int = 20000
    max_step: float = 0.5
    smooth: float = 0.7
    slack: float = 0.5
    tau: float = 1.0
    prom: float = 1.0
    prom_errors: float = 2.0
    align: float = 0.7
    curv_z: float = 2.0
    fd_ratio: float = 2.0
    flat_band: float = 0.5
    flat_len: float = 6.0
    r_ts: int = 3
    dedupe_bins: float = 1.0


@dataclass(frozen=True)
class ConsensusSettings:
    """Agreement of states and transition states across the methods' own surfaces
    (:mod:`tps_cofolding.analysis.consensus`).

    Attributes
    ----------
    r_c :
        Candidates of different methods within this distance are one feature.
    cand_ess :
        Effective number of samples a candidate minimum must hold on its method's surface.
    shallow_min :
        A candidate must lie at least this far below the level joining a deeper candidate.
    shallow_methods :
        A hollow shallower than the merge rule that this many methods reproduce is kept as a shallow state.
    raw_min :
        A transition state must have at least this many raw samples within one bin of it.
    island_level :
        A detached island that one method alone reaches is not a state when its lowest point lies above this.
    scale_match_bins :
        When two scales are merged, features within this many bins of the coarser grid are the same feature.
    """

    r_c: float = 3.0
    cand_ess: float = 3.0
    shallow_min: float = 0.1
    shallow_methods: int = 3
    raw_min: int = 5
    island_level: float = 0.5
    scale_match_bins: float = 3.0


@dataclass(frozen=True)
class LandscapeSettings:
    """All thresholds of the landscape analysis; the defaults are the paper's values."""

    pooling: PoolingSettings = field(default_factory=PoolingSettings)
    states: StateSettings = field(default_factory=StateSettings)
    strings: StringSettings = field(default_factory=StringSettings)
    consensus: ConsensusSettings = field(default_factory=ConsensusSettings)

    def with_overrides(
        self,
        *,
        min_ess: float | None = None,
        sigma: float | None = None,
        min_state_ess: float | None = None,
    ) -> LandscapeSettings:
        """A copy with another support threshold, kernel width or state threshold (``None`` keeps the value)."""
        pooling = replace(
            self.pooling,
            min_ess=self.pooling.min_ess if min_ess is None else min_ess,
            sigma=self.pooling.sigma if sigma is None else sigma,
        )
        states = replace(
            self.states,
            min_state_ess=self.states.min_state_ess if min_state_ess is None else min_state_ess,
        )
        return replace(self, pooling=pooling, states=states)

    def as_document(self) -> dict[str, Any]:
        """The ``settings`` entry of a reading's document (the names the stored documents use)."""
        p, s, g = self.pooling, self.states, self.strings
        return {
            "SIGMA": p.sigma, "MIN_ESS": p.min_ess, "METHOD_ESS": p.method_ess, "MAX_UNC": p.max_unc,
            "IID_MIN": p.iid_min, "IID_VERIFY": p.iid_verify, "IID_Z": p.iid_z, "IID_DELTA": p.iid_delta,
            "MIN_STATE_ESS": s.min_state_ess, "MERGE": s.merge, "PROM": g.prom, "ALIGN": g.align,
            "CURV_Z": g.curv_z, "FD_RATIO": g.fd_ratio, "FLAT_BAND": g.flat_band, "FLAT_LEN": g.flat_len,
            "N_BOOT": p.n_boot, "PERSIST": s.persist,
        }


@dataclass(frozen=True)
class ComparisonSettings:
    """Exploration and exploitation scores of the cells of a target (:mod:`tps_cofolding.analysis.coverage`,
    :mod:`tps_cofolding.analysis.accuracy`).

    Attributes
    ----------
    n_bins :
        Bins per axis of the scoring grid, laid over a fixed extent of the plane.
    threshold :
        The support holds the bins whose pooled landscape lies within this of its minimum.
    sigma :
        Width in bins of the Gaussian that smooths a cell's weighted histogram before it is compared.
    min_reference :
        Effective samples the cells of the reference must hold in a bin, summed, for the bin to be scored.
    min_cell :
        Effective samples every cell of the target must hold in a bin at its last round for the bin to be scored.
    cap :
        Largest deviation of ``F`` counted for one bin; a bin of the domain without an estimate counts this much.
    weighted :
        Weight the bins of the error by the reference probability (the paper gives every bin equal weight).
    n_points, first_round :
        The curves are evaluated at up to ``n_points`` rounds spaced geometrically from ``first_round`` to the
        last round.
    min_samples :
        Fewest kept samples for a cell (and for one of its rounds) to be scored.
    min_estimated :
        Fewest bins of the domain that must hold an estimate for an error to be reported.
    """

    n_bins: int = 120
    threshold: float = 25.0
    sigma: float = 1.5
    min_reference: float = 20.0
    min_cell: float = 5.0
    cap: float = 5.0
    weighted: bool = False
    n_points: int = 14
    first_round: int = 3
    min_samples: int = 50
    min_estimated: int = 3


@dataclass(frozen=True)
class ConvergenceSettings:
    """Chances of basins followed over the rounds of a cell (:func:`tps_cofolding.analysis.accuracy.basin_convergence`).

    Attributes
    ----------
    n_points :
        Rounds at which the cell is replayed, evenly spaced up to its last round.
    n_blocks, n_boot :
        Blocks of consecutive rounds and replicates of the block bootstrap.
    final_seed :
        Seed of the bootstrap at the last round (at an earlier round the seed is the round itself).
    band :
        Lower and upper quantile of the bootstrap band.
    min_samples :
        Fewest kept samples at a round for it to be scored.
    min_reference :
        Samples the independent draws must hold in a basin for their estimate to serve as the reference.
    tolerance :
        A cell has converged once its estimate stays within this of the reference.
    min_basin_samples, min_chance :
        An effective number of independent samples is reported for a basin holding at least this many samples
        and a chance (and its complement) above ``min_chance``.
    """

    n_points: int = 60
    n_blocks: int = 20
    n_boot: int = 300
    final_seed: int = 7
    band: tuple[float, float] = (0.16, 0.84)
    min_samples: int = 20
    min_reference: int = 20
    tolerance: float = 0.5
    min_basin_samples: int = 10
    min_chance: float = 1e-4


@dataclass(frozen=True)
class ScalingSettings:
    """Fit windows and constants of the scaling laws (:mod:`tps_cofolding.analysis.scaling`).

    Attributes
    ----------
    x_min :
        Local exponents are least-squares slopes over the points of a cell with at least this much compute, in
        equivalent rounds of independent generation.
    windows :
        The windows whose exponents are tabulated beside it, as ``(label, low, high)``; ``None`` for the low end
        means a tenth of the cell's last compute (its last decade) and ``None`` for the high end no limit.
    min_points :
        Fewest points of a fit.
    budget :
        Compute at which coverage and error of the methods are compared (the trade-off).
    coverage_window, error_window :
        Windows over which the prefactors of the guides ``C = a t^(d_s/4)`` and ``eps = b t^(-1/2)`` are fitted to
        the medians over targets.
    grid :
        The compute grid of the medians over targets, as ``(low, high, points)`` of a geometric sequence.
    biased_dimensions :
        Number of collective variables the bias acts on, ``d_s``.
    biasfactor :
        The bias factor ``gamma`` of the well-tempered bias.
    kt_kj_mol :
        ``kT`` of the bias in kJ/mol, the unit of its barrier parameter.
    height_diffusion :
        Diffusion coefficient ``D_u`` of the height of a walker, per round.
    marks :
        Compute at which the parts of a local exponent are tabulated.
    reach :
        A measured coverage has reached its ceiling at the first round where it is this fraction of it.
    floor_from_round :
        The error floor of a reference is fitted to the points of the independent draws from this round on.
    """

    x_min: float = 30.0
    windows: tuple[tuple[str, float | None, float | None], ...] = (
        ("x>=30", 30.0, None), ("x>=100", 100.0, None), ("x>=300", 300.0, None), ("last decade", None, None),
    )
    min_points: int = 3
    budget: float = 1000.0
    coverage_window: tuple[float, float] = (30.0, 300.0)
    error_window: tuple[float, float] = (30.0, 2000.0)
    grid: tuple[float, float, int] = (1.0, 3000.0, 100)
    biased_dimensions: int = 2
    biasfactor: float = 10.0
    kt_kj_mol: float = 2.49434
    height_diffusion: float = 0.3
    marks: tuple[float, ...] = (3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
    reach: float = 0.9
    floor_from_round: int = 300


@dataclass(frozen=True)
class WalkSettings:
    """Measurements on the walkers of a cell, one record per walker and round
    (:mod:`tps_cofolding.analysis.first_passage`).

    Attributes
    ----------
    block :
        A bin of the walk is a block of ``block`` by ``block`` cells of the scoring grid (the area of the
        smoothing kernel).
    block_share :
        A block belongs to the domain when at least this share of its cells does.
    skip_fraction :
        The first ``1 / skip_fraction`` of the rounds is left out (the walk is watched once it is stationary).
    batch_lengths :
        Lengths in rounds of the batches of the batch-means variance.
    max_lag, n_lags :
        Autocorrelations and returns are measured at up to ``n_lags`` lags spaced geometrically from 1 to
        ``max_lag``, and only at lags below half the record.
    lags_reported :
        Lags whose values are reported one by one.
    levels :
        Heights whose crossing times are measured.
    height_bin, height_max :
        Bin width and upper end of the histogram of heights.
    height_sigma :
        Width in bins of the Gaussian that smooths the pooled density before heights are read from it.
    diffusion_lags :
        Lags in rounds at which the diffusion coefficient of the height is measured.
    diffusion_ranges :
        Ranges of height in which it is measured separately, where they hold more than ``diffusion_min``
        increments.
    burnin_fraction :
        Burn-in fraction of the estimator whose error the walk is compared with.
    min_round :
        Rounds below this are left out of that comparison.
    count_widths :
        Cell sides, in standard deviations of the independent draws, at which distinct cells are counted.
    count_windows :
        Windows of rounds over which the exponent of that count is fitted.
    count_rounds :
        The rounds at which it is counted, as ``(last, points)`` of a geometric sequence from 1.
    """

    block: int = 5
    block_share: float = 0.5
    skip_fraction: int = 3
    batch_lengths: tuple[int, ...] = (250, 1000)
    max_lag: int = 2500
    n_lags: int = 70
    lags_reported: tuple[int, ...] = (1, 10, 100, 1000)
    levels: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0, 6.0, 8.0)
    height_bin: float = 0.25
    height_max: float = 40.0
    height_sigma: float = 1.0
    diffusion_lags: tuple[int, ...] = (1, 10, 50)
    diffusion_ranges: tuple[tuple[float, float], ...] = ((0, 3), (3, 6), (6, 10), (10, 30))
    diffusion_min: int = 1000
    burnin_fraction: float = 0.4
    min_round: int = 20
    count_widths: tuple[float, ...] = (1.0, 0.5)
    count_windows: tuple[tuple[float, float], ...] = ((10, 70), (70, 700))
    count_rounds: tuple[int, int] = (7000, 70)


@dataclass(frozen=True)
class WalkModelSettings:
    """The Gaussian model of the shooting move under a flattening bias (:mod:`tps_cofolding.analysis.walk_model`).

    Attributes
    ----------
    dimensions :
        Number of collective variables ``d``; they are standard normal under the model.
    walkers, rounds, burn :
        Walkers, rounds, and the rounds left out before a stationary record starts.
    biasfactor, barrier :
        The converged well-tempered bias: ``g(u) = u / biasfactor`` below ``barrier / (1 - 1 / biasfactor)`` and
        ``u - barrier`` above, with ``u`` the height.
    data_variance :
        Variance ``v`` of the data along a collective variable; the share of it still undecided at noise level
        ``sigma`` is ``sigma^2 / (v + sigma^2)``.
    correlation :
        Correlation ``rho`` of a refreshed component with its old value.
    mode :
        ``edm``: the noise level of a move is drawn as in training; ``single``: every move refreshes everything.
    p_mean, p_std, sigma_data :
        The distribution of that noise level, ``sigma = sigma_data exp(p_mean + p_std z)``.
    n_levels, sigma_max, sigma_min, rho_levels :
        The ladder of noise levels of the sampler.
    cap, n_cells :
        Coverage is counted on cubic cells of the region ``u <= cap``, sized to give about ``n_cells`` of them.
    n_marks :
        Rounds at which coverage is recorded, spaced geometrically.
    cell_width, domain_height :
        Side of the cells of a stationary record, and the height up to which a cell is scored.
    seed :
        Seed of the random stream.
    """

    dimensions: int = 2
    walkers: int = 143
    rounds: int = 6000
    burn: int = 4000
    biasfactor: float = 10.0
    barrier: float = 16.04
    data_variance: float = 4.0
    correlation: float = 0.8
    mode: str = "edm"
    p_mean: float = -1.2
    p_std: float = 1.5
    sigma_data: float = 16.0
    n_levels: int = 200
    sigma_max: float = 160.0
    sigma_min: float = 0.0064
    rho_levels: float = 7.0
    cap: float = 25.0
    n_cells: int = 5000
    n_marks: int = 60
    cell_width: float = 0.5
    domain_height: float = 3.0
    seed: int = 0


@dataclass(frozen=True)
class ContactSettings:
    """Steric clashes between heavy atoms (:mod:`tps_cofolding.analysis.structure_features`).

    Attributes
    ----------
    radii :
        Van der Waals radius of every element, in angstrom.
    polar :
        Elements whose pairs are not counted: two polar atoms approach each other in hydrogen bonds.
    overlap :
        Two atoms clash when they overlap by more than this, in angstrom.
    min_separation :
        Only atoms whose residues lie at least this many apart in the chain are compared.
    chain_break, chain_break_share :
        Consecutive C-alpha atoms farther apart than ``chain_break`` (angstrom) are a break of the chain; a
        structure in which more than ``chain_break_share`` of the pairs are broken is a torn chain, which is no
        conformation of the molecule.
    """

    radii: dict[str, float] = field(default_factory=lambda: {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80})
    polar: tuple[str, ...] = ("N", "O")
    overlap: float = 0.4
    min_separation: int = 2
    chain_break: float = 4.6
    chain_break_share: float = 0.02


@dataclass(frozen=True)
class SectionSettings:
    """The landscape of a section through the samples of one cell on a fixed grid
    (:mod:`tps_cofolding.analysis.sections`).

    Attributes
    ----------
    sigma :
        Width of the Gaussian kernel, in bins.
    min_ess :
        A bin is supported when the kernel holds at least this many effective samples.
    independent_min_ess :
        The same threshold for independent draws read alone, whose rare regions hold few but unbiased samples.
    """

    sigma: float = 2.0
    min_ess: float = 5.0
    independent_min_ess: float = 0.3


@dataclass(frozen=True)
class ExtensionSettings:
    """A string continued from a state to a marked point that is not a minimum
    (:mod:`tps_cofolding.analysis.string_extension`).

    Attributes
    ----------
    descent_step :
        Longest step of the steepest descent from the mark, in bins (shorter where the gradient is below one
        per bin).
    descent_max_steps, descent_gradient :
        The descent stops after this many steps, or where the gradient falls below ``descent_gradient``.
    rise_tolerance :
        The landscape must rise along the continued string; a fall of less than this between two images is
        allowed.
    within_bins :
        The continued string must stay within this many bins of the line of descent, and the descent must end
        this close to the state.
    """

    descent_step: float = 0.02
    descent_max_steps: int = 200000
    descent_gradient: float = 1e-4
    rise_tolerance: float = 1e-3
    within_bins: float = 0.5


@dataclass(frozen=True)
class SpreadingSettings:
    """The landscape along a score that takes discrete levels (:mod:`tps_cofolding.analysis.spreading`).

    Attributes
    ----------
    cutoff :
        A residue belongs to the pocket of a sample when one of its heavy atoms lies within this distance of a
        heavy atom of the ligand, in angstrom.
    sigma :
        Width of the Gaussian kernel that smooths the histogram afterwards, in bins.
    fraction :
        Every sample is spread along the score over this fraction of its own step (one count of the coverage).
    kernel :
        ``"box"``: uniformly over that width; ``"gauss"``: by a Gaussian with that standard deviation.
    soft_widths :
        Widths in angstrom of the logistic switching functions for which a smooth coverage is also computed.
    persistence, persistence_below :
        A minimum of a surface is counted when it lies at least ``persistence`` below the level at which its
        basin joins a deeper one and not above ``persistence_below``.
    prominence :
        A minimum of a profile along the score is counted when it lies at least this far below the lower of its
        two flanking maxima.
    """

    cutoff: float = 6.0
    sigma: float = 2.0
    fraction: float = 1.0
    kernel: str = "box"
    soft_widths: tuple[float, ...] = (0.25, 0.5)
    persistence: float = 1.0
    persistence_below: float = 16.0
    prominence: float = 1.0


@dataclass(frozen=True)
class HandednessSettings:
    """Handedness of stereocentres and sides of double bonds read from coordinates
    (:mod:`tps_cofolding.analysis.handedness`).

    Attributes
    ----------
    cis_below :
        A double bond is cis when the dihedral of its two heavy substituents is below this in magnitude, in
        degrees.
    bond_length :
        Two heavy atoms closer than this are bonded when neighbours are read from coordinates, in angstrom.
    """

    cis_below: float = 90.0
    bond_length: float = 1.95


@dataclass(frozen=True)
class DrawnSurfaceSettings:
    """The landscape a figure draws for a target sampled by several methods
    (:mod:`tps_cofolding.analysis.drawn_surface`).

    Attributes
    ----------
    takeover :
        Effective number of independent draws in a bin at which the drawn surface is half that of the
        independent draws.
    sigma :
        Width in bins of the Gaussian that smooths the weight of the independent draws.
    """

    takeover: float = 1.0
    sigma: float = 2.0


@dataclass(frozen=True)
class ReferenceSettings:
    """An ensemble against reference structures (:mod:`tps_cofolding.analysis.reference_structures`).

    Attributes
    ----------
    n_blocks :
        Blocks of rounds the moments are accumulated in; the bootstrap resamples these blocks.
    chunk :
        Structures read and superposed at a time.
    rmsd_bin, rmsd_max :
        Width and upper end of the bins of the RMSD histograms, in angstrom; larger values fall in the last bin.
    n_boot :
        Bootstrap replicates for the interval of a correlation.
    n_random_directions :
        Directions drawn at random as the control of the share of a fluctuation along a reference change.
    """

    n_blocks: int = 20
    chunk: int = 2048
    rmsd_bin: float = 0.05
    rmsd_max: float = 40.0
    n_boot: int = 400
    n_random_directions: int = 2000


@dataclass(frozen=True)
class DepositedSettings:
    """Generated structures against deposited structures (:mod:`tps_cofolding.analysis.deposited_structures`).

    Attributes
    ----------
    min_cover :
        Share of the residues of the core, and of an element, that a chain must resolve and map to be compared.
    min_length :
        Chains with fewer residues are left out.
    gap_open, gap_extend :
        Gap scores of the global alignment (BLOSUM62) that maps a chain to the model.
    min_pocket_pairs :
        Aligned pocket residues a chain needs for a superposition on a pocket.
    pocket_outlier :
        Aligned pocket residues further apart than this after a first superposition are dropped, in angstrom.
    cover_radius :
        An atom of a pose is covered by a deposited ligand that has an atom within this distance, in angstrom.
    """

    min_cover: float = 0.7
    min_length: int = 30
    gap_open: float = -10.0
    gap_extend: float = -0.5
    min_pocket_pairs: int = 8
    pocket_outlier: float = 3.0
    cover_radius: float = 1.5


__all__ += ["DepositedSettings", "ReferenceSettings"]


@dataclass(frozen=True)
class HollowSettings:
    """Strings to the shallow hollows of a landscape (:mod:`tps_cofolding.analysis.shallow_hollows`).

    Attributes
    ----------
    min_methods :
        A hollow is connected when at least this many methods reproduce it.
    min_ridge :
        The top of the string must stand at least this far above its higher end; below that the hollow is flat
        land and stays merged.
    same_state_bins :
        A hollow within this many bins of a state is that state.
    same_saddle_bins :
        A transition state within this many bins of one already on another string is that saddle.
    """

    min_methods: int = 3
    min_ridge: float = 0.5
    same_state_bins: float = 3.0
    same_saddle_bins: float = 1.0


@dataclass(frozen=True)
class RouteSettings:
    """The route through the states of a landscape (:mod:`tps_cofolding.analysis.routes`).

    Attributes
    ----------
    f_max :
        States above this value of the landscape are left off the route.
    same_flat_bins :
        An intermediate within this many bins of a mark that is already on the route is the same flat stretch
        reached by another string and is not marked again.
    overlap_bins :
        Images of a branch within this many bins of a stretch that earlier paths walked are shared with it.
    min_overlap_images :
        A shared run shorter than this that does not touch an end of the string is a crossing, not a shared
        stretch.
    max_marks :
        A route with more marks than this is thinned to its states.
    """

    f_max: float = 20.0
    same_flat_bins: float = 3.0
    overlap_bins: float = 2.5
    min_overlap_images: int = 3
    max_marks: int = 10


@dataclass(frozen=True)
class OverlapSettings:
    """Heavy atoms of different residues that lie too close (:mod:`tps_cofolding.analysis.close_contacts`).

    Attributes
    ----------
    overlap :
        Two heavy atoms of different residues closer than this overlap, in angstrom.
    contact :
        A residue is in contact with a partner when one of its heavy atoms lies within this distance of a
        heavy atom of the partner, in angstrom.
    """

    overlap: float = 1.80
    contact: float = 4.0


__all__ += ["HollowSettings", "OverlapSettings", "RouteSettings"]

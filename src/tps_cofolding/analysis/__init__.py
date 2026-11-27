"""From the files of a run to the landscape of the model, its states and the paths between them.

One cell (one run of one method on one target):

:mod:`~tps_cofolding.analysis.cell`
    find and read the files of one run: its newest CV dump as arrays, the plane named by its campaign, its
    journals and restart state, and the kind of run it is;
:mod:`~tps_cofolding.analysis.weights`
    weights that take the stored samples back to the unbiased model distribution (uniform, self-normalised
    importance sampling with the bias before each draw, MBAR over the epochs of a moving bias), after burn-in;
    :func:`load_cell` does all of it for one run folder;
:mod:`~tps_cofolding.analysis.surfaces`
    the landscape ``F = -ln(p / p_max)`` of the weighted samples on a plane of two collective variables, the
    axis ranges and the bootstrap error.

All cells of a target:

:mod:`~tps_cofolding.analysis.pooling`
    the pooled surface of several cells with its two layers (supported by independent draws, biased only), its
    uncertainty and its support;
:mod:`~tps_cofolding.analysis.states`
    states: true minima refined on a spline, the merge rule, persistence over bootstrap surfaces, watershed
    basins and neighbouring states;
:mod:`~tps_cofolding.analysis.strings`
    the valley route and the zero-temperature string between neighbouring minima, and the reading of the
    profile along it (transition states, intermediates, plateaus);
:mod:`~tps_cofolding.analysis.readings`
    the three together for one surface: a reading;
:mod:`~tps_cofolding.analysis.consensus`
    the states and transition states that the methods' own readings agree on, and the merge of two scales;
:mod:`~tps_cofolding.analysis.populations`
    chances of basins and of regions, with their errors;
:mod:`~tps_cofolding.analysis.representatives`
    which model structures stand for a state or a point on a string;
:mod:`~tps_cofolding.analysis.ensembles`, :mod:`~tps_cofolding.analysis.mark_structures`
    the stored structures of a run, and the structure at every state and marked point of the strings of a landscape;
:mod:`~tps_cofolding.analysis.structure_features`, :mod:`~tps_cofolding.analysis.sections`
    further coordinates read off the stored structures (ring centroids, dihedrals, faces, clashes), and the
    landscape of a section through a cell's samples with the pass between two of its wells;
:mod:`~tps_cofolding.analysis.string_extension`
    a string continued from a state to a marked point that is not a minimum;
:mod:`~tps_cofolding.analysis.drawn_surface`
    the one landscape a figure draws for a target sampled by several methods;
:mod:`~tps_cofolding.analysis.spreading`
    the landscape along a score that takes discrete levels, every sample spread over one count;
:mod:`~tps_cofolding.analysis.handedness`
    handedness of the stereocentres of a generated ligand, read from its coordinates;
:mod:`~tps_cofolding.analysis.settings`, :mod:`~tps_cofolding.analysis.documents`
    the thresholds of all of the above, and the typed form of the documents they produce.
:mod:`~tps_cofolding.analysis.shallow_hollows`
    a string to every hollow that several methods reproduce but that merged into a deeper state;
:mod:`~tps_cofolding.analysis.routes`
    the route through the states of a landscape: one walk along its strings, every branch a path of its own;
:mod:`~tps_cofolding.analysis.rigid_motion`
    how one part of a structure turns against another between two structures, and the RMSD of an ensemble to
    a reference after superposition;
:mod:`~tps_cofolding.analysis.close_contacts`
    heavy atoms of different residues that overlap, and the residues in contact with a partner.

The methods compared (how fast each explores, how accurately each estimates):

:mod:`~tps_cofolding.analysis.coverage`
    exploration: the scoring grid, the support of the pooled landscape, the coverage of a cell over its rounds
    and the history of a cell that both scores are computed from;
:mod:`~tps_cofolding.analysis.accuracy`
    exploitation: the error of a cell's landscape against the reference pooled from the other cells, the
    trade-off of the methods at equal compute and its front, and the chances of basins followed over rounds;
:mod:`~tps_cofolding.analysis.compute`
    compute on a scale common to all methods: equivalent rounds of independent generation;
:mod:`~tps_cofolding.analysis.scaling`
    the scaling laws of coverage and error (independent generation, a converged bias and its ceiling, the
    kinetic law, the first-passage law of the error, the memory time) and the fits that test them;
:mod:`~tps_cofolding.analysis.first_passage`
    the same laws measured on the walkers: first-passage times, occupation numbers, memory;
:mod:`~tps_cofolding.analysis.walk_model`
    a Gaussian model of the shooting move under a flattening bias, with no fitted parameter;
:mod:`~tps_cofolding.analysis.ladder`
    MBAR over the replicas of a composite run with their path weights.

Only the entry points of these modules are exported here; the rest is used from the module.

A landscape from a run folder::

    from tps_cofolding.analysis import bin_edges, load_cell, mass_range, surface

    cell = load_cell(run_dir, campaign_yaml)
    xy, w = cell.on_plane(), cell.weights
    low, high = mass_range([xy], [w])
    F = surface(xy, w, bin_edges(low[0], high[0]), bin_edges(low[1], high[1])).landscape

States and paths of a target from its cells::

    from tps_cofolding.analysis import full_extent, plane_cell, read_landscape

    cells = [plane_cell(method, c.on_plane(), c.log_weights, c.round) for method, c in loaded.items()]
    reading = read_landscape(cells, full_extent(cells))
    for state in reading.document.states:
        print(state.id, state.xy, state.F, state.population_pooled)
"""
from tps_cofolding.analysis.cell import (
    KINDS,
    CVDump,
    PlaneSpec,
    SampleArrays,
    bias_scale_by_replica,
    cell_kind,
    checkpoint_generations,
    deposit_journal_path,
    frozen_before_burnin,
    newest_cv_dump,
    newest_state,
    plane_columns,
    plane_spec,
    read_campaign,
    read_cv_dump,
    read_deposit_journal,
    read_multithermal_journal,
    read_sample_table,
    rows_as_arrays,
)
from tps_cofolding.analysis.surfaces import (
    Surface,
    SurfaceError,
    bin_edges,
    bootstrap_error,
    extent_range,
    mass_range,
    round_blocks,
    surface,
    weighted_quantile,
)
from tps_cofolding.analysis.weights import (
    ESTIMATORS,
    CellRows,
    CellSamples,
    EpochMBARUnavailable,
    EpochStates,
    PreDepositReport,
    burnin_mask,
    effective_sample_size,
    epoch_mbar_log_weights,
    find_live_bank,
    load_cell,
    load_cell_rows,
    opes_epoch_states,
    pre_deposit_rows,
    snis_log_weights,
    uniform_log_weights,
)

from tps_cofolding.analysis.accuracy import (
    BasinConvergence,
    CellScores,
    TargetScores,
    TradeOff,
    basin_convergence,
    pareto_front,
    score_target,
    trade_off,
)
from tps_cofolding.analysis.compute import cumulative_hours, equivalent_rounds, round_times
from tps_cofolding.analysis.consensus import candidates, cluster, consensus, merge_scales
from tps_cofolding.analysis.coverage import (
    CellHistory,
    cell_history,
    coverage_curve,
    first_visits,
    grid_index,
    pooled_landscape,
    scoring_rounds,
)
from tps_cofolding.analysis.documents import (
    OMIT,
    CellSummary,
    Consensus,
    Intermediate,
    Plateau,
    Reading,
    Record,
    ShallowHollow,
    State,
    StringPath,
    TransitionState,
    plain,
)
from tps_cofolding.analysis.first_passage import (
    error_from_walk,
    first_passage_stationary,
    height_walk,
    memory_time,
    occupation_walk,
)
from tps_cofolding.analysis.ladder import (
    LadderStates,
    ladder_mbar_log_weights,
    ladder_reduced_potentials,
    ladder_states,
    load_ladder_cell,
)
from tps_cofolding.analysis.pooling import (
    INDEPENDENT,
    PlaneCell,
    PooledSurface,
    RawPooled,
    bootstrap_surfaces,
    core_extent,
    full_extent,
    plane_cell,
    pooled_surface,
    raw_pooled,
    resample_cell,
)
from tps_cofolding.analysis.populations import (
    Chance,
    WeightedChance,
    basin_chances,
    basin_mass,
    block_bootstrap_chances,
    count_chance,
    interval,
    labels_of_samples,
    weighted_chance,
    weighted_populations,
)
from tps_cofolding.analysis.readings import LandscapeReading, read_landscape, read_layer, read_surface
from tps_cofolding.analysis.representatives import (
    RepresentativeSettings,
    choose_representative,
    draws_near,
    marks_of,
    medoid,
    same_conformations,
    superposed_max_displacement,
    superposed_rmsd,
)
from tps_cofolding.analysis.scaling import (
    biased_density,
    coverage_law,
    coverage_law_exponent,
    error_law,
    exponent_parts,
    fit_error_floor,
    local_exponents,
    power_law_slope,
)
from tps_cofolding.analysis.settings import (
    ComparisonSettings,
    ConsensusSettings,
    ContactSettings,
    ConvergenceSettings,
    DrawnSurfaceSettings,
    ExtensionSettings,
    HandednessSettings,
    LandscapeSettings,
    PoolingSettings,
    ScalingSettings,
    SectionSettings,
    SpreadingSettings,
    StateSettings,
    StringSettings,
    WalkModelSettings,
    WalkSettings,
)
from tps_cofolding.analysis.states import (
    SplineField,
    curvatures_agree,
    fd_hessian,
    find_states,
    grid_minima,
    hollow_persistence,
    minimax_level,
    neighbours,
    significant,
    watershed,
)
from tps_cofolding.analysis.strings import (
    NoRoute,
    StringProfile,
    bottleneck_level,
    classify_profile,
    dedupe_transition_states,
    free_string,
    maximum_persistence,
    prominence,
    relax_string,
    resample_equal_arc,
    valley_route,
)
from tps_cofolding.analysis.walk_model import simulate_coverage, simulate_stationary
from tps_cofolding.analysis.drawn_surface import drawn_surface
from tps_cofolding.analysis.ensembles import ENSEMBLE_FILE, TerminalEnsemble, dumped_structures, npz_member
from tps_cofolding.analysis.handedness import (
    DoubleBond,
    Stereocentre,
    audit_draws,
    bonded_neighbours,
    reference_handedness,
    sign_census,
    signed_volumes,
    stereo_geometry,
)
from tps_cofolding.analysis.mark_structures import EnsembleCell, PickedMark, atom_sets, pick_mark_structures, select_atoms
from tps_cofolding.analysis.sections import Section, basin_below, lowest_in_box, lowest_pass, section_surface, two_wells
from tps_cofolding.analysis.spreading import (
    SpreadLandscape,
    coverage_steps,
    persistent_minima,
    plain_surface,
    residue_ligand_distances,
    spread_landscape,
    spread_surface,
)
from tps_cofolding.analysis.string_extension import (
    StringExtension,
    central_structure,
    extend_string,
    extension_edge,
    mark_levels,
    reading_field,
)

__all__ = [
    "BasinConvergence",
    "CVDump",
    "CellHistory",
    "CellRows",
    "CellSamples",
    "CellScores",
    "CellSummary",
    "Chance",
    "ComparisonSettings",
    "Consensus",
    "ConsensusSettings",
    "ContactSettings",
    "ConvergenceSettings",
    "DoubleBond",
    "DrawnSurfaceSettings",
    "ENSEMBLE_FILE",
    "ESTIMATORS",
    "EnsembleCell",
    "EpochMBARUnavailable",
    "EpochStates",
    "ExtensionSettings",
    "HandednessSettings",
    "INDEPENDENT",
    "Intermediate",
    "KINDS",
    "LadderStates",
    "LandscapeReading",
    "LandscapeSettings",
    "NoRoute",
    "OMIT",
    "PickedMark",
    "PlaneCell",
    "PlaneSpec",
    "Plateau",
    "PooledSurface",
    "PoolingSettings",
    "PreDepositReport",
    "RawPooled",
    "Reading",
    "Record",
    "RepresentativeSettings",
    "SampleArrays",
    "ScalingSettings",
    "Section",
    "SectionSettings",
    "ShallowHollow",
    "SplineField",
    "SpreadLandscape",
    "SpreadingSettings",
    "State",
    "StateSettings",
    "Stereocentre",
    "StringExtension",
    "StringPath",
    "StringProfile",
    "StringSettings",
    "Surface",
    "SurfaceError",
    "TargetScores",
    "TerminalEnsemble",
    "TradeOff",
    "TransitionState",
    "WalkModelSettings",
    "WalkSettings",
    "WeightedChance",
    "atom_sets",
    "audit_draws",
    "basin_below",
    "basin_chances",
    "basin_convergence",
    "basin_mass",
    "bias_scale_by_replica",
    "biased_density",
    "bin_edges",
    "block_bootstrap_chances",
    "bonded_neighbours",
    "bootstrap_error",
    "bootstrap_surfaces",
    "bottleneck_level",
    "burnin_mask",
    "candidates",
    "cell_history",
    "cell_kind",
    "central_structure",
    "checkpoint_generations",
    "choose_representative",
    "classify_profile",
    "cluster",
    "consensus",
    "core_extent",
    "count_chance",
    "coverage_curve",
    "coverage_law",
    "coverage_law_exponent",
    "coverage_steps",
    "cumulative_hours",
    "curvatures_agree",
    "dedupe_transition_states",
    "deposit_journal_path",
    "drawn_surface",
    "draws_near",
    "dumped_structures",
    "effective_sample_size",
    "epoch_mbar_log_weights",
    "equivalent_rounds",
    "error_from_walk",
    "error_law",
    "exponent_parts",
    "extend_string",
    "extension_edge",
    "extent_range",
    "fd_hessian",
    "find_live_bank",
    "find_states",
    "first_passage_stationary",
    "first_visits",
    "fit_error_floor",
    "free_string",
    "frozen_before_burnin",
    "full_extent",
    "grid_index",
    "grid_minima",
    "height_walk",
    "hollow_persistence",
    "interval",
    "labels_of_samples",
    "ladder_mbar_log_weights",
    "ladder_reduced_potentials",
    "ladder_states",
    "load_cell",
    "load_cell_rows",
    "load_ladder_cell",
    "local_exponents",
    "lowest_in_box",
    "lowest_pass",
    "mark_levels",
    "marks_of",
    "mass_range",
    "maximum_persistence",
    "medoid",
    "memory_time",
    "merge_scales",
    "minimax_level",
    "neighbours",
    "newest_cv_dump",
    "newest_state",
    "npz_member",
    "occupation_walk",
    "opes_epoch_states",
    "pareto_front",
    "persistent_minima",
    "pick_mark_structures",
    "plain",
    "plain_surface",
    "plane_cell",
    "plane_columns",
    "plane_spec",
    "pooled_landscape",
    "pooled_surface",
    "power_law_slope",
    "pre_deposit_rows",
    "prominence",
    "raw_pooled",
    "read_campaign",
    "read_cv_dump",
    "read_deposit_journal",
    "read_landscape",
    "read_layer",
    "read_multithermal_journal",
    "read_sample_table",
    "read_surface",
    "reading_field",
    "reference_handedness",
    "relax_string",
    "resample_cell",
    "resample_equal_arc",
    "residue_ligand_distances",
    "round_blocks",
    "round_times",
    "rows_as_arrays",
    "same_conformations",
    "score_target",
    "scoring_rounds",
    "section_surface",
    "select_atoms",
    "sign_census",
    "signed_volumes",
    "significant",
    "simulate_coverage",
    "simulate_stationary",
    "snis_log_weights",
    "spread_landscape",
    "spread_surface",
    "stereo_geometry",
    "superposed_max_displacement",
    "superposed_rmsd",
    "surface",
    "trade_off",
    "two_wells",
    "uniform_log_weights",
    "valley_route",
    "watershed",
    "weighted_chance",
    "weighted_populations",
    "weighted_quantile",
]

# -- the model against reference structures, deposited structures and measured equilibria (see the three modules)
from tps_cofolding.analysis.deposited_structures import (
    chain_against_states,
    closest_chains,
    nearest_chain,
    nearest_summary,
    pocket_frame,
    read_ca_chain,
    sequence_map,
    site_distances,
    state_census,
    wilson_interval,
)
from tps_cofolding.analysis.measured_equilibria import (
    cycle_engaged_fraction,
    penalty_of_population,
    region_bound,
    two_state_unfolding,
)
from tps_cofolding.analysis.reference_structures import (
    MomentAccumulator,
    ReferenceState,
    ResidueMoments,
    block_moments,
    block_of_round,
    displaced_chances,
    element_rmsds,
    flexibility,
    histogram_quantiles,
    label_table,
    reference_displacement,
    residue_profile,
    residues_of,
    share_along_change,
    superpose_each,
    superposition,
    superpositions,
)
from tps_cofolding.analysis.settings import DepositedSettings, ReferenceSettings

__all__ += [
    "DepositedSettings",
    "MomentAccumulator",
    "ReferenceSettings",
    "ReferenceState",
    "ResidueMoments",
    "block_moments",
    "block_of_round",
    "chain_against_states",
    "closest_chains",
    "cycle_engaged_fraction",
    "displaced_chances",
    "element_rmsds",
    "flexibility",
    "histogram_quantiles",
    "label_table",
    "nearest_chain",
    "nearest_summary",
    "penalty_of_population",
    "pocket_frame",
    "read_ca_chain",
    "reference_displacement",
    "region_bound",
    "residue_profile",
    "residues_of",
    "sequence_map",
    "share_along_change",
    "site_distances",
    "state_census",
    "superpose_each",
    "superposition",
    "superpositions",
    "two_state_unfolding",
    "wilson_interval",
]

# -- the EF-Tu study: hollows, routes, rigid motions, close contacts (see the four modules)
from tps_cofolding.analysis.close_contacts import chain_links, overlapping_pairs, residues_in_contact
from tps_cofolding.analysis.rigid_motion import (
    BodyMotion,
    RigidTurn,
    best_fit,
    body_motion,
    mean_structure,
    rigid_turn,
    rmsd_to_reference,
    rotation_angle,
    screw_axis,
    superpose,
)
from tps_cofolding.analysis.routes import continuous_route, independent_paths, shared_images, state_numbers, thin_route, walk_states
from tps_cofolding.analysis.settings import HollowSettings, OverlapSettings, RouteSettings
from tps_cofolding.analysis.shallow_hollows import HollowOutcome, connect_shallow_hollows

__all__ += [
    "BodyMotion",
    "HollowOutcome",
    "HollowSettings",
    "OverlapSettings",
    "RigidTurn",
    "RouteSettings",
    "best_fit",
    "body_motion",
    "chain_links",
    "connect_shallow_hollows",
    "continuous_route",
    "independent_paths",
    "mean_structure",
    "overlapping_pairs",
    "residues_in_contact",
    "rigid_turn",
    "rmsd_to_reference",
    "rotation_angle",
    "screw_axis",
    "shared_images",
    "state_numbers",
    "superpose",
    "thin_route",
    "walk_states",
]

# Analysis

`tps_cofolding.analysis` turns the files of runs into the landscape of the model on a plane of two collective
variables, its states, the strings between them, the chances of regions, and the scores by which the methods are
compared. It needs only the core dependencies; the functions that read structures need the `structures` extra.
The thresholds of every step are fields of frozen dataclasses in `tps_cofolding.analysis.settings`, with the
paper's values as defaults. What is particular to the paper's targets (cell lists, state marks, regions) is in
`reproduce/paper_analysis/tps_cofolding_paper`, which uses this package.

## One run

```python
from tps_cofolding.analysis import bin_edges, load_cell, mass_range, surface

cell = load_cell(run_dir, campaign_yaml)        # kept samples and their weights towards the unbiased model
xy, w = cell.on_plane(), cell.weights          # (n, 2) positions on the campaign's plane, and their weights
low, high = mass_range([xy], [w])
result = surface(xy, w, bin_edges(low[0], high[0]), bin_edges(low[1], high[1]))
result.landscape                               # F = -ln(p / p_max) on the grid, NaN where no sample fell
print(cell.kind, cell.estimator, cell.n, cell.ess)
```

`load_cell(run_dir, campaign, estimator="paper", burnin_fraction=None)` finds the newest CV dump of the run, the
deposit journal of the same checkpoint and, when needed, the stored bias; drops the burn-in; and returns a
`CellSamples` with `cv` (every stored CV), `on_plane()`, `log_weights`, `weights`, `round`, `walker`, `replica`,
`kind` (`independent`, `opes` or `composite`), `estimator`, `n`, `ess` and `ess_fraction`. The estimators are
explained in [concepts.md](concepts.md#weighting-the-samples-back-to-the-model):

| `estimator` | Function | Weights |
|---|---|---|
| `uniform` | `uniform_log_weights` | zero log-weights (independent generation) |
| `snis` | `snis_log_weights` | the bias in force before each sample's round (`pre_deposit_rows` reads it from the deposit journal) |
| `epoch_mbar` | `epoch_mbar_log_weights` | MBAR over ten epochs of the replayed bias (`opes_epoch_states`); `EpochMBARUnavailable` when the stored data of the run cannot give the epochs |
| `paper` | | `uniform`, `epoch_mbar` or `snis` by kind of run, as in the paper |

`tps-cofolding analyze` is this snippet with the files written out ([cli.md](cli.md)). Lower-level readers of a run
folder are in `analysis.cell`: `newest_cv_dump`, `read_cv_dump`, `read_deposit_journal`,
`read_multithermal_journal`, `newest_state`, `checkpoint_generations`, `plane_spec`, `read_sample_table`.

`surface(cv, weights, x_edges, y_edges)` returns a `Surface` with `landscape`, `marginal_x` and the edges;
`bootstrap_error` gives its error over resampled blocks of rounds (`round_blocks`).

## Several runs of one target

```python
from tps_cofolding.analysis import full_extent, plane_cell, read_landscape

cells = [plane_cell(method, c.on_plane(), c.log_weights, c.round) for method, c in loaded.items()]
reading = read_landscape(cells, full_extent(cells))
for state in reading.document.states:
    print(state.id, state.xy, state.F, state.population_pooled)
```

`loaded` maps a method name to the `CellSamples` of its run; the method name `iid` marks independent generation
(`INDEPENDENT`). `read_landscape` runs the chain for one surface:

| Step | Module | Entry points |
|---|---|---|
| the pooled surface: all cells weighted into one density, its bootstrap error and its support, in two layers (the part independent generation supports, and the part only the biased methods reach) | `pooling` | `pooled_surface`, `bootstrap_surfaces`, `full_extent`, `core_extent`, `plane_cell` |
| states: true minima refined on a spline, the merge rule, persistence over bootstrap surfaces, watershed basins, neighbouring states | `states` | `find_states`, `watershed`, `neighbours` |
| strings: the valley route and the zero-temperature string between neighbouring states, and what is read off the profile along it (transition states, intermediates, plateaus) | `strings` | `valley_route`, `relax_string`, `classify_profile` |
| one reading of one surface | `readings` | `read_landscape`, `read_surface`, `read_layer` |
| the states and transition states that the methods' own readings agree on, and the merge of the two scales of a target | `consensus` | `consensus`, `candidates`, `cluster`, `merge_scales` |

The result is a `LandscapeReading` whose `document` is a typed `Reading` (`analysis.documents`: `State`,
`TransitionState`, `StringPath`, `Intermediate`, `Plateau`, `Consensus`); `plain()` turns any of them into JSON.

## Chances and structures

| Module | What it gives | Entry points |
|---|---|---|
| `populations` | the chance that one generated structure falls in a region, from the weighted samples, with a block-bootstrap error; basin chances from a surface | `weighted_chance`, `weighted_populations`, `block_bootstrap_chances`, `basin_chances`, `labels_of_samples` |
| `representatives` | which model structures stand for a state, a transition state or a point on a string | `choose_representative`, `medoid`, `superposed_rmsd` |
| `ensembles`, `mark_structures` | the structures a run kept for its untempered replica (`tps_terminal_ensemble.npz`), and the structure at every state and marked point of a landscape | `TerminalEnsemble` |
| `structure_features`, `sections`, `rigid_motion`, `close_contacts`, `handedness` | distances, ring centroids, dihedrals and clashes of structures; the landscape of a section through a cell's samples; the rigid motion of one part of a structure against another; overlapping atoms; the handedness of ligand stereocentres | |
| `reference_structures`, `deposited_structures` | generated structures against reference or deposited structures | |
| `measured_equilibria` | measured equilibria (free energies from experiment) as penalties, beside the chances of the model | |

## Comparing methods

| Module | What it gives | Entry points |
|---|---|---|
| `coverage` | exploration: the scoring grid, the support of the pooled landscape, the coverage of a cell over its rounds | `cell_history`, `coverage_curve`, `first_visits`, `pooled_landscape`, `scoring_rounds` |
| `accuracy` | exploitation: the error of a cell's landscape against the reference pooled from the other cells, and the trade-off at equal compute with its front | `score_target`, `trade_off`, `pareto_front`, `basin_convergence` |
| `compute` | compute on a scale common to all methods (equivalent rounds of independent generation) | `equivalent_rounds`, `cumulative_hours`, `round_times` |
| `scaling`, `first_passage`, `walk_model` | the scaling laws of coverage and error and their fits; the same laws measured on the walkers; a Gaussian model of the shooting move under a flattening bias | `coverage_law`, `error_law`, `local_exponents`, `error_from_walk`, `memory_time` |
| `ladder` | MBAR over all replicas of a composite run with their path weights | `load_ladder_cell`, `ladder_mbar_log_weights` |

## The paper's analysis

`reproduce/paper_analysis/tps_cofolding_paper` applies these functions to the paper's targets, one subpackage per
analysis with a command line (`python -m tps_cofolding_paper.<command>`, run from the repository root with
`PYTHONPATH=reproduce/paper_analysis`). [reproduce/README.md](../reproduce/README.md) lists the commands by figure.
The tests in `tests/analysis/` check the package and the paper's commands against stored reference products.

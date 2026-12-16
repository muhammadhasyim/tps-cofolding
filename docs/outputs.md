# Outputs of a run

`tps-cofolding run <campaign.yaml> --output <run_dir> --rounds N` writes everything into `<run_dir>`, and
`tps-cofolding analyze <run_dir> <campaign.yaml>` adds `<run_dir>/analysis/`. This page lists every file and
folder, its format, when it is written and who reads it back.

The files below marked *optional* appear only when a campaign setting asks for them, and those marked *Boltz-2*
only in runs of the Boltz-2 model. Every other file also appears in runs of the toy double well
(`examples/toy_double_well`, independent generation, OPES MetaD and composite MetaD), and the shapes quoted for
the toy come from those runs.

File names, JSON keys, NPZ array names and journal field names are part of the file format and stay as they
are. This includes `oneopes_summary.json`, the manifest `format_id` value `oneopes_checkpoint_v1` and the
compatibility key `oneopes_mode`, where "oneopes" refers to the replica-exchange driver of the package.

## The run folder

```
<run_dir>/
├── oneopes_summary.json                 run summary                                  end of run
├── compute_cost.json                    model calls and wall time                    end of run
├── tps_terminal_ensemble.npz            replica-0 terminal structures + weights      each checkpoint, end
├── samples.parquet | samples.csv        replica-0 sample table                       each checkpoint, end
├── terminal_export_status.json          what the last export wrote                   each checkpoint, end
├── replica0_cv_dump.json                replica-0 CV dump                            end of run
├── replica0_cv_dump.png                 its two-panel figure                         end of run
├── all_replicas_cv_dump.json            CV dump of every replica, one row per sample end of run
├── all_replicas_<mode>_reweight_fes.json        1-D landscape, per-replica estimator end of run
├── all_replicas_<mode>_reweight_fes_opes.json   ... OPES estimator                   end of run
├── all_replicas_<mode>_reweight_fes_mbar.json   ... MBAR estimator                   end of run
├── composite_journal_reweight_fes.json  landscape from the journals (composite)      end of run
├── occupancy.json                       occupancy freeze rule (optional)             each check, each checkpoint
├── opes_convergence.json                convergence freeze rule (optional)           each check, each checkpoint
├── bias_epochs/                         archived OPES biases (optional)              each checkpoint
│   ├── index.json
│   └── epoch_<k:06d>.json
├── checkpoints/
│   ├── LATEST                           name of the newest generation
│   ├── step_<round:012d>-<id>/          one checkpoint generation
│   │   ├── manifest.json
│   │   ├── rank_000/
│   │   │   ├── state.pt                 restart state
│   │   │   ├── deposit_journal.jsonl    every deposit of the OPES bias (biased runs)
│   │   │   ├── multithermal_journal.jsonl   (composite runs)
│   │   │   └── expanded_journal.jsonl       (optional)
│   │   ├── replica0_cv_dump.json
│   │   ├── all_replicas_cv_dump.json
│   │   ├── all_replicas_<mode>_reweight_fes[_opes|_mbar].json
│   │   ├── composite_journal_reweight_fes.json   (composite runs)
│   │   ├── frozen_opes_bias.json        (optional, once the bias stops growing)
│   │   ├── occupancy.json, opes_convergence.json (optional)
│   └── step_<round:012d>/structures/    structure dump of every walker
│       ├── all_walkers.npz
│       └── r<replica:03d>_w<walker:03d>.cif     (Boltz-2, optional)
├── shared_explore/  or  replica_<k>/explore/    empty folders (see the last section)
└── analysis/                            written by `tps-cofolding analyze`
    ├── landscape.npz
    └── summary.json
```

`<mode>` is how the replicas differ: `mw` for one replica of many walkers (independent generation, OPES MetaD,
OPES Explore), `score` for a score-tempered ladder (composite MetaD and composite Explore), and `noise` or
`joint` for the other ladders. A run whose replicas differ only through the bias writes
`replica0_reweight_fes.json` (with the same `_opes` and `_mbar` suffixes) instead.

## When files are written

| Moment | What is written |
|---|---|
| start of a fresh run | `checkpoints/step_000000000000-<id>/` from the initial paths (with the products beside it when `study.fes.dump_cvs` is set); the empty bias folders |
| every round | only the freeze-rule files, at their check interval; the samples, terminals and journals of the round stay in memory until the next checkpoint |
| every `study.structure_dump.interval_rounds` rounds (default 250) | `checkpoints/step_<round>/structures/` |
| every `study.checkpoint.interval_rounds` rounds, at the last round, and on `SIGUSR1` | a new generation, then the products beside it, then the partial terminal ensemble at the top of the folder |
| on `SIGTERM` or `SIGINT` | a generation at the end of the current round; the process then exits with code 130 |
| end of run | the final terminal ensemble, landscapes, CV dumps, figure, `compute_cost.json`, `oneopes_summary.json` |

With `study.checkpoint.interval_rounds: 0` (the default) the run writes one generation at its last round. A
generation is first written as `checkpoints/.staging-<id>/` and renamed into place when complete; `LATEST` is
rewritten after the rename. Before a new generation is staged, and again after it is published, the generations
beyond the newest `study.checkpoint.keep_last` (default 3) are deleted. Structure dumps, `bias_epochs/` and the
top-level files are never pruned.

The products beside a generation (CV dumps, landscapes, freeze-rule files, frozen bias, partial terminal
ensemble) are written after the generation is complete and `LATEST` points to it; a checkpoint or exit signal
that arrives meanwhile skips the remaining products. The manifest checksums cover the `rank_*` files only.

## Checkpoint generations

| File | Written | Format | Contents |
|---|---|---|---|
| `checkpoints/LATEST` | each checkpoint | text, one line | name of the newest generation folder |
| `step_<round:012d>-<id>/` | each checkpoint | folder | `<round>` is the completed round, zero-padded to 12 digits; `<id>` is 12 hex characters |
| `manifest.json` | each checkpoint | JSON | identity, settings and checksums of the generation (below) |
| `rank_000/state.pt` | each checkpoint | `torch.save` of a dict, readable with `torch.load(..., weights_only=True)` | the restart state (below) |
| `rank_000/deposit_journal.jsonl` | each checkpoint, biased runs | JSON lines | every deposit since round 1 |
| `rank_000/multithermal_journal.jsonl` | each checkpoint, composite runs | JSON lines | every observation of the multithermal bias |
| `rank_000/expanded_journal.jsonl` | each checkpoint, *optional* | JSON lines | observations of an OPES-Expanded ladder bias (`bias.method: opes_expanded_score_pt`) |

A run on several MPI ranks writes one `rank_<NNN>/` folder per rank; a single-process run has `rank_000/` only.
The manager can also store a `rank_<NNN>/hooks.json`; the study driver never asks it to.

**`manifest.json`.** `format_id` (`"oneopes_checkpoint_v1"`), `schema_version` (2), `generation_id`,
`generation_name`, `timestamp` (UTC, ISO 8601), `completed_round`, `exchange_round`, `move_schedule`,
`exchange_prob`, `deposit_timing`, `target_rounds`, `world_size`, `master_seed`, `compatibility` (the settings
that must match for a resume: replica layout, CV names, move probabilities, integrator, structure-dump settings
and similar), `compatibility_fingerprint` (SHA-256 of `compatibility`), and `files`, a list of
`{path, bytes, sha256, rank}` for every `rank_*` file.

**`state.pt`.** A dict of CPU tensors and plain Python values:

| Key | Contents |
|---|---|
| `schema_version`, `completed_round`, `exchange_round` | integers (schema 2) |
| `replicas` | one dict per walker slot: `config` (`kbt`, `bias_scale`, `score_scale`, `noise_scale`, `beta_scale`, `temperature_scale`, `tempering_mode`, `multithermal_temp_max`, `n_walkers`), the current path (`trajectory` float32 `(S+1, 1, N, 3)`, `sigmas` `(S+1,)`, per-step tensors `step_*` of length `S`: noise, quaternion draws, rotations, translations and the path sums), `cv_committed`, `group_idx` (the replica), `walker_idx` |
| `replica0_terminals` | list of float32 `(N, 3)` tensors, one per replica-0 sample |
| `replica0_samples`, `all_replica_samples` | lists of dicts, one per sample: `mc_step` (round), `cv`, `explore_bias_kbt`, `log_path_weight`, `replica_score_scale`, `tempering_mode`, the four `path_*` sums, and when recorded `walker_idx`, `replica_idx`, `clash_count`, `mean_plddt`, `ligand_iptm`, `multithermal_bias_kbt`, `kernel_bias_kbt`, `frozen_bias_kbt`, `frozen_total_bias_kbt` |
| `progress` | counts of shooting moves and exchanges, accepted and attempted, in total and per replica |
| `bias_graph` | every bias object (`node_type`, its full `state`) and, per walker slot, which bias it uses (`explore`, `multithermal`, `aux`) |
| `event_stats` | one dict per move: `step`, `replica`, `accepted`, `move` (the kind of move), `log_ratio` |
| `rng` | the master and per-rank random-number seeds and the Python, NumPy and torch generator states |
| `replica_ladder` | per replica: `replica_idx`, `gamma` (score scale), `c` (noise scale), `beta_scale`, `bias_scale`, `kbt`, `n_walkers` |
| `deposit_journal`, `multithermal_journal`, `expanded_journal` | the journals, as lists of dicts (the same rows as the `.jsonl` files) |
| others | `pcn_rho_controller`, `deposit_weight_mode`, `mbar_live_ess_min`, `mbar_live_overlap_min`, and, when not at their defaults, `move_schedule`, `exchange_prob`, `deposit_timing`, `mbar_live_payload` |

`S` is the number of sampler steps and `N` the number of atom rows of the model (64 and 2 in the toy). The
state grows with the run: `replica0_terminals`, the sample lists, `event_stats` and the journals hold every
round since the start.

**Deposit journal.** One JSON object per line, one line per deposit (with `bias.pace: 1`, one per walker per
round): `cv`, `sigma` (kernel width per CV), `mc_step`, `replica_idx`, `walker_idx`, `path_eps_quadratic`,
`path_score_linear`, `path_score_quadratic`, `path_noise_dof`, `explore_bias_kbt` (the OPES bias at the
deposit, in kT), `kernel_bias_kbt`, `multithermal_bias_kbt`, `bias_scale`, `score_scale`, `noise_scale`,
`height_scale_live`, `log_path_weight`, `deposit_weight_branch`, and `source` (`raw` for a walker deposit,
`live_bank` for a row copied from the stored kernels).

**Multithermal journal.** One line per observation on a tempered replica: `cv`, `mc_step`, `replica_idx`,
`walker_idx`, the four `path_*` sums, `score_scale`, `noise_scale`, `u_surrogate` (minus the log path weight at
the replica's score and noise scale) and `v_mt_kbt` (the multithermal bias before this observation's update).
The expanded journal has the same fields with `v_kbt` in place of the last two.

## CV dumps

Written when `study.fes.dump_cvs` names at least two collective variables (CVs): into each generation, and at
the top of the run folder at the end. Both files are JSON.

| File | Contents |
|---|---|
| `replica0_cv_dump.json` | the replica-0 samples after burn-in, as a diagnostic on the plane of the first two dump CVs: `dump_cvs`, `plot_cvs`, `stored_cv_names` (names of the stored CV columns, in order), `grid0`, `grid1` (bin centres), `xedges`, `yedges`, `density` (sample histogram, shape `(n_bins_y, n_bins_x)`), `fes_kbt` (reweighted landscape in kT on the same grid), `n_samples`, `n_total`, `burnin_fraction`, effective sample size and weight diagnostics, grid coverage, `endpoint_reach` and `crossing_count`, `sigma`, `period`, `diagnostic_only: true`. It holds no per-sample rows |
| `all_replicas_cv_dump.json` | the same keys pooled over every replica, plus `scope`, `n_replicas`, `replica_indices`, `per_replica_n_samples`, `per_replica_density`, `per_replica_ess`, `tempering_mode`, `replica_ladder`, `bias_sharing` (`global` or `per_group`), and `samples`: one row per stored sample of every replica, burn-in included |
| `replica0_cv_dump.png` | top level, end of run only: sample density and reweighted landscape side by side |

Each row of `samples` holds `replica_idx`, `walker_idx`, `mc_step`, `cv` (every stored CV, in the order of
`stored_cv_names`), `explore_bias_kbt` (the OPES bias at the sample after the deposit of its round, in kT),
`log_path_weight` (ln of the weight that takes a tempered replica's path back to the untempered model),
`replica_score_scale`, `tempering_mode`, `frozen_bias_kbt` (set once the bias is frozen) and the four `path_*`
sums. The grid of both dumps is `study.fes.dump_grid_min`, `dump_grid_max`, `dump_n_bins` and `dump_sigma`.

`all_replicas_cv_dump.json` is the file the analysis reads. It is the largest file of a generation after
`state.pt` (about 0.5 kB per sample with two CVs).

## Landscape files

One JSON file per estimator listed in `study.fes.estimators` (default `per_replica` only), written into each
generation and at the top of the run folder at the end. Each is the landscape along the single CV
`study.fes.reweight_cv`, on `study.fes.grid_min`, `grid_max`, `n_bins`, from the samples after burn-in.

| File suffix | Estimator | Extra keys |
|---|---|---|
| none | `per_replica`: self-normalised importance weights per walker, averaged | |
| `_opes` | `opes`: one pool of importance weights with the recorded OPES bias | `opes_pooling_policy`, `opes_n_used`, `opes_ess_over_n` |
| `_mbar` | `mbar`: multistate estimator over (replica, epoch) states | `mbar_free_energies_kbt` (log normalisers of the states, in kT), `mbar_ess_over_n`, `mbar_overlap_min`, `mbar_n_states`, `mbar_n_samples_per_state`, `mbar_converged`, `mbar_gradient_norm`, and `estimator_fallback_reason` when MBAR could not be solved |

Common keys: `grid_cv` (the grid points), `fes_kbt` (the landscape in kT, minimum zero) and `fes_kj_mol` (the same in
kJ/mol), `n_samples`, `n_total`, `burnin_fraction`, `effective_sample_size`, `cv_index`, `n_pooled`,
`n_replica0`, `ess_over_n_pooled`, `ess_over_n_pooled_raw`, `ess_over_n_replica0`, `tempering_mode`,
`normalize_per_replica`, `estimator`. The `fes` in key names is part of the format; the values are the
landscape of the model.

`composite_journal_reweight_fes.json` (composite runs) is the landscape rebuilt from the deposit and multithermal
journals with the per-replica kernels. It has `grid_cv`, `fes_kbt`, `fes_kj_mol`, `n_samples`, `n_total`,
`burnin_fraction`, `effective_sample_size`, `cv_index`, `estimator` (`opes_composite_score_pt`) and
`opes_composite_score_pt_n_used`.

These files are summaries for watching a run. The analysis computes its own weights from the CV dump.

## Terminal ensemble and sample table

Written at the top of the run folder after each checkpoint (uncompressed, `partial = 1`; switched off with
`study.checkpoint.terminal_export: false`) and once more at the end (compressed, `partial = 0`). A run killed
before its end keeps the ensemble of its last checkpoint.

**`tps_terminal_ensemble.npz`.** One row per replica-0 sample, ordered by round and, within a round, by walker.
For composite runs only the walkers of replica 0 contribute.

| Array | Shape, dtype | Contents |
|---|---|---|
| `coords` | `(n, N, 3)` float32 | terminal coordinates (Å for Boltz-2; `N` includes padding atoms) |
| `weights` | `(n,)` float32 | normalised importance weights towards the unbiased model from the recorded bias, over all samples (no burn-in) |
| `sample_cvs` | `(n, k)` float32 | every stored CV |
| `cv_names` | `(k,)` str | their names |
| `sample_times` | `(n,)` float64 | the round of each sample |
| `n_accepted` | int64 | `n` |
| `n_eff` | float64 | effective sample size of `weights` |
| `partial` | int8 | 1 for a checkpoint export, 0 for the final one |
| `reweight_method`, `bias_method`, `bias_engine` | str | labels; see the last section |

**`samples.parquet`.** The same rows as a table: `mc_step`, `explore_bias_kbt`, `log_path_weight`,
`replica_score_scale`, `tempering_mode`, `clash_count`, `mean_plddt` and `ligand_iptm` when recorded, and one
column per stored CV under its name. Without `pyarrow` installed (it is not a dependency of the base install)
the same table is written as `samples.csv`.

**`terminal_export_status.json`.** `generation`, `state_path`, `n_samples`, `n_eff`, `reweight_method`,
`cv_names`, `ensemble_npz`, `samples_parquet`, `partial`. The paths are absolute.

## Structure dumps

Every `study.structure_dump.interval_rounds` rounds (default 250, or `--structure-dump-interval`) the run writes
the current terminal structure of every walker of every replica, tempered replicas included, to
`checkpoints/step_<round:012d>/structures/`. These folders sit beside the generations, carry no `-<id>` suffix
and are never pruned.

| File | Format | Contents |
|---|---|---|
| `all_walkers.npz` | compressed NPZ; in `study.structure_dump.formats` by default | `coords` float32 `(W, N, 3)` (Å), and per row `replica_idx`, `walker_idx`, `mc_step` (int32), `score_scale`, `log_path_weight` (NaN when unknown), `noise_scale`, `beta_scale` (NaN when the replica has none) (float64) |
| `r<replica:03d>_w<walker:03d>.cif` | mmCIF, *Boltz-2*, *optional* | one structure per walker, written when `formats` includes `mmcif`; `study.structure_dump.mmcif_walkers` limits them to the first walkers of the snapshot |

mmCIF needs the topology the CVs use (the all-atom topology of the Boltz-2 session or `study.topo_npz`); a
campaign that asks for `mmcif` without one is refused before sampling. The paper's campaigns ask for both
formats every 250 rounds.

## Run summary and compute cost

**`oneopes_summary.json`** (end of run): `n_replicas`, `n_rounds`, `completed_round`, `exchange_interval`,
`n_replica0_terminals`, `n_replica0_samples`, `n_all_replica_samples`, `seed` (the master random-number seed),
`rank_seed`, `tempering` (sampler settings of the record), `resumed_from` (the generation a resumed run started
from, else `null`), `compatibility_fingerprint`, `checkpoint_enabled`, `progress` (`n_shoot`,
`n_shoot_accepted`, `n_exchange`, `n_exchange_accepted`), `replica0_fes` (`n_samples`,
`effective_sample_size`, `cv_index` of the main landscape), `replica0_cv_dump` and `all_replicas_cv_dump`
(sample counts), `compute_cost` (a copy of the next file), and `fes_failure` when the landscapes could not be
computed.

**`compute_cost.json`** (end of run): `wall_seconds`, `n_model_forwards` (denoiser calls), `n_samples`
(replica-0 samples), `method` (`tps_opes` for one replica, `tps_opes_pt` for several), `gpu_seconds`,
`n_mc_rounds`, `n_replicas`. The two counts cover the work of the current process only: after a resume they
count the rounds since the resume, while `n_mc_rounds` is the total. `gpu_seconds` is not measured and is 0.

## Bias archives

| File | Written | Format | Contents |
|---|---|---|---|
| `frozen_opes_bias.json` | in every generation once the bias has stopped growing (`bias.params.update_until`, or a freeze rule) | JSON | the full state of the OPES bias: hyperparameters, normalisation (`zed`, `sum_weights`, `counter`), adaptive-width statistics, and `kernels`, a list of `{center, sigma, height}` |
| `bias_epochs/epoch_<k:06d>.json` | at the first checkpoint of each epoch, when `study.fes.bias_epoch_stride` is set (epoch `k` starts at round `k * stride`) | JSON | the bias at that checkpoint, same format |
| `bias_epochs/index.json` | with each epoch file | JSON | `{"epochs": [{epoch_index, mc_step, file}, ...]}` |

The OPES bias can also be written as a PLUMED `STATE` file, readable by PLUMED's `STATE_RFILE` and its
script `FES_from_State.py`, with `tps_cofolding.enhanced.opes.serialization.dump_plumed_state(bias, path)`:
a `#! FIELDS time <cv...> sigma_<cv...> height` header, `#! SET` lines (`action`, `biasfactor`, `epsilon`,
`kernel_cutoff`, `compression_threshold`, `zed`, `sum_weights`, `sum_weights2`, `counter` and the
adaptive-width fields), `# tps_cofolding kbt|barrier|pace` comments, and one kernel per line. A run does not write
this file itself.

## Freeze-rule files

| File | Setting | Contents |
|---|---|---|
| `occupancy.json` | `study.occupancy_freeze.enabled: true` | `completed_round`, `n_bins`, `grid_min`, `grid_max`, `r0_occupancy`, `all_rung_occupancy` (occupancy over all replicas; the key keeps its name), `n_r0`, `n_all`, `r0_threshold`, `frozen`, `update_until` |
| `opes_convergence.json` | `study.opes_convergence_freeze.enabled: true` | `completed_round`, `frozen`, `update_until`, the latest `zed`, `rct` and `n_kernels`, `zed_plateau`, `rct_plateau`, `window`, `combine`, `observables`, and `history` (one entry per check) |

Both are rewritten at the top of the run folder at every check (`check_interval`) and copied into each
generation.

## Analysis outputs

`tps-cofolding analyze <run_dir> <campaign.yaml>` writes into `<run_dir>/analysis/` (or `--output`):

| File | Format | Contents |
|---|---|---|
| `landscape.npz` | compressed NPZ | `landscape` float64 `(B, B)` (F = −ln(p / p_max) on the plane, NaN in empty bins; B = `--bins`, default 88), `marginal_x` `(B,)`, `x_edges`, `y_edges` `(B+1,)`, and per kept sample `cv` `(n, 2)`, `log_weights` `(n,)`, `round`, `walker`, `replica` (int64), and `plane` `(2,)` str (the two CV names) |
| `summary.json` | JSON | `run_dir`, `campaign`, `kind` (`independent`, `opes` or `composite`), `estimator` (`uniform`, `snis` or `epoch_mbar`), `plane`, `n_samples`, `effective_sample_size`, `effective_sample_fraction`, `burnin_fraction`, `last_round`, `bins`, `x_range`, `y_range`, `weight_on_grid`, `bins_with_samples`, `landscape_max`, `cv_dump` (the dump read), `files` |

`tps-cofolding score <run_dir> <campaign.yaml>` writes into `<run_dir>/boltz_scores/` (or `--output`):

| File | Format | Contents |
|---|---|---|
| `confidence.npz` | compressed NPZ | per-pose `plddt` `(n, N_heavy)`, `residue_plddt` `(n, N_tok)`, `mean_plddt`, `complex_plddt`, `complex_iplddt`, `ptm`, `iptm`, `ligand_iptm`, `protein_iptm`, `confidence_score`, `complex_pde`, `complex_ipde`, `resolved_fraction`, `clash_count`, `resolved_prob`, optional `pae` and `pde` (`--full-pae`, `--full-pde`), and normalized `weights` |
| `affinity.npz`, `affinity_summary.json` | compressed NPZ, JSON (*optional*, `--affinity`) | per-pose `affinity_pred_value` (`log10(IC50 / uM)`), `pic50`, `delta_g_kcal_mol`, `affinity_probability_binary`, per-head ensemble predictions, and linear plus `K_a`-effective ensemble summaries |
| `embeddings.npz`, `distogram.npz` | compressed NPZ (*optional*, `--embeddings`, `--distogram`) | trunk `(s, z)` representations, expected pairwise token distances, contact probability matrix, and distogram Shannon entropy |
| `potentials.npz` | compressed NPZ (*optional*, `--potentials`) | per-pose Boltz-2 analytical VdW overlap and stereochemical flat-bottom violation energies |
| `structures/top_<rank>_frame_<idx>.cif` | mmCIF (*optional*, `--write-mmcif-top K`) | top `K` poses ranked by `confidence_score` with per-atom pLDDT written to `_atom_site.B_iso_or_equiv` |
| `score_summary.json` | JSON | weighted ensemble confidence summary, optional affinity and potential summaries, and written filenames |

## Logs and figures

The run writes its log to standard error and keeps no log file; redirect it to keep it. It reports every round
(acceptance counts and the CVs of every walker), every checkpoint and every product. The only figure is
`replica0_cv_dump.png`. With the environment variable `TPS_PHASE_TIMING=1` and `TPS_PHASE_TIMING_PATH=<file>`,
per-round timings of the phases of a round are appended to `<file>` as JSON lines.

## What the analysis and a resume read

| Reader | Files |
|---|---|
| resume (`--resume auto` or `required`, or `--resume-from <generation>`) | the newest generation whose `manifest.json` checksums all match (`LATEST` is only a hint), its `compatibility` block, and its `rank_<NNN>/state.pt`; nothing at the top of the run folder |
| `tps_cofolding.analysis.load_cell` and `analyze` | `all_replicas_cv_dump.json` of the generation with the highest round (else the `replica0_cv_dump.json` of the highest generation that has one, else the top-level dumps); `rank_000/deposit_journal.jsonl` of the same generation, for the bias in force before each draw; for epoch MBAR on an OPES run, the bias from `frozen_opes_bias.json`, else the last `bias_epochs/` snapshot, else `rank_000/state.pt` |
| `tps_cofolding.analysis.TerminalEnsemble` | `tps_terminal_ensemble.npz`, with a dumped replica-0 mmCIF as the atom template |
| `tps_cofolding.analysis.frozen_before_burnin` | `occupancy.json` |
| `tps_cofolding.analysis.read_sample_table` | `samples.csv` |

A run without `study.fes.dump_cvs` writes no CV dump and cannot be read by `load_cell`. The analysis also accepts
a `live_opes_bank.json` in a generation as a source of the bias; the run does not write one.

## Files outside the run folder

| Path | Written by | Contents |
|---|---|---|
| `<system.boltz_prep_dir>/boltz_prep_<stem>/` (default `boltz_prep/` under `--root` or the working directory) | *Boltz-2*, first run of an input | the Boltz-2 preprocessing of the input YAML: `processed/manifest.json`, `processed/structures/`, `processed/msa/`, the stamps `all_atom_mode.json` and `h_inventory_mode.json`, `all_atom_inventory.pkl`, `inventory_ref_coords.npy`, and `located_input/` when relative paths in the YAML had to be resolved; reused by later runs |
| `<system.boltz_prep_dir>/.prep_lru_index.json` | *Boltz-2* | last use of each prepared input, for removing the oldest ones |
| `<out>.campaign.yaml` beside the output folder | `examples/toy_double_well/run.py` | the campaign as run (`tps-cofolding run` writes no copy) |

## Empty, transient and misleading entries

- `shared_explore/` (one replica of walkers, independent generation included) and `replica_<k>/explore/`
  (composite runs) are created empty and stay empty.
- `checkpoints/.staging-<id>/`, `*.tmp` and `tps_terminal_ensemble.npz.<random>.tmp.npz` exist only while a write
  is in progress; a process killed mid-write can leave them, and leftover ensemble temporaries older than a day
  are removed by the next export.
- In `tps_terminal_ensemble.npz` the labels `bias_method` (`opes_metad`) and `bias_engine` (`torch`) are the same
  for every method, and `reweight_method` reads `opes_on_the_fly` for independent generation too, whose weights
  are uniform.
- `terminal_export_status.json` names `samples.parquet` under `samples_parquet` even when the table was written
  as `samples.csv`.
- A run under no bias still writes the `_opes` and `_mbar` landscapes when the campaign lists those estimators;
  with a zero bias they equal the per-replica one.

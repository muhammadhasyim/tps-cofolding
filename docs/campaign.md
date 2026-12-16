# Campaign file reference

A campaign is one YAML file that defines a whole run: the model and its input, the sampler, the shooting moves and checkpoints, the bias and the replica ladder. `tps-cofolding run CAMPAIGN --output DIR --rounds N` reads it, and every setting of a run that is not a command-line option lives in it.

The top level holds `name` and six blocks: `system:` (model and input), `rollout:` (the sampler), `adjoint_sde:` (noise schedule and tempering direction), `study:` (moves, checkpoints, collective variables, landscape settings), `bias:` (the enhanced-sampling method) and `replicas:` (the replica ladder). The release ships 80 campaigns: 75 under `reproduce/campaigns/` and 5 under `examples/toy_double_well/`.

## An example

The OPES MetaD campaign of chignolin, `reproduce/campaigns/matrix/oneopes_chignolin_opes_metad.yaml`, abridged (lists shortened, the `model_fes` block left out):

```yaml
name: oneopes_chignolin_opes_metad
system:
  benchmark: chignolin                 # picks the chignolin CV builder
  boltz_yaml: reproduce/inputs/boltz/chignolin.yaml   # the Boltz-2 input
  boltz_prep_dir: reproduce/data/boltz_prep/torchmd   # Boltz-2 preprocessing cache
  diffusion_steps: 200                 # length of the noise schedule
  boltz_compile: true
  boltz_inference_dtype: bfloat16
  use_msa_server: true
  recycling_steps: 3
rollout:
  n_sde_steps: 200                     # steps of one path
  integrator: af3                      # Algorithm 18, the native Boltz-2 sampler
adjoint_sde:
  schedule_power: 0.0
study:
  seed: 20260722                       # master random-number seed
  reshuffle_prob: 0.0                  # no full regeneration
  pcn_prob: 1.0                        # every round is the correlated shooting move
  pcn: {rho: 0.8, full_seed: false, augmentation: keep}
  shoot_index_mode: edm                # shooting index drawn from the training noise levels
  shoot_p_zero: 0.0                    # paper campaigns pin 0.0 (package default under edm is 0.02)
  independent_shoot_index: false       # paper campaigns share one shoot index per round (package default is true)
  checkpoint: {enabled: true, interval_rounds: 250, keep_last: 1, resume: auto, exact: true}
  native_cache_dir: reproduce/data/bm_targets/torchmd_all_atom
  fes:                                 # landscape settings
    reweight_cv: d_asp3n_gly7o         # CV of the 1-D landscape
    cv_names: [d_asp3n_gly7o, d_asp3n_thr8o]
    dump_cvs: [d_asp3n_gly7o, d_asp3n_thr8o, rg, end_to_end]
    grid_min: 2.5
    grid_max: 9.0
    n_bins: 100
    burnin_fraction: 0.4
    estimators: [per_replica, opes, mbar]
  occupancy_freeze: {enabled: true, n_bins: 80, r0_threshold: 0.75, all_rung_threshold: 0.15, check_interval: 1}
  structure_dump: {interval_rounds: 250, scope: all_walkers, formats: [npz, mmcif]}
bias:
  engine: torch
  method: opes_metad
  kbt: 2.49434                         # kJ/mol, 300 K
  pace: 1                              # one deposit per round
  cvs: [d_asp3n_gly7o, d_asp3n_thr8o]
  params:
    barrier: 250.0                     # kJ/mol
    biasfactor: 10.0
    sigma: ADAPTIVE
    sigma_min: [0.0091, 0.0090]
    deposit_weight_mode: path_weight
replicas:
  mode: mw                             # entries of configs are walker groups
  bias_sharing: global
  exchange_interval: 0                 # one group, no exchange
  configs:
  - {kbt: 2.49434, score_scale: 1.0, n_walkers: 148}
```

The other methods change `bias:` and `replicas:`. Independent generation sets `bias.method: none` with `study.reshuffle_prob: 1.0` and `study.pcn_prob: 0.0`. OPES Explore sets `bias.method: opes_explore`. Composite MetaD and composite Explore set `bias.method: opes_composite` with `bias.params.kernel_method: opes_metad` or `opes_explore`, and a score-tempered ladder: `replicas.preset: score`, `replicas.bias_sharing: per_group`, `replicas.exchange_interval: 1`, a base group of many walkers at `score_scale: 1.0` followed by single-walker replicas at lower `score_scale`, the hotter of which carry `multithermal_temp_max`.

## Conventions

- "Default" is what the code uses when the key is absent. "Required" means the run raises an error when the key is absent.
- A round is one Monte Carlo step of every walker (one shooting move per walker, then possibly an exchange sweep).
- Energies are in kJ/mol. `kbt` is the thermal energy, 2.4943398 kJ/mol at 300 K.
- Paths in a campaign are resolved as described in [Relative paths](#relative-paths).
- A key marked "no effect" is accepted and does not change the run.

## Top level

| Key | Meaning | Default | Values |
|---|---|---|---|
| `name` | Label of the campaign; read only as the target name when `system.boltz_yaml` is absent (with a leading `oneopes_` stripped), otherwise no effect. | `target` | any string |
| `system` | The model, its input and its numerics. | `{}` | mapping |
| `rollout` | The sampler of one path. | `{}` | mapping |
| `adjoint_sde` | Noise schedule and tempering direction. | `{}` | mapping |
| `study` | Moves, checkpoints, collective variables, landscape settings. | `{}` | mapping |
| `bias` | The enhanced-sampling method. | absent: `opes_metad` with no CVs, which the bias builder refuses; in practice required | mapping |
| `replicas` | The replica ladder. | required | mapping |

## `system:`

| Key | Meaning | Default | Values |
|---|---|---|---|
| `system.benchmark` | Picks the collective-variable builder: `chignolin` uses the chignolin builder (distances in Å), `mdd` the generic builder with a re-overlay check of holo references, any other value the generic builder (distances in nm). With the double-well model it is a label. | `mdd` | shipped: `chignolin`, `mdd`, `pilot`, `twosite`, `toy_double_well`; `torchmd` selects a Cα builder; `alanine` (and `ala2`, `alanine_dipeptide`) is refused |
| `system.boltz_yaml` | The Boltz-2 input file (sequence, ligands, alignment); its file stem is the target name used to find reference coordinates. | required for the Boltz-2 model; not read by the double-well model | path |
| `system.boltz_prep_dir` | Folder of the Boltz-2 preprocessing cache; read when it exists, built there otherwise. Also the fallback location of the topology (`study.topo_npz`). | `boltz_prep` under the explicit root, else the working directory | path |
| `system.diffusion_steps` | Length of the Boltz-2 noise schedule; a path has min(`system.diffusion_steps`, `rollout.n_sde_steps`) steps. The double-well model uses it only when `rollout.n_sde_steps` is absent. | 32 (Boltz-2); 200 (double well) | positive integer |
| `system.energy_backend` | Nothing in the package reads it. Accepted; no effect. | none | shipped: `none` |
| `system.boltz_compile` | Wraps the Boltz-2 denoiser call in `torch.compile`. | `false` | boolean |
| `system.boltz_compile_mode` | `mode` argument of that `torch.compile` call; read only when `system.boltz_compile` is true. | `reduce-overhead` | a `torch.compile` mode |
| `system.boltz_inference_dtype` | Autocast dtype of the denoiser on CUDA, the name of a `torch` dtype. | `float32` | shipped: `bfloat16`; `float16`, `float32` |
| `system.boltz_method` | Optional experimental method conditioning passed to `Boltz2InferenceDataModule` (`override_method`). | none | any key of `boltz.data.const.method_types_ids` (such as `x-ray diffraction`, `electron microscopy`, `solution nmr`, `md`, `other`) |
| `system.boltz_use_potentials` | Enables `BoltzSteeringParams` on the loaded Boltz-2 model instance (reverse-diffusion TPS rollouts remain unsteered so path-space reweighting stays exact). | `false` | boolean |
| `system.use_msa_server` | Lets Boltz-2 preprocessing fetch alignments from the ColabFold server (network access needed). | `false` | boolean |
| `system.recycling_steps` | Trunk recycling steps of Boltz-2; used only when `rollout.recycling_steps` is absent. | 1 | non-negative integer |
| `system.toy` | Parameters of the analytic double well (`study.model_id: toy_double_well`). | `{}` | mapping |
| `system.toy.a` | Half the distance between the two wells. | 2.0 | positive number |
| `system.toy.variance` | Variance (width squared) of one well. | 0.5 | positive number |
| `system.toy.spectator_variance` | Variance of the Gaussian coordinates that carry no well. | 0.5 | positive number |
| `system.toy.n_atoms` | Number of atoms of the toy structure. | 2 | positive integer |
| `system.toy.sampler` | Sampler constants of Algorithm 18: `paper` (the Boltz-2 values, noise levels 20 to 0.001), or a mapping overriding single constants (`eta`, `lambda`, `gamma_0`, `gamma_min`, `rho`, `sigma_min`, `sigma_max`, `sigma_data`). | `paper` | `paper` or mapping |

## `rollout:`

| Key | Meaning | Default | Values |
|---|---|---|---|
| `rollout.integrator` | The sampler of a path. `af3` is Algorithm 18 of AlphaFold 3, the native Boltz-2 sampler; `heun` is the Karras Heun step with churn. Also read from `system.integrator` and `study.integrator` (in that order) when `rollout.integrator` is absent. | `af3` | `af3` (aliases `algorithm18`, `alg18`, `native`), `heun` (alias `heun_churn`); see [refused values](#keys-this-release-refuses) |
| `rollout.n_sde_steps` | Number of steps of one path (for Boltz-2, capped by `system.diffusion_steps`). `adjoint_sde.n_sde_steps` is the fallback. | 64 (Boltz-2); `system.diffusion_steps`, else 200 (double well) | positive integer |
| `rollout.recycling_steps` | Trunk recycling steps of Boltz-2; wins over `system.recycling_steps`. | `system.recycling_steps`, else 1 | non-negative integer |

## `adjoint_sde:`

| Key | Meaning | Default | Values |
|---|---|---|---|
| `adjoint_sde.schedule_power` | Exponent of the ramp that gates score tempering along the noise schedule; 0 tempers every noisy step but the first. | 0.0 under `af3` and for the double well; 2.0 for a tempered ladder under `heun` | number ≥ 0 |
| `adjoint_sde.schedule_sigma_min` | Read when a tempered Boltz-2 kernel is built and then not used. Accepted; no effect. | none | number |
| `adjoint_sde.schedule_type` | Nothing in the package reads it. Accepted; no effect. | none | shipped: `geometric` |
| `adjoint_sde.sigma_max` | Read (as a number) when a tempered Boltz-2 kernel is built and then not used; the tempering gate takes its bounds from the noise schedule. Accepted; no effect. | none | number |
| `adjoint_sde.tempering_direction` | Direction along which a score-tempered replica shifts its injected noise. Under `af3`: `prefix_velocity` (the previous step's denoiser velocity, no extra model call) or `pre_noise_score` (one extra denoiser call per tempered step). Under `heun`: `drift` or `bandpass` (`bandpass` needs `replicas.preset: thermal`). A direction of the other family is refused. | `prefix_velocity` (`af3`), `drift` (`heun`) | see meaning |

## `study:`

### Moves, seed and model

| Key | Meaning | Default | Values |
|---|---|---|---|
| `study.seed` | Master random-number seed of the run; `--seed` wins over it. | a random 63-bit seed, written to the log | integer |
| `study.model_id` | The model sampled. | `boltz2` | `boltz2`, `toy_double_well` |
| `study.reshuffle_prob` | Probability per round of a full regeneration: shooting index 0 and fresh sampler inputs for the whole path. Under `bias.method: none` it is set to 1.0, and any other value is refused. | 0.0 (biased methods); 1.0 (`none`) | 0 to 1; `reshuffle_prob + pcn_prob` ≤ 1 |
| `study.pcn_prob` | Probability per round of the shooting move with a correlated refresh of the sampler inputs (correlation `study.pcn.rho`). Rounds that are neither this move nor a regeneration take a shooting move with fresh noise on the suffix. Refused above 0 under `bias.method: none`. | 0.0 | 0 to 1 |
| `study.pcn` | Settings of the correlated shooting move. When `study.pcn_prob` > 0 and the block is absent, `rho` is 0.8 and `augmentation` is `pcn`. | none | mapping with `rho`, `full_seed`, `noise_frame`, `augmentation`, `refresh_initial_at_zero` |
| `study.pcn.rho` | Correlation between the old and the refreshed sampler inputs; 1 keeps the path, 0 draws new inputs. | 0.8 | 0 to 1 |
| `study.pcn.full_seed` | `true` refreshes all sampler inputs (start and every increment) and regenerates the whole path; `false` refreshes only the suffix from the shooting index. | `false` | boolean |
| `study.pcn.augmentation` | What a suffix move does with the stored rigid motions `(R_k, t_k)`: `pcn` refreshes the 4D quaternion Gaussian and translation with `rho` and co-rotates step noise; `keep` reuses stored frames (pinned in the paper campaigns); `redraw` draws fresh frames. Models whose generative prior uses the identity frame (such as the analytic double well) keep the identity frame automatically. | `pcn` | `pcn`, `keep`, `redraw` |
| `study.pcn.refresh_initial_at_zero` | Whether a drawn shooting index `k = 0` also refreshes the initial noise `x_0` by pCN at correlation `rho`. | `true` when `augmentation: pcn`, else `false` | boolean or `null` |
| `study.shoot_index_mode` | Distribution of the shooting index: `uniform` over the noisy steps, or `edm`, the Boltz-2 training noise distribution ln(σ/σ_data) ~ N(−1.2, 1.5²) snapped to the nearest step of the path. Indices past the last noisy step are never drawn. | `uniform` | `uniform`, `edm` |
| `study.shoot_p_zero` | Point-mass probability assigned to shooting index `k = 0` (when `shoot_min_frac` is 0) so `x_0` and the full path are regularly refreshed under `edm` (pinned to 0.0 in the paper campaigns). | 0.02 (`edm`), 0.0 (`uniform`) | 0 to 1 |
| `study.independent_shoot_index` | `true` draws an independent shooting index `k_r` for each walker and integrates active walkers via ragged batching; `false` shares one shooting index across all walkers in a round (pinned to `false` in the paper campaigns). | `true` | boolean |
| `study.shoot_edm_sigma_data` | σ_data of the `edm` shooting-index distribution. | 16.0 (Boltz-2's value) | positive number; the double well uses 1.0 |
| `study.shoot_min_frac` | Lowest shooting index as a fraction of the path length. | 0.0 | 0 to 1 |
| `study.move_schedule` | `composed`: every round takes one local move per walker and the exchange sweep runs every `replicas.exchange_interval` rounds. `mixture`: one move per round drawn from regeneration, shooting and exchange with exchange probability `study.exchange_prob`. | `composed` | `composed`, `mixture`; `none` requires `composed` |
| `study.collect_replica0_interval` | Rounds between the collections of replica samples that the landscapes and CV dumps are built from. | 1 when the run has at most 10,000 rounds, else rounds/1000 | positive integer |
| `study.sparse_confidence_interval` | Evaluate Boltz-2 confidence (`mean_plddt`, `ligand_iptm`) every this many collected replica-0 terminals (0 disables online confidence scoring). | 0 | integer >= 0 |
| `study.opes_steer_lambda` | Accepted only with the inert value 0.0; no effect. Any other value is refused. | none | `0.0` |
| `study.particle_gibbs_n` | Accepted only with the inert value 0; no effect. Any other value is refused. | none | `0` |
| `study.cv_be_prob` | Accepted only with the inert value 0.0; no effect. Any other value is refused. | none | `0.0` |

### Checkpoints and structure snapshots

| Key | Meaning | Default | Values |
|---|---|---|---|
| `study.checkpoint` | Checkpoint settings. | all defaults below | mapping |
| `study.checkpoint.enabled` | Writes checkpoint generations under `<output>/checkpoints/`, with the landscapes, CV dumps and freeze reports of each. With `false` the run neither writes nor resumes from checkpoints. | `true` | boolean |
| `study.checkpoint.interval_rounds` | Rounds between checkpoints; 0 checkpoints only at the last round. A fresh run also writes generation 0 before the first round. `--checkpoint-interval` wins. | 0 | integer ≥ 0 |
| `study.checkpoint.keep_last` | Checkpoint generations kept on disk; older ones are deleted. `--checkpoint-keep-last` wins. | 3 | positive integer |
| `study.checkpoint.resume` | `auto` resumes when the output folder holds a checkpoint and starts fresh otherwise; `required` refuses to start without one; `never` refuses to start when one exists. `--resume` wins. Any other value acts as `auto`. | `auto` | `auto`, `required`, `never` |
| `study.checkpoint.exact` | Turns on deterministic PyTorch and cuDNN algorithms so that a resumed run continues the exact sequence of the uninterrupted one. | `true` | boolean |
| `study.structure_dump` | Snapshots of every walker's structure, independent of the checkpoint cadence, under `<output>/checkpoints/step_<round>/structures/`. Snapshots are never pruned by `keep_last`. | interval 250, scope `all_walkers`, formats `[npz]` | mapping |
| `study.structure_dump.interval_rounds` | Rounds between snapshots; `--structure-dump-interval` wins. | 250 | positive integer |
| `study.structure_dump.scope` | Which walkers a snapshot holds. | `all_walkers` | `all_walkers` |
| `study.structure_dump.formats` | Files of a snapshot: `npz` (one coordinate archive) and `mmcif` (one file per walker, written with the topology the CVs use; the run refuses to start when that topology cannot be found). | `[npz]` | list of `npz`, `mmcif` |

### Inputs of the collective variables

| Key | Meaning | Default | Values |
|---|---|---|---|
| `study.topo_npz` | The Boltz-2 processed structure (`processed/structures/<stem>.npz`) that gives the atom topology of the ligand and pose CVs and of the mmCIF snapshots. | `<system.boltz_prep_dir>/boltz_prep_<stem>/processed/structures/<stem>.npz` (then `<prep_dir>/<stem>/...`), `<stem>` the stem of `system.boltz_yaml` | path |
| `study.native_cache_dir` | Folder of the reference coordinates `<target>_native_x1.npz` in the model's atom layout, used by the ligand CVs (`ligand_rmsd`, `ligand_pocket_dist`, `ligand_contacts`), `rmsd`, `lddt`, `native_contacts` and reference-state stems. | required when a CV needs it; otherwise none | path |
| `study.reference_states` | Reference structures of the `rmsd_to_<name>` CVs: `study.reference_states.<name>` is a mapping with the keys below, or a file stem resolved as `<stem>_native_x1.npz` under `study.native_cache_dir`. Entries that no `rmsd_to_*` CV names are not loaded. | required when an `rmsd_to_*` CV is named | mapping `<name>` → entry (or a file stem under `study.native_cache_dir`) |
| `study.reference_states.<name>.native_x1_npz` | Reference coordinates of state `<name>` (an `x1` cache in the live atom layout). | required in a mapping entry (or the alias `path`) | path |
| `study.reference_states.<name>.align_residues` | Residue ranges the Kabsch superposition uses, as `[[first, last], ...]` in live residue numbering, inclusive. Given together with `measure_residues`. | none: superpose and measure on every valid reference atom | list of `[first, last]` |
| `study.reference_states.<name>.measure_residues` | Residue ranges the RMSD is read on, after superposing on `align_residues`. | none | list of `[first, last]` |
| `study.reference_states.<name>.atoms` | Atoms of the two residue selections. | `CA` | `CA`, `backbone` (N, CA, C, O), `heavy` (case-insensitive) |
| `study.reference_states.<name>.chain` | Restricts the residue selections to one chain. | none: every chain | chain id |
| `study.xtal` | Crystal references of the `*_xtal` CVs, each built from a crystal structure mapped onto the live atom slots. | none | mapping |
| `study.xtal.reference` | Reference of `ligand_rmsd_xtal` and `lddt_pli_xtal`. Its SHA-256 enters the checkpoint compatibility record when a bias CV ends in `_xtal`. | required when those CVs are named | path |
| `study.xtal.reference_site2` | Reference of `ligand_rmsd_site2_xtal` and `lddt_pli_site2_xtal` (the ligand's second crystal site). | required when those CVs are named | path |
| `study.xtal.references` | One reference per ligand of a complex with several ligands. | none | mapping `<code>` → path |
| `study.xtal.references.<name>` | Reference of `ligand_rmsd_<name>_xtal`, `<name>` the lower-case CCD code of the ligand (shipped: `gdp`, `gnp`, `mau`). | required when that CV is named | path |
| `study.xtal.trna_reference` | Reference of `trna_rmsd_xtal` and `acceptor_rmsd_xtal` (tRNA against the crystal ternary complex). | required when those CVs are named | path |
| `study.sucos` | Settings of the Runs N' Poses SuCOS CVs. | none | mapping |
| `study.sucos.bundle` | Reference bundle of the SuCOS CVs. Its SHA-256 enters the checkpoint compatibility record when a bias CV reads it. | required when a SuCOS CV is named | path |
| `study.sucos.backend` | Implementation of the exact score: `torch` (the ports, on the device) or `rdkit` (RDKit in a CPU process pool); both give the same numbers. | `torch` | `torch`, `rdkit` |
| `study.amaro` | Settings of the AMARO energy CVs. | none | mapping |
| `study.amaro.compile` | Wraps the AMARO model in `torch.compile`. | `false` | boolean |
| `study.amaro.hutchinson_probes` | Random probes of the Hutchinson estimate behind `amaro_laplacian`. | 4 | positive integer |

### Landscape settings (`study.fes`)

`study.fes` holds the settings of the landscape: the CVs stored with every sample, the 1-D landscape written at every checkpoint and at the end, and the CV dumps.

| Key | Meaning | Default | Values |
|---|---|---|---|
| `study.fes` | Landscape settings. | `{}` | mapping |
| `study.fes.reweight_cv` | CV of the 1-D reweighted landscape. A name not among the stored CVs falls back to the first stored column, with a warning. | `phi` | a stored CV name |
| `study.fes.grid_min` | Lower end of the 1-D landscape grid; also the lower end of the occupancy-freeze box. | −3.14 (required when `study.occupancy_freeze.enabled`) | number |
| `study.fes.grid_max` | Upper end of the 1-D landscape grid and of the occupancy-freeze box. | 3.14 (required when `study.occupancy_freeze.enabled`) | number |
| `study.fes.n_bins` | Bins of the 1-D landscape grid. | 100 | positive integer |
| `study.fes.burnin_fraction` | Fraction of each replica's samples dropped as burn-in by the landscapes and CV dumps of the run. `tps-cofolding analyze` reads the same key with a different default. | 0.1 (run); 0.4 (`analyze`) | 0 to 1 |
| `study.fes.estimators` | Reweighting estimators of the 1-D landscape, one JSON file each: `per_replica` (each walker self-normalised, then averaged), `opes` (direct reweighting by the OPES bias, with the pooling that `replicas.bias_sharing` allows), `mbar` (pooled MBAR over replica and bias epoch). | `[per_replica]` | list of `per_replica`, `opes`, `mbar` |
| `study.fes.cv_names` | CVs of the analysis plane, the first two spanning it. Read by `tps-cofolding analyze`; the run does not read it. | `study.fes.dump_cvs` | list of stored CV names |
| `study.fes.dump_cvs` | Extra CVs evaluated and stored with every sample after the bias CVs, and written to `replica0_cv_dump.json` and `all_replicas_cv_dump.json` at every checkpoint. Every name must be one the run can compute. | none | list of at least 2 CV names |
| `study.fes.dump_grid_min` | Lower grid end per dump CV. | (−3.14, −3.14) | list of numbers, one per dump CV |
| `study.fes.dump_grid_max` | Upper grid end per dump CV; also the box of the bias-saturation check. | (3.14, 3.14) | list of numbers |
| `study.fes.dump_n_bins` | Bins per dump CV. | (72, 72) | list of integers |
| `study.fes.dump_sigma` | Kernel width per dump CV; its first entry is also the kernel width of the 1-D landscape when `bias.params.sigma` is `ADAPTIVE`. | `bias.params.sigma`, else 0.2; with `sigma: ADAPTIVE` (not a width) set it explicitly | list of numbers |
| `study.fes.bias_epoch_stride` | Rounds per bias epoch: at a checkpoint that opens a new epoch the live bias is written to `<output>/bias_epochs/epoch_<n>.json` for the epoch MBAR. 0 writes nothing. | 0 | integer ≥ 0 |
| `study.fes.model_fes` | Plotting profiles of the landscape. Nothing in the package reads this block; accepted, no effect on the run or on `analyze`. | none | mapping |
| `study.fes.model_fes.tempering_mode` | Part of `model_fes`; no effect. | none | shipped: `mw`, `score` |
| `study.fes.model_fes.burnin_fraction` | Part of `model_fes`; no effect. | none | number |
| `study.fes.model_fes.profiles_1d` | Part of `model_fes`; no effect. | none | list |
| `study.fes.model_fes.profiles_1d[].cv` | Part of `model_fes`; no effect. | none | CV name |
| `study.fes.model_fes.profiles_1d[].grid_min` | Part of `model_fes`; no effect. | none | number |
| `study.fes.model_fes.profiles_1d[].grid_max` | Part of `model_fes`; no effect. | none | number |
| `study.fes.model_fes.profiles_1d[].n_bins` | Part of `model_fes`; no effect. | none | integer |
| `study.fes.model_fes.profiles_1d[].sigma` | Part of `model_fes`; no effect. | none | number |
| `study.fes.model_fes.profiles_2d` | Part of `model_fes`; no effect. | none | list |
| `study.fes.model_fes.profiles_2d[].cvs` | Part of `model_fes`; no effect. | none | two CV names |
| `study.fes.model_fes.profiles_2d[].grid_min` | Part of `model_fes`; no effect. | none | two numbers |
| `study.fes.model_fes.profiles_2d[].grid_max` | Part of `model_fes`; no effect. | none | two numbers |
| `study.fes.model_fes.profiles_2d[].n_bins` | Part of `model_fes`; no effect. | none | two integers |
| `study.fes.model_fes.profiles_2d[].sigma` | Part of `model_fes`; no effect. | none | two numbers |
| `study.fes.model_fes.profiles_2d[].label` | Part of `model_fes`; no effect. | none | string |

The stored CV vector of every sample is, in order, `bias.cvs`, then the `study.fes.dump_cvs` not already among them.

### Freeze rules

| Key | Meaning | Default | Values |
|---|---|---|---|
| `study.occupancy_freeze` | Stops OPES deposits on replica 0 (or on the shared bias) once replica 0 has visited enough of the 1-D box: `n_bins` equal-width bins on [`study.fes.grid_min`, `study.fes.grid_max`] along the first stored CV (the first of `bias.cvs`). The freeze never lifts. Writes `occupancy.json`. With `bias.method: none` there is no bias to freeze and the rule only reports occupancy. | off | mapping |
| `study.occupancy_freeze.enabled` | Turns the rule on. | `false` | boolean |
| `study.occupancy_freeze.n_bins` | Equal-width bins of the box. | 20 | positive integer |
| `study.occupancy_freeze.r0_threshold` | Fraction of bins replica 0 must have visited. | 0.50 | 0 to 1 |
| `study.occupancy_freeze.all_rung_threshold` | (The key name says rung; it means all replicas.) Fraction of bins the samples of all replicas together must also have visited; absent, no such condition. | none | 0 to 1 |
| `study.occupancy_freeze.check_interval` | Rounds between checks. | 10 | positive integer |
| `study.opes_convergence_freeze` | Stops OPES deposits once the OPES normalisation (`zed`) and `rct` settle; writes `opes_convergence.json`. | off | mapping |
| `study.opes_convergence_freeze.enabled` | Turns the rule on. | `false` | boolean |

## `bias:`

| Key | Meaning | Default | Values |
|---|---|---|---|
| `bias.engine` | Implementation of the biases. | `torch` | `torch` |
| `bias.method` | The method. `none` is independent generation: no bias, every round regenerates every path. `opes_metad` and `opes_explore` are OPES MetaD and OPES Explore on `bias.cvs`. `opes_composite` is the composite method: one OPES bias per replica (kind `bias.params.kernel_method`) and a multithermal OPES bias on the hotter replicas of a score-tempered ladder. | `opes_metad` | `none`, `opes_metad`, `opes_explore`, `opes_composite` (alias `opes_composite_score_pt`); the bias builder also accepts `restraint`, `opes_multithermal`, `opes_expanded_score_pt`, which no shipped campaign uses |
| `bias.kbt` | Thermal energy of the landscapes and of the reweighting (kJ/mol). The OPES biases the run builds take the `kbt` of their replica, `replicas.configs[].kbt`. | 2.4943398 | positive number |
| `bias.pace` | Rounds between OPES deposits. | 1 | positive integer |
| `bias.cvs` | The biased collective variables, the leading columns of the stored CV vector. Under `none` they are still evaluated for the landscape and the dumps. | `[]` (OPES and composite methods require at least one) | list of CV names |
| `bias.params` | Parameters of the method; unknown keys are ignored. | `{}` | mapping |
| `bias.params.barrier` | Expected barrier of the OPES bias, which sets its initial kernel width and cutoff (kJ/mol). | 5.0 | positive number |
| `bias.params.biasfactor` | OPES bias factor γ; OPES Explore needs it finite. | `barrier / kbt` | number > 1 |
| `bias.params.sigma` | Kernel width: `ADAPTIVE` (estimated from the CV fluctuations) or one number per CV. | required for OPES and composite methods | `ADAPTIVE` or numbers |
| `bias.params.sigma_min` | Lower bound of each CV's kernel width. | 0 per CV | list of numbers, one per bias CV |
| `bias.params.adaptive_sigma_stride` | Rounds over which an `ADAPTIVE` width is estimated; refused when `sigma` is not `ADAPTIVE`. | 10 × `bias.pace` | integer ≥ `bias.pace` |
| `bias.params.compression_threshold` | Distance (in kernel widths) below which a new kernel merges into an existing one. | 1.0 | positive number |
| `bias.params.recursive_merge_off` | `true` merges a new kernel once, without repeating the merge. | `false` (recursive merging) | boolean |
| `bias.params.max_bias_height_kbt` | Caps every kernel height at this many `kbt`. | none (no cap) | positive number |
| `bias.params.update_until` | Last round with deposits; later rounds use the bias as it stands. Applied again on resume. `null` deposits for the whole run. | `null` | integer or `null` |
| `bias.params.nlist` | Evaluates the bias through a neighbour list of kernels. | `false`; `true` when `nlist_parameters` is given | boolean |
| `bias.params.nlist_parameters` | Neighbour-list cutoff factor (> 1) and update fraction (> 0). | (3.0, 0.5) | two numbers |
| `bias.params.deposit_weight_mode` | Weight of each deposit: `vanilla` (unit), `path_weight` (the walker's path weight relative to the untempered replica) or `mbar_live` (MBAR weights refreshed during the run). | `vanilla` | `vanilla`, `path_weight`, `mbar_live` |
| `bias.params.kernel_method` | Composite method only: kind of the per-replica OPES bias. Refused under `none`. | `opes_explore` | `opes_metad`, `opes_explore` |
| `bias.params.multithermal_start_replica` | Composite method only: index of the first replica that carries a multithermal bias; every replica from there on must set `multithermal_temp_max`. Refused under `none`. | 4 | integer ≥ 0 |
| `bias.params.observation_steps` | Composite method only: energies the multithermal bias collects before it sets its temperature grid and starts biasing. | 100 | positive integer |

## `replicas:`

| Key | Meaning | Default | Values |
|---|---|---|---|
| `replicas.mode` | Layout of the ladder. `mw` makes every `configs` entry a walker group of `n_walkers` walkers sharing one target (any `n_walkers` > 1 does the same); `cv_tempering` ladders differ only by `bias_scale`. A tempering name here acts as `replicas.preset`. | none | `mw`, `cv_tempering`, or a preset name |
| `replicas.preset` | How a replica's `(γ, c)` (score scale, noise scale) is read: `score` = (`score_scale`, 1); `noise` = (1/c², `noise_scale`); `joint` = (`score_scale`, `noise_scale`); `thermal` writes each replica as `beta_scale` (temperature T0/`beta_scale`) and derives the rest. Absent, both knobs are read as given. Must agree with a tempering `replicas.mode`. | none | `score`, `noise`, `joint`, `thermal` (aliases `score_tempering`, `noise_tempering_edm`, `joint_tempering`) |
| `replicas.bias_sharing` | `per_group` gives every group its own OPES bias; `global` gives the whole ladder one bias. The composite method requires `per_group`. | `per_group` | `per_group`, `global` |
| `replicas.exchange_interval` | Rounds between replica-exchange sweeps; 0 disables exchange. Outside walker-group and score-tempered ladders it must equal max(1, `bias.pace` // 10). | 1 | integer ≥ 0 |
| `replicas.configs` | The replicas (walker groups under `mode: mw`), coldest first; the first must be untempered (`score_scale` = `noise_scale` = 1) in a walker-group ladder. `replicas.replicas` is accepted as its alias. | required | non-empty list |
| `replicas.configs[].kbt` | Thermal energy of the replica's bias (kJ/mol); uniform across a walker-group or tempered ladder. | required | positive number |
| `replicas.configs[].score_scale` | γ, the score scale of the replica; below 1 the replica is hotter. | 1.0 | positive number |
| `replicas.configs[].bias_scale` | Factor on the replica's bias; must be 1.0 under the composite method. | 1.0 | number |
| `replicas.configs[].n_walkers` | Walkers in the group. | 1 | positive integer |
| `replicas.configs[].multithermal_temp_max` | Highest temperature (K) of the replica's multithermal bias (composite method, replicas from `multithermal_start_replica` on). `temp_max` is accepted as its alias. | none | temperature ≥ the temperature of `kbt` |

## Keys the shipped campaigns do not set

These keys are read by the release and none of the 80 campaigns sets them.

| Key | Meaning | Default | Values |
|---|---|---|---|
| `replicas.configs[].noise_scale` | c, the noise scale of the replica. | 1.0 | positive number |
| `replicas.configs[].beta_scale` | Temperature factor of a `thermal` replica; refused under any other preset. | 1.0 | positive number |
| `study.exchange_prob` | Exchange probability per round under `move_schedule: mixture`. | 0.5 | 0 < p < 1 |
| `study.deposit_timing` | `inline` deposits during each walker's move; `end_of_round` deposits once per replica after the round's moves, exchange and collection. | `inline` | `inline`, `end_of_round` |
| `study.checkpoint.terminal_export` | Writes the partial `tps_terminal_ensemble.npz` at every checkpoint. | `true` | boolean |
| `study.structure_dump.mmcif_walkers` | Writes mmCIF files for only the first this-many walkers of a snapshot; the npz holds all. | all walkers | positive integer |
| `study.pcn.noise_frame` | Frame in which the stored noise of a path that an exchange moved is refreshed: `holder` (the replica that holds it) or `stored`. | `holder` | `holder`, `stored` |
| `study.shoot_edm_p_mean`, `study.shoot_edm_p_std` | Mean and standard deviation of ln(σ/σ_data) in the `edm` shooting-index distribution. | −1.2, 1.5 | numbers |
| `bias.walls` | One-sided walls on CVs, `[{cv, at, kappa, kind: upper\|lower}]`, added to the bias; refused under `none` and `opes_composite`. | none | list |

## Collective variables of the shipped campaigns

These are the names in `bias.cvs`, `study.fes.cv_names`, `study.fes.dump_cvs`, `study.fes.reweight_cv` and `study.fes.model_fes.profiles_1d[].cv`. The generic builder reports distances and RMSDs in nm; the chignolin builder (`system.benchmark: chignolin`) reports them in Å; the crystal, tRNA and SuCOS CVs carry their own units.

| CV | Meaning | Unit |
|---|---|---|
| `well` | Double well: the coordinate along which the two wells lie. | model units |
| `spectator` | Double well: the first Gaussian coordinate that carries no well. | model units |
| `d_asp3n_gly7o` | Chignolin: distance Asp3 N – Gly7 O (a hairpin hydrogen bond). | Å |
| `d_asp3n_thr8o` | Chignolin: distance Asp3 N – Thr8 O. | Å |
| `rg` | Radius of gyration. | Å (chignolin), nm (generic) |
| `end_to_end` | Distance between the first and the last selected atom. | Å (chignolin), nm (generic) |
| `rmsd_to_<state>` | Kabsch RMSD to the reference state `study.reference_states.<state>`, over its residue selections when given. Shipped states: `apo`, `holo`, `gdp_form`, `gtp_form`, `gdp_switch1`, `gtp_switch1`, `dfg_in`, `dfg_out`, `atp_holo`, `lipid_open`, `aloop_active`, `ac_active`, `bound`. | nm |
| `ligand_rmsd` | Ligand heavy-atom RMSD to the reference pose in `study.native_cache_dir`. | nm |
| `ligand_pocket_dist` | Distance between the ligand heavy-atom centre and the binding-pocket Cα centre. | nm |
| `ligand_contacts` | Smooth count of pocket heavy-atom – ligand heavy-atom contacts (switching function, r0 = 3.5 Å). | count |
| `ligand_rmsd_xtal` | Symmetry-corrected ligand heavy-atom RMSD to the crystal pose after a Kabsch fit of the binding-site backbone (`study.xtal.reference`). | Å |
| `lddt_pli_xtal` | LDDT-PLI against the crystal complex: fraction of protein–ligand distances preserved. | 0 to 1 |
| `ligand_rmsd_site2_xtal`, `lddt_pli_site2_xtal` | The same two scores against the ligand's second crystal site (`study.xtal.reference_site2`). | Å; 0 to 1 |
| `ligand_rmsd_gdp_xtal`, `ligand_rmsd_gnp_xtal`, `ligand_rmsd_mau_xtal` | `ligand_rmsd_xtal` of one ligand of several, against `study.xtal.references.<code>`. | Å |
| `trna_rmsd_xtal` | RMSD of the tRNA phosphorus atoms after a Kabsch fit of the protein Cα onto the crystal ternary complex (`study.xtal.trna_reference`). | Å |
| `acceptor_rmsd_xtal` | The same for the acceptor end (3′-terminal nucleotides and the esterified amino acid). | Å |
| `sucos_shape_pocket_qcov` | The Runs N' Poses score: maximum over reference systems of pocket coverage × SuCOS after shape alignment (`study.sucos.bundle`). | 0 to 1 |
| `sucos_protein_pocket_qcov` | Maximum over reference systems of pocket coverage × SuCOS with the reference ligand carried by the pocket superposition. | 0 to 1 |
| `sucos_shape` | Maximum SuCOS after shape alignment. | 0 to 1 |
| `sucos_protein` | Maximum SuCOS after the pocket superposition. | 0 to 1 |
| `pocket_qcov` | Maximum fraction of the walker's pocket residues that align to a reference pocket. | 0 to 1 |
| `sucos_ref` | Index of the reference system that attains `sucos_shape_pocket_qcov`. | index |
| `amaro_energy` | AMARO coarse-grained protein energy relative to the native structure (the raw model energy when no reference coordinates are loaded). | kJ/mol |
| `amaro_force_sq` | Squared norm of the AMARO force. | (kJ/mol/Å)² |
| `amaro_laplacian` | Hutchinson estimate of the Laplacian of the AMARO energy (`study.amaro.hutchinson_probes`). | kJ/mol/Å² |
| `pocket_plddt`, `ligand_plddt`, `plddt`, `mean_plddt`, `complex_plddt`, `complex_iplddt` | Boltz-2 `ConfidenceModule` pLDDT aggregates (pocket heavy atoms, ligand heavy atoms, mean atom pLDDT, complex token pLDDT, interface-weighted complex pLDDT). | 0 to 1 |
| `resolved_fraction` | Mean predicted resolved probability across active tokens or atoms from the 2-class Boltz-2 resolved head. | 0 to 1 |
| `ptm`, `iptm`, `ligand_iptm`, `protein_iptm`, `confidence_score` | Boltz-2 predicted TM-score, interface TM-scores, and `0.8 * complex_plddt + 0.2 * iptm` (falling back to `ptm` for monomers). | 0 to 1 |
| `complex_pde`, `complex_ipde` | Boltz-2 predicted distance error aggregates over complex and interface token pairs. | Å |
| `boltz_affinity`, `boltz_binder_prob` | Pose-conditioned Boltz-2 `AffinityModule` (`boltz2_aff.ckpt`) `log10(IC50 / uM)` and binary binder probability (`study.affinity` configures `checkpoint`, `binder_chain`, `mw_correction`, `batch_size`). | `log10(uM)`; 0 to 1 |
| `boltz_vdw_overlap`, `boltz_geom_violation` | Boltz-2 analytical inter-chain VdW overlap energy and sum of stereochemical/connection flat-bottom violation energies at `t = 0`. | potential units |

The double-well model returns `well` and `spectator`, in this order, whatever names `bias.cvs` gives them.

## Relative paths

A relative path of an input named in a campaign (`system.boltz_yaml`, `study.reference_states.<name>.native_x1_npz`, the crystal and SuCOS references, ...) is looked for, in order, under

1. the explicit root, `--root` of `tps-cofolding run` (or `root=` of the Python entry points),
2. the current working directory,
3. the folder of the campaign file.

The first place where the path exists wins. An input found nowhere raises an error naming every place tried and the key the path came from. A cache that is read when present and built otherwise (`system.boltz_prep_dir`, `study.topo_npz`, `study.native_cache_dir`) is used where it exists and otherwise goes where an output would. Outputs, including the relative `--output` folder, go under the explicit root, else under the working directory. Absolute paths and paths starting with `~` are taken as they are. The campaign file itself is looked for under `--root`, then the working directory. The shipped campaigns name their inputs relative to the repository root, so they run from the repository root, or from anywhere with `--root` pointing at it.

## Checking a campaign

`tps-cofolding run CAMPAIGN --output DIR --rounds 1 --dry-run` checks a campaign without loading the model: it refuses a launch with `WORLD_SIZE` > 1, finds the campaign file, refuses the keys of features this release does not include, parses `replicas:` and `bias:`, prints the replica layout as JSON and exits. The checks that need the model, the files and the method (combinations of method and ladder, CV names, input files, structure-dump topology) run when the run starts, before the first round.

## Keys this release refuses

### Features this release does not include

| Key or value | Condition | Refusal |
|---|---|---|
| `study.particle_gibbs_n`, `study.particle_gibbs_n_r0`, `study.particle_gibbs_n_hot` | any value other than 0 | this release does not include the particle Gibbs (conditional SMC) move |
| `study.shoot_mode` | any value other than `single` or empty | this release does not include particle Gibbs shooting |
| `study.n_particles`, `study.pg_ess_threshold`, `study.pg_ancestor_sampling` | present | this release does not include particle Gibbs shooting |
| `study.cv_be_prob` | any value other than 0 | this release does not include the terminal move (a backward-Euler proposal of the terminal CV) |
| `study.pathwise_mh` | true | this release does not include the exact pathwise acceptance |
| `study.opes_steer_lambda` | any value other than 0.0 | this release does not include OPES coordinate steering |
| `study.steer_cv_names` | non-empty | this release does not include OPES coordinate steering |
| `rollout.integrator`, `system.integrator`, `study.integrator` | `euler`, `reverse_sde`, `reverse_sde_euler`, `euler_sde`, `stochastic_heun`, `heun_sde` | this release does not include the reverse-SDE Euler kernel or the stochastic Heun integrator |
| `study.strict_layout` | present | this release does not check reference coordinates against an atom-layout file |
| `study.holo_fallback_ensemble` | present | this release does not rebuild reference coordinates from a deposited structure |
| `replicas.regrow_exchange` | present | this release does not include the guided regrow-exchange move |
| `replicas.mode` or `replicas.preset` | `fdt_tempering`, `cv_umbrella` | this release does not include these ladders (`preset: noise` and `bias.method: restraint` cover them) |
| `bias.params.oneopes_mode` | `multiple_walkers` | walker sharing is `replicas.configs[].n_walkers` with `replicas.bias_sharing` |
| `bias.engine` | anything but `torch` (including `plumed`) | this release includes the torch engine only |
| `bias.method` | `metad`, `oneopes_composite` | this release includes the torch engine only |
| `study.tube_prob`, `study.tube` | present | this release names them `study.pcn_prob` and `study.pcn` |
| `study.pcn.alpha`, `.schedule`, `.K`, `.sigma_max`, `.sigma_min`, `.schedule_power` | present | the move has one correlation, `study.pcn.rho` |
| `system.denoiser_variant`, `system.boltz_ipa_endpoint` | set and not false | this release samples the pretrained Boltz-2 score model only |
| `adjoint_sde.training_mode` | non-empty | this release contains no training code |
| `adjoint_sde.control_adapter` | `enabled: true` | this release contains no trained control adapter |
| `study.model_id` (or `--model-id`) | anything but `boltz2`, `toy_double_well` | this release samples pretrained Boltz-2 and the analytic double well |
| `system.benchmark` | `alanine`, `ala2`, `alanine_dipeptide` | this release does not include the alanine dipeptide benchmark |
| environment `WORLD_SIZE` | > 1 | this release does not include shooting spread over several ranks; run one process per campaign |

### Values and combinations the campaign checks refuse

| Keys | Condition |
|---|---|
| `bias.method: none` with `bias.params` | `bias.params` holds `kernel_method`, `multithermal_temp_max`, `multithermal_start_replica`, `score_scales` or `noise_scales` |
| `bias.method: none` with `study.reshuffle_prob` | any value other than 1.0 |
| `bias.method: none` with `study.pcn_prob` | > 0 |
| `bias.method: none` with `study.move_schedule` | anything but `composed` |
| `bias.method: none` with `bias.walls` | any wall |
| `bias.method: opes_composite` with `bias.cvs` | empty |
| `bias.method: opes_composite` with `replicas.bias_sharing` | a walker-group ladder with anything but `per_group` |
| `bias.method: opes_composite` with `bias.params.multithermal_start_replica` | < 0, or a replica from that index on without `multithermal_temp_max` |
| `bias.method: opes_composite` with `replicas.configs[].bias_scale` | any value other than 1.0 |
| `bias.method: opes_composite` with `bias.params.kernel_method` | anything but `opes_metad`, `opes_explore` |
| `bias.method: opes_composite` with `bias.walls` | any wall |
| `bias.method: opes_expanded_score_pt` | `replicas.bias_sharing` not `global`, `deposit_weight_mode` not `vanilla`, a `bias_scale` ≠ 1 or an `n_walkers` ≠ 1 |
| OPES methods with `bias.params.sigma` | absent |
| `bias.params.adaptive_sigma_stride` | set while `sigma` is not `ADAPTIVE`, or smaller than `bias.pace` |
| `bias.params.aux_cvs` | with a walker-group ladder outside the composite method; on a group of several walkers in the composite method; with a `bias_scale` ladder; with a `(γ, c)` ladder other than `score` |
| `bias.params.local_explore` | with a walker-group ladder |
| `study.reshuffle_prob` + `study.pcn_prob` | > 1 |
| `study.move_schedule` | not `composed` or `mixture`; `mixture` with `replicas.exchange_interval` 0 or fewer than 2 replicas |
| `study.exchange_prob` | outside (0, 1) |
| `study.deposit_timing` | not `inline` or `end_of_round`; `end_of_round` with more than one walker per call, auxiliary biases, or a bias that reads the whole CV vector (composite, walls) |
| `study.terminal_reshoot_dgamma` | set without `study.allow_biased_terminal_reshoot: true` |
| `study.shoot_index_mode` | not `uniform` or `edm` |
| `study.pcn` | a key other than `rho`, `full_seed`, `noise_frame`, `augmentation`, `refresh_initial_at_zero`; `rho` outside [0, 1] |
| `study.structure_dump` | `interval_rounds` < 1, a `scope` other than `all_walkers`, a format other than `npz`, `mmcif`, an `mmcif_walkers` that is not a positive integer, or `mmcif` without a resolvable topology |
| `study.checkpoint.resume` | `required` without a checkpoint in the output folder; `never` with one |
| `study.seed` (or `--seed`) | differs from the seed of the checkpoint being resumed |
| `study.fes.dump_cvs` | fewer than 2 names, or a name the run cannot compute |
| `study.occupancy_freeze.enabled: true` | without `study.fes.grid_min` and `study.fes.grid_max` |
| `study.reference_states.<name>` | missing for a named `rmsd_to_<name>`; `align_residues` without `measure_residues` or the reverse; `atoms` not `CA`, `backbone`, `heavy`; a selection that matches no atom; a reference built in the compacted `query_aligned_ca` layout |
| `rollout.integrator` | a name outside the known set |
| `adjoint_sde.tempering_direction` | a direction of the other sampler family; `bandpass` without `replicas.preset: thermal` |
| `adjoint_sde.schedule_power` | negative or not finite |
| `replicas` | absent or not a mapping; `configs` absent or empty |
| `replicas.exchange_interval` | < 0; outside walker-group and score-tempered ladders, ≠ max(1, `bias.pace` // 10) when > 0 |
| `replicas.mode`, `replicas.preset` | an unknown name; a preset that disagrees with a tempering mode |
| `replicas.bias_sharing` | not `per_group` or `global` |
| `replicas.configs[].n_walkers` | < 1 |
| `replicas.configs[].beta_scale` | set without `replicas.preset: thermal`; ≤ 0 |
| `replicas.configs[].score_scale`, `noise_scale` under `preset: thermal` | `score_scale` set; `noise_scale` set under `af3` |
| walker-group ladder (`mode: mw` or any `n_walkers` > 1) | non-uniform or non-positive `kbt`; a non-positive scale; no group at `score_scale` = `noise_scale` = 1, or such a group not first; umbrella or `temperature_scale` replicas |
| `replicas.preset: score` (single walkers) | non-uniform `kbt`; no replica at `score_scale` 1; every replica at 1 |
| `replicas.preset: noise`, `joint` | non-uniform `kbt`; no untempered replica; no tempered replica |

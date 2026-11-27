# Reproducing the paper

This folder holds everything that is particular to the paper: the run definitions of its 75 cells, the model
inputs, the launch files, the scripts that wrote the run definitions and prepared their inputs, the analysis
package `tps_cofolding_paper`, and the list of data files a reader fetches. The sampler itself is the package in
`src/`; nothing here is imported by it.

A **cell** is one run of one method on one target. `index.yaml` lists every cell with its case, target, method,
campaign file, model input, random-number seed, walkers, replicas and the round the paper analysed
(`analysed_round`). Nine cells were run but are read by no figure or number of the paper (the EF-Tu swing row of
the table of systems, the two OPES cells of p38α without ligand, and the two activation cells); for them
`analysed_round` is empty and `not_analysed` says why.

There are two ways in. Without GPUs, a reader fetches the analysis products (the weighted samples of every cell,
the landscape documents, the histories of the comparison of methods) and runs the analysis commands from there.
With GPUs, a reader runs the cells, or some of them, and then the same analysis from the run outputs.

## Layout

| Folder or file | What it holds |
|---|---|
| `index.yaml` | every cell: case, target, method, campaign, model input, seed, walkers, replicas, analysed round |
| `campaigns/` | the 75 run definitions exactly as run, by case: `matrix`, `p38_two_site`, `eftu_inputs`, `runs_n_poses`, `activation` |
| `inputs/boltz/` | the Boltz-2 model inputs the campaigns name |
| `inputs/msa/` | the multiple-sequence alignments exactly as the runs read them |
| `inputs/forcefields/` | extra force-field parameters of the EF-Tu systems |
| `inputs/tables/` | replica plans and the width table of the collective variables |
| `launch/` | `run_cell.sh` (one cell on one GPU), `submit.sh` (Slurm), `site.env.example`, `cell.py`, and `cells/<case>.tsv` (walkers per model call and round ceiling of every cell) |
| `generators/` | the scripts that wrote `campaigns/`; `python -m reproduce.generators --out <folder>` writes all 75 files byte for byte |
| `prepare/` | the scripts that built the prepared model inputs, reference coordinates, crystal references and SuCOS bundles |
| `paper_analysis/` | the package `tps_cofolding_paper`: one subpackage per analysis, each with a command line |
| `data/index.jsonl` | every data file a reader fetches, with its source, size and SHA-256 |
| `toy_double_well/` | the analytic double well of the Supplementary Information, independent of the package |

`data/` is otherwise not tracked: `tps-cofolding fetch` fills it.

## Fetching data

`tps-cofolding fetch` reads `data/index.jsonl` and downloads what a cell, a case or a command needs, checks every
file against its size and SHA-256, and resumes partial downloads. A file already in place is kept when it agrees with the index and never
replaced without `--force` when it does not. Run it from the repository root.

```bash
pip install -e ".[fetch]"                                 # huggingface_hub and pyarrow: optional, plain HTTPS without the first; the second cuts the neighbour tables
tps-cofolding fetch --all --dry-run                        # what there is and how much
tps-cofolding fetch --cells matrix/chignolin/iid            # the run inputs of one cell
tps-cofolding fetch --case p38_two_site                     # every cell of a case
tps-cofolding fetch --for landscapes:analyze --tier product # what one analysis command starts from
tps-cofolding fetch --for landscapes:cache --tier run_output --runs /big/disk/runs
```

Files go to `reproduce/data/` (run inputs and references), the root of the analysis products (`--analysis`, or
`TPS_PAPER_ANALYSIS`, else `reproduce/data/analysis`), the root of the run outputs (`--runs`, or `TPS_PAPER_RUNS`,
else `reproduce/data/runs`), the Boltz-2 weights folder (`--boltz-cache`, or `BOLTZ_CACHE`, else `~/.boltz`) and
the AMARO folder (`--amaro-dir`, else `reproduce/data/amaro`). The analysis commands read the same environment
variables, so setting `TPS_PAPER_ANALYSIS` and `TPS_PAPER_RUNS` once serves both.

Each entry names its source:

- `hf`: the public Hugging Face dataset `muhammadhasyim/tps-cofolding-paper-data` at a pinned commit, laid out by
  the case studies of the paper below `paper/` (see the end of this file); the index format also allows one member
  of a tar shard, read by byte range, which no entry uses any more;
- `boltz`: the Boltz-2 weights (`boltz2_conf.ckpt`, and `mols.tar`, unpacked into `mols/`) from the repository
  Boltz 2.2.1 downloads them from itself, at a pinned commit; the same files land in the same folder when Boltz
  runs for the first time;
- `zenodo`: the similarity table of the Runs N' Poses benchmark (`all_similarity_scores.parquet`, DOI
  10.5281/zenodo.14794785);
- `derived`: the Runs N' Poses neighbour tables, cut out of that table (needs `pyarrow`); they equal byte for
  byte the tables the paper's runs and SuCOS bundles were built from;
- `rcsb`: crystal structures from the RCSB file server;
- `pending_upload`: not public yet. `fetch` lists these and skips them. Since release v1 no entry of the index
  has this source.

The AMARO weights, which the three Runs N' Poses cells and the AMARO energies need, are distributed by their
authors under CC BY-NC-ND 4.0 (Hugging Face `compsciencelab/AMARO`). This repository does not redistribute them:
`fetch` downloads them from the authors' repository only with `--accept-licence`. Point the runs at them with
`TPS_AMARO_CKPT=<folder>/amaro_v1.0.ckpt` (the campaigns' `study.amaro.checkpoint` key does the same), and install
torchmd-net (`pip install -e ".[amaro]"`; the paper used torchmd-net 2.6.2).

## Running cells

One cell on one GPU, from the repository root:

```bash
tps-cofolding fetch --cells matrix/chignolin/iid
reproduce/launch/run_cell.sh matrix chignolin iid                 # resumes from its newest checkpoint when restarted
DRY_RUN=1 reproduce/launch/run_cell.sh matrix chignolin iid       # check the campaign on the CPU
ROUNDS=10000 reproduce/launch/run_cell.sh matrix chignolin iid    # stop at another round
python reproduce/launch/cell.py --list                            # every cell
```

`run_cell.sh` calls `tps-cofolding run` with the campaign, the walkers per model call and the round ceiling of
`launch/cells/<case>.tsv` and the seed of `index.yaml`, and sets what the paper's runs set: one thread for the
numerical libraries, expandable CUDA memory segments, four compiled batch sizes, checkpoints written in the
background, and a Triton cache per job. A cell whose ceiling was changed between submissions (`null` in its cell
list) ends at 5,000 rounds, the last ceiling of every such cell. The run folder is
`runs/<case>/<target>/<method>` (`OUTPUT_ROOT` replaces `runs`). The analysis tables name the run folders of the
archived runs (`archived_run` in `paper_analysis/tps_cofolding_paper/landscapes/cells.tsv`); a reader who runs
cells points `--runs` at a tree laid out that way.

On a Slurm cluster, copy `launch/site.env.example` to `launch/site.env`, fill in the account, partition and
environment activation of the site, and submit:

```bash
reproduce/launch/submit.sh matrix chignolin iid
reproduce/launch/submit.sh --case eftu_inputs
DRY_RUN=1 reproduce/launch/submit.sh --case matrix                # print the sbatch commands
```

A job asks for one GPU and is signalled 30 minutes before its time limit; the run then writes a checkpoint after
the round in flight and stops, and the requeued job resumes it.

A rerun is not expected to repeat the paper's samples bit for bit: the paper's cells ran the compiled model in
bfloat16 on several GPU types, and the order of floating-point reductions differs between devices.

### Before a cell can run

- **Prepared model inputs.** The campaigns name the Boltz-2 preprocessing of their model inputs
  (`reproduce/data/boltz_prep/...`). `fetch` gets them; `python -m reproduce.prepare.boltz_prep`
  rebuilds them from `inputs/boltz/` and `inputs/msa/` (14 of 16 rebuild identically; for MAP2K1 and p38α–SB203580
  two or three entries of the ligand's distance-bound table differ by at most 0.05 Å with the current RDKit).
- **References.** The reference coordinates (`bm_targets/`), crystal references (`xtal_refs/`) and SuCOS bundles
  (`sucos_refs/`) come from `fetch`, or from the builders in `prepare/` (see its docstrings).
- **p38α with SB203580.** The runs of the five `matrix/oneopes_mdd_1a9u_*` campaigns named a `bound` reference
  with 5,664 atom rows and rebuilt it at start-up in their 2,880-row layout from a structure file that is no longer
  available. `prepare/mdd_bound_reference.py` builds the same reference in the live layout
  (`reproduce/data/bm_targets/mdd/1a9u_bound_native_x1.npz`, in the index), and the five campaigns name it. This
  is the one value in which a shipped campaign differs from the run as made; the RMSD to the bound state it gives
  equals the value the runs recorded to 0.0002 nm.
- **Runs N' Poses.** The three cells need the AMARO weights and torchmd-net (above).

## Figures and case studies

For each figure: the cells behind it, the analysis commands (all `python -m tps_cofolding_paper.<command>`, with
`--analysis` and `--runs` or the environment variables above), and where a reader without GPUs starts. The package
`tps_cofolding_paper` is not installed with `tps-cofolding`; run the commands from the repository root with
`export PYTHONPATH=$PWD/reproduce/paper_analysis`. Compute
is in device-hours of one GPU type up to the analysed round, from
`paper_analysis/tps_cofolding_paper/methods_comparison/compute.tsv`; it is not tabulated for the EF-Tu inputs and
the Runs N' Poses cells.

### The sampling panels of the first figure

Cells: `matrix/eftu_cryptic/*` (EF-Tu protein: independent generation, OPES MetaD, OPES Explore and the composite
cell's replica ladder). Command: `figure1` (stages `visits`, `ladder`, `landscapes`, `ladder_landscape`,
`bias_build_up`); it reads the CV dumps, deposit journals, frozen bias and restart state of these cells
(`fetch --for figure1`, 48 GB of run outputs, all public). Compute: about 540 device-hours for the five cells.

### Exploration against exploitation, coverage and error laws

Cells: the five methods on chignolin, Src, MAP2K1–FZC, EF-Tu protein, p38α–SB203580, p38α with 4-FPP, with
SB203580 and 4-FPP, and without ligand (38 cells). Command: `methods_comparison` (steps `scores`, `laws`, `walks`,
`model`). Without GPUs: `fetch --for methods_comparison:scores --tier product` gets the stored histories of the
cells (public); `scores` and `laws` run from them on a CPU in minutes. `walks` also reads `samples.csv` of 11
cells (public). `model` (the Gaussian model of the shooting move) needs no data. Compute of the cells: about
3,250 device-hours.

### Landscapes, states and strings of the case studies

Cells: the 41 cells of `paper_analysis/tps_cofolding_paper/landscapes/cells.tsv` (chignolin, Src, MAP2K1–FZC,
EF-Tu protein, the four p38α contexts and the three Runs N' Poses complexes). Commands:

1. `landscapes cache`: the weighted samples of each cell from its run folder (epoch MBAR for an OPES cell,
   self-normalised importance sampling on the untempered replica of a composite cell, uniform weights for
   independent generation), stored as `landscape_cells/<target>__<method>.npz`;
2. `landscapes analyze`: from the cell files to the landscape documents (pooled and per-method surfaces with
   bootstrap error, states, transition states, strings, the consensus of the methods);
3. `structures`: the representative structure of every state and transition state, from the terminal ensembles.

Without GPUs: `fetch --for landscapes:analyze --tier product` gets the 41 cell files (600 MB, public) and
`landscapes analyze` runs from them. `landscapes cache` from the run outputs needs about 290 GB (public);
`structures` reads the terminal ensembles (about 565 GB).

### Chignolin

Cells: `matrix/chignolin/*`. Commands: `landscapes`, `structures`, `chignolin_misfold` (the misfolded hairpin and
the ring-distance landscape of the Supplementary Information; it reads the 5,403 structures the cells dumped), `adiabatic_mapping.run chignolin amber` and `amaro` (dragged energies along the string).
Compute: about 80 device-hours.

### Src kinase

Cells: `matrix/src/*`. Commands: `landscapes`, `structures`, `experiment src-clamp`, `experiment src-direction`,
`adiabatic_mapping.run src amber`. Compute: about 610 device-hours.

### MAP2K1 with FZC

Cells: `matrix/map2k1/*`. Commands: `landscapes`, `structures`, `experiment mek1-scan`, `mek1-score`,
`mek1-report` (the training ligands at the two amine sites; they read the neighbour table of 7XLP, derived from
Zenodo), `adiabatic_mapping.run mek1 amber`. Compute: about 480 device-hours.

### p38α in two ligand contexts

Cells: `p38_two_site/p38a_4fpp/*`, `p38_two_site/p38a_sb203580_4fpp/*` and, for the comparison without ligand,
`p38_two_site/p38a_apo/{iid,composite_metad,composite_explore}`. Commands: `landscapes`, `structures`,
`experiment p38-poses`, `experiment rotamers` (these two read the structures dumped up to round 5,000, beyond the
analysed rounds), `experiment flexibility` (per-residue RMSF against the crystal displacement),
`adiabatic_mapping.run p38_sb2_gg5 amber`. Compute: about 1,040 device-hours for the three contexts.

### EF-Tu: the translation cycle, nucleotide-free protein, GTP branch, GDP, aurodox

Cells: `eftu_inputs/*` (five inputs, five methods each; `analysed_round` and where each cell finished are in
`paper_analysis/tps_cofolding_paper/eftu/cells.tsv`). Commands, in order: `eftu cache`, `eftu analyze`,
`eftu valid`, `eftu structures`, `eftu routes`, then `eftu chances`, `accuracy`, `motions`, `contacts`, `members`,
`handedness aurodox`, and the EF-Tu systems of `adiabatic_mapping`. Without GPUs: `fetch --for eftu:analyze
--tier product` gets the 25 cell files (310 MB). The analysed checkpoints, the terminal ensembles (about 190 GB)
and the planes are in `paper/04_eftu/` of the dataset, one folder per input.

### Runs N' Poses complexes

Cells: `runs_n_poses/*` (8A3A–KYR, 8C3U–T9C, 8CJG–UV3; composite MetaD on the exact SuCOS score). Commands:
`landscapes`, `structures`, `runs_n_poses scores spread`, `handedness census`, `adiabatic_mapping.run_exact`.
Needs the AMARO weights to run.

### Comparison with experiment and with the training set (Supplementary Information)

Commands: `experiment moments`, `flexibility`, `basin-table`, `profiles`, `eftu-gdp`, `equilibria`,
`fetch-chains`, `deposited`, `p38-precedents`, `tyr35-census`. They read the stored moments of the ensembles, the
crystal references and the deposited chains (`fetch --for experiment`). `fetch-chains`, `p38-precedents` and
`tyr35-census` query the RCSB search service themselves.

### Dragged energies (adiabatic mapping)

`python -m tps_cofolding_paper.adiabatic_mapping.run <system> <amber|amaro>` drags a system along its string from
several starts; `report`, `discrepancy`, `overview` and `direct_relax` turn finished drags into the numbers of the
paper. They read the landscape documents and structures above and the force-field parameters in
`inputs/forcefields/`, and need OpenMM with AmberTools (`pip install -e ".[forcefields]"`, AmberTools from
conda-forge). `fetch --for adiabatic_mapping` gets the stored drags (about 3 GB).

### The analytic double well

`toy_double_well/` reproduces the checks of the Supplementary Information on a one-dimensional double well on
one CPU core in minutes; see its README.

## The dataset

Every `hf` entry of the index is a file of the public dataset
[`muhammadhasyim/tps-cofolding-paper-data`](https://huggingface.co/datasets/muhammadhasyim/tps-cofolding-paper-data)
below `paper/` (11,935 files, 1.3 TB), at one pinned revision. The folders follow the parts of the Results
(`01_exploration_vs_exploitation/`, `02_single_funnel/`, `03_two_well/`, `04_eftu/`, `05_memorization/`), with
`inputs/` for the prepared model inputs and references. Inside a part there is one folder per system and one per
method, with the cell's run outputs under `run/` (at the paths the sampler wrote) and its analysis products under
`products/`, and the products of a whole system sit in the system's own `products/`. The README of every folder
describes the system, the figure panels it serves, the cells and every file, and `paper/README.md` gives the file
formats with snippets that read each format. Documents among the products name their files in the form of the
index (`{analysis}/...`, `{runs}/...`, `reproduce/data/...`).

`reproduce/data/layout.tsv` gives the place of every index entry in the dataset, next to the earlier source of each
entry. Until 27 Nov 2026 the entries pointed into the dataset now called
[`muhammadhasyim/tps-cofolding-additionals`](https://huggingface.co/datasets/muhammadhasyim/tps-cofolding-additionals)
(below `release/v1/` and `outputs/`, and 292 members of the tar shards below `archives/`). That dataset is the
research store behind the paper (cold-tier tar shards, recovery maps, backup catalogs, the raw outputs of every
run), and the reproduction needs no file of that store. The copies in `paper/` were checked against the size and
SHA-256 of every entry, and the former tar members are now plain files.

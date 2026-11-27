# tps-cofolding

Transition path sampling with OPES biases and score-tempered replica exchange on the Boltz-2 co-folding model,
and the analysis of the samples into landscapes, states, strings and chances.

This is the code of the paper

> M. R. Hasyim, *What Do Co-Folding Models Learn? Insights from Enhanced Transition Path Sampling*,
> arXiv:2611.30062 (2026).

The data of the paper are in the public Hugging Face dataset
[`muhammadhasyim/tps-cofolding-paper-data`](https://huggingface.co/datasets/muhammadhasyim/tps-cofolding-paper-data)
(release `release/v1/`), and `tps-cofolding fetch` downloads them.

## What the methods are

A diffusion co-folding model such as Boltz-2 generates a structure by integrating a stochastic sampler (Algorithm
18 of AlphaFold 3) from Gaussian noise. The structure is a deterministic function of the sampler inputs: the
initial noise, the noise injected at every step and the random frame of every step. A path is one such
integration, and the distribution of the sampler inputs defines the distribution of structures the model has
learned. Transition path sampling runs a Markov chain on paths: a shooting move picks a step, keeps the path up to
it, mixes the noise injected after it with fresh Gaussian noise (`eps' = rho eps + sqrt(1 - rho^2) xi`) and
regenerates the rest of the path. The move leaves the distribution of the sampler inputs unchanged, so under no
bias every move is accepted and the chain samples the model's own distribution. A bias on collective variables of
the final structure enters the acceptance step as `min(1, exp(-Delta V))`, which drives the walkers into rare
regions of the model's distribution while the samples can still be weighted back to it.

Five methods are implemented, all through the same round loop. Independent generation draws every path afresh.
OPES MetaD and OPES Explore (on-the-fly probability enhanced sampling) build a bias on one or two collective
variables from the visited samples and shoot under it. The composite methods add score tempering, a ladder of
replicas whose score is scaled by a factor below one, so that the higher replicas sample a broader distribution, with replica exchange
between neighbouring replicas, an OPES bias (MetaD or Explore) on the collective variables and a multithermal bias
on the path weight of the hot replicas. Every sample is stored with what is needed to weight it back to the
unbiased model: uniform weights for independent generation, MBAR over the epochs of a moving OPES bias, and
self-normalised importance sampling on the untempered replica of a composite run. The analysis turns weighted
samples into the landscape of the model on a plane of two collective variables, `F = -ln(p / p_max)`, with its
states, transition states, strings between states and the chances of regions; adiabatic mapping drags a physical
system (AMBER force fields through OpenMM, or the machine-learned AMARO potential) along a string of the model to
compare the model's route with a physical energy. [docs/concepts.md](docs/concepts.md) explains each part.

## 1. Install and use as a package

Python 3.11 or newer, on Linux. Two ways, from a clone of this repository.

**With pixi** (the pinned environment). [pixi](https://pixi.sh) installs the exact versions of `pixi.lock` from
conda-forge and PyPI: torch 2.12.1 with MKL, numpy 2.2.6, scipy 1.13.1 and Boltz 2.2.1, as in the paper's
environment. Bit-identical results, the digests of the golden runs among them, are defined in this environment.

```bash
pixi install                                  # the CPU environment `default`, from pixi.lock
pixi run tps-cofolding doctor                 # versions, optional parts, where the Boltz-2 weights are looked for
pixi run python -m tests.golden.harness check # the six golden runs, bit for bit
pixi run -e gpu tps-cofolding run CAMPAIGN.yaml --output RUN_DIR --rounds N   # CUDA 12.9, as the paper's runs
```

| Environment | What it has |
|---|---|
| `default` | CPU torch, Boltz 2.2.1, structure files and ligand chemistry (RDKit 2026.3.5 from PyPI, as in the paper), the test tools |
| `gpu` | the same with torch built for CUDA 12.9 (needs an NVIDIA driver for CUDA 12), and `fetch` |
| `full` | `default` with the force fields (OpenMM, openmmforcefields, OpenFF Toolkit, AmberTools) and `fetch`; RDKit is the conda-forge build here, which the exact SuCOS ports (`tests/rdkit_exact`) do not reproduce |
| `gpu-full` | `gpu` with the force fields, RDKit as in `full` |

**With pip.**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[boltz2,structures]"        # the sampler with Boltz-2, and structure files and ligand chemistry
tps-cofolding doctor                          # versions, optional parts, where the Boltz-2 weights are looked for
```

PyTorch comes from PyPI with the CUDA build pip chooses; to pick a build (a CUDA version, or the CPU-only wheel
`--index-url https://download.pytorch.org/whl/cpu`) install `torch` first and the package after it.

| Extra | What it adds | Needed for |
|---|---|---|
| (none) | numpy, scipy, torch, pandas, matplotlib, pyyaml, typer, opt-einsum | the sampler on the analytic double well, the analysis of stored samples |
| `boltz2` | Boltz 2.2.1 | every Boltz-2 run (and the tests that use the mock Boltz-2 core) |
| `structures` | gemmi, RDKit, biotite, Biopython | crystal-pose and SuCOS collective variables, mmCIF output, all-atom topologies, references |
| `forcefields` | OpenMM, openmmforcefields, OpenFF Toolkit, RDKit, gemmi | adiabatic mapping with AMBER force fields (AmberTools comes from conda-forge: `conda install -c conda-forge ambertools`, or the pixi environment `full`) |
| `amaro` | torchmd-net | the AMARO energy (collective variables `amaro_*`, adiabatic mapping with AMARO) |
| `fetch` | huggingface_hub, pyarrow | `tps-cofolding fetch` (it falls back to plain HTTPS without huggingface_hub; pyarrow cuts the Runs N' Poses tables) |
| `mpi` | mpi4py | checkpoints of a run spread over MPI ranks |
| `dev` | pytest, hypothesis, ruff, build | the tests |

Boltz 2.2.1 declares `numpy<2`, so `pip` resolves numpy 1.26 next to the `boltz2` extra. Runs and analysis work
with it; the paper's environment had numpy 2.2.6 (Boltz installed without its dependencies, which `pixi.toml`
repeats with dependency overrides). With pip's numpy and PyPI's torch the runs take the same moves to the same
samples, and the files written from them agree with those of the pixi environment to the last digits rather than
to the bit.

**Boltz-2 weights.** Boltz downloads `boltz2_conf.ckpt` and the CCD molecules (`mols.tar`, unpacked into `mols/`,
about 4 GB in all) into `~/.boltz` the first time it runs; `BOLTZ_CACHE` or `--boltz-cache` names another folder.
`tps-cofolding fetch --cells <cell>` downloads the same files at the pinned revision. The AMARO weights are
distributed by their authors under CC BY-NC-ND 4.0 and are not part of this repository (see
[THIRD_PARTY.md](THIRD_PARTY.md)).

**The command line.**

```bash
tps-cofolding run CAMPAIGN.yaml --output RUN_DIR --rounds N     # sample; a run started again resumes
tps-cofolding run CAMPAIGN.yaml --output RUN_DIR --rounds N --dry-run    # check the campaign, print the replicas
tps-cofolding analyze RUN_DIR CAMPAIGN.yaml                      # weights and the landscape of a run
tps-cofolding fetch --cells matrix/chignolin/iid --tier data     # data of the paper (from the repository root)
tps-cofolding doctor
```

A campaign is a YAML file: the model input (`system:`), the sampler (`rollout:`), the moves, checkpoints and
stored collective variables (`study:`), the bias (`bias:`) and the replicas (`replicas:`).
[docs/campaign.md](docs/campaign.md) lists every key, [docs/cli.md](docs/cli.md) every option,
[docs/outputs.md](docs/outputs.md) every file a run writes, and [docs/analysis.md](docs/analysis.md) the
analysis functions.

## 2. Examples

**The analytic double well, on a CPU** ([examples/toy_double_well/](examples/toy_double_well/README.md)). A
model with a closed-form denoiser, no weights and no GPU; every method runs in about a minute, and the recovered
landscape is printed next to the exact one.

```bash
pip install -e .
python examples/toy_double_well/run.py opes_metad
tps-cofolding run examples/toy_double_well/composite_metad.yaml --output runs/toy --rounds 300 --device cpu
tps-cofolding analyze runs/toy examples/toy_double_well/composite_metad.yaml
```

**Chignolin on one GPU** ([examples/chignolin/](examples/chignolin/)). The paper's OPES MetaD campaign of the
ten-residue hairpin with 32 walkers in place of 148, on the plane of its two hydrogen-bond distances.

```bash
pip install -e ".[boltz2,structures,fetch]"
examples/chignolin/run.sh          # fetches the prepared input and the weights, then 1,000 rounds
examples/chignolin/analyze.sh      # the landscape of the run
```

**The OpenMM-style scripting interface** ([examples/openmm_style_tps.py](examples/openmm_style_tps.py)).
`tps_cofolding.api` mirrors OpenMM: `Model` builds a `System` from a `Topology`, potentials enter the acceptance,
and a `Simulation` with a `TPSIntegrator` and reporters runs shooting moves on one path.
`python examples/openmm_style_tps.py` runs it on the double well on a CPU; `--boltz INPUT.yaml` builds the system
from a Boltz-2 input on a GPU. The interface drives a single path; replica ladders, many walkers and checkpoints
are in the campaign driver.

## 3. Reproduce the paper

Everything particular to the paper is in [reproduce/](reproduce/README.md): the 75 run definitions as run, the
Boltz-2 inputs and the alignments, launch scripts, the scripts that wrote the campaigns and prepared the inputs, the
analysis package `tps_cofolding_paper`, and the index of every data file with its checksum. Run the commands from
the repository root; the analysis package is imported from `reproduce/paper_analysis`.

```bash
pip install -e ".[boltz2,structures,fetch]"
export PYTHONPATH=$PWD/reproduce/paper_analysis

# without GPUs: start from the stored products, e.g. the landscapes of the case studies (600 MB)
tps-cofolding fetch --for landscapes:analyze --tier product
python -m tps_cofolding_paper.landscapes analyze --targets chignolin

# with GPUs: run a cell, then the same analysis from the run outputs
tps-cofolding fetch --cells matrix/chignolin/iid --tier data
reproduce/launch/run_cell.sh matrix chignolin iid
reproduce/launch/submit.sh --case matrix                 # on a Slurm cluster, after filling launch/site.env
```

`reproduce/README.md` gives, figure by figure, the cells, the analysis commands, the data a reader without GPUs
starts from, and the compute. The cells of the paper ran on single GPUs for up to 10,000 rounds; the comparison
of methods (38 cells) took about 3,250 device-hours, the case studies of chignolin, Src, MAP2K1 and p38α about
80, 610, 480 and 1,040 device-hours. A rerun is not expected to repeat the paper's samples bit for bit: the cells
ran the compiled model in bfloat16 on several GPU types.

The checks of the Supplementary Information on the one-dimensional double well run on one CPU core in minutes
(`reproduce/toy_double_well/`).

## Layout

```
src/tps_cofolding/
├── tps/                 path sampling: the path, the shooting move, acceptance, the round and the loop over rounds
├── diffusion/           Algorithm 18 of AlphaFold 3, the sampler the paths live on, with score tempering
├── backends/            the models behind one interface: boltz2/ and toy/ (the analytic double well)
├── enhanced/            opes/, tempering/, replica_exchange/, composite/, restraints
├── cvs/                 collective variables (distances, RMSD, contacts, ligand pose, SuCOS, AMARO energy)
├── reweighting/         weights back to the model distribution: SNIS, MBAR, epoch MBAR
├── analysis/            from the files of a run to landscapes, states, strings and chances
├── forcefields/         AMBER force fields through OpenMM, and AMARO
├── adiabatic_mapping/   the energy of a physical system dragged along a string of the model
├── campaign/            campaign files, their settings, and the run driver
├── io/                  checkpoints, journals, CV dumps, terminal ensembles, structures
├── api/                 the OpenMM-style scripting interface
└── cli/                 tps-cofolding run | analyze | fetch | doctor
examples/                the double well (CPU), chignolin (one GPU), the scripting interface
reproduce/               everything particular to the paper
tests/                   the test suite, with the golden runs of the five methods (tests/golden/)
docs/                    concepts, campaign keys, outputs, command line, analysis, adiabatic mapping
```

## Tests

```bash
pixi install
pixi run pytest -m "not slow and not cuda and not integration"
pixi run python -m tests.golden.harness check # the six golden runs against their stored digests
```

The golden digests are bit for bit and are defined in the pixi environment `default` (`pixi.lock`: conda-forge
torch 2.12.1 with MKL, numpy 2.2.6, scipy 1.13.1), which reproduces the digests of the paper's environment. With
other builds of torch or numpy (a pip installation, for one) the runs take the same moves to the same coordinates
and the stored estimates differ in their last digits, which the check reports as a change. The test suite itself
also runs in a pip installation (`pip install -e ".[boltz2,structures,dev]"`).

The continuous integration (`.github/workflows/ci.yml`) runs on a CPU: the golden runs and the test suite in the
locked pixi environment, the test suite, dry runs of shipped campaigns and a toy run in a pip installation from
PyPI, and ruff with the check of the public tree (`tools/check_public_tree.py`).

## Citing

Please cite the paper (arXiv:2611.30062); `CITATION.cff` has the entry for it and for this software. The
alignments in `reproduce/inputs/msa/` come from the ColabFold MSA server (UniRef30, ColabFoldDB, BFD/MGnify;
CC BY 4.0).

## Licence

MIT (`LICENSE`). Files ported from RDKit, Eigen, pubchem-align3d, Runs N' Poses and Protenix keep the terms of
their source; [THIRD_PARTY.md](THIRD_PARTY.md) lists them, and their licence texts are in `LICENSES/`.

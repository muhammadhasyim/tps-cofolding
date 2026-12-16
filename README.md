![Transition path sampling on the sampler inputs of Boltz-2](docs/images/overview.png)

# tps-cofolding

[![arXiv](https://img.shields.io/badge/arXiv-2611.30062-b31b1b.svg)](https://arxiv.org/abs/2611.30062)
[![CI](https://github.com/muhammadhasyim/tps-cofolding/actions/workflows/ci.yml/badge.svg)](https://github.com/muhammadhasyim/tps-cofolding/actions/workflows/ci.yml)
[![Data](https://img.shields.io/badge/data-Hugging%20Face-ffcc4d.svg)](https://huggingface.co/datasets/muhammadhasyim/tps-cofolding-paper-data)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

This package samples the structures that a diffusion co-folding model has learned, including the rare ones, by
transition path sampling on the model's sampler inputs. It drives Boltz-2 with shooting moves, OPES biases and
score-tempered replica exchange, weights every sample back to the model's own distribution, and turns the samples
into landscapes, states and minimum paths between states. It is the code of the paper

> M. R. Hasyim, *What Do Co-Folding Models Learn? Insights from Enhanced Transition Path Sampling*,
> [arXiv:2611.30062](https://arxiv.org/abs/2611.30062) (2026).

The runs and analysis products of the paper are in the Hugging Face dataset
[`muhammadhasyim/tps-cofolding-paper-data`](https://huggingface.co/datasets/muhammadhasyim/tps-cofolding-paper-data),
and [`reproduce/`](reproduce/README.md) sets up every run behind the paper's figures and case studies.

<p align="center">
  <img src="docs/images/eftu_composite_explore.webp" width="900" alt="EF-Tu sampled by Composite Explore: the bias of four replicas building up on the landscape of the model, and two structures of the model replica">
</p>

*EF-Tu sampled by Composite Explore over 5,750 rounds. Left, the landscape F<sub>θ</sub> of Boltz-2 along the pocket
RMSD (grey) and F<sub>θ</sub> + V<sub>t</sub> for four replicas of the score-tempering ladder, each with its own
OPES Explore bias V<sub>t</sub> (γ = 1 is the model itself, γ = 0.80 the hottest shown), and the walkers of each
replica as dots. Right, the walkers of the model replica at the two ends of the pocket RMSD, ringed on the left,
over domain I of the apo crystal in grey. More examples are under
[What the sampler shows](#what-the-sampler-shows).*

## Overview

A co-folding model generates a structure by integrating a stochastic sampler (Algorithm 18 of AlphaFold 3) from
Gaussian noise. The structure is a deterministic function of the sampler inputs, namely the initial noise, the noise
injected at every step and the random frame of every step. A shooting move keeps a generated path up to a chosen
step, partly refreshes the sampler inputs from that step on (the step noise and frames, and the initial noise when
shooting from step 0) and regenerates the rest of the path. The move leaves the
distribution of the sampler inputs unchanged, so an unbiased chain samples the model's own distribution, and a bias
on collective variables of the final structure drives the chain into regions of low probability under the model.
Five methods share one round loop.

| Method | Moves | Bias | Weights back to the model |
|---|---|---|---|
| Independent generation | every path drawn afresh | none | uniform |
| OPES MetaD | shooting moves | OPES MetaD on one or two collective variables | MBAR over the bias epochs |
| OPES Explore | shooting moves | OPES Explore | MBAR over the bias epochs |
| Composite MetaD | shooting moves and exchanges on a ladder of score-tempered replicas | OPES MetaD, and a multithermal bias on the tempered replicas | importance weights on the untempered replica |
| Composite Explore | as Composite MetaD | OPES Explore, and the multithermal bias | importance weights on the untempered replica |

The analysis gives the landscape of the model on a plane of two collective variables, its states, transition
states, minimum paths and the chance of each region. Adiabatic mapping carries a physical system (AMBER force fields
through OpenMM, or the machine-learned AMARO potential) along a minimum path of the model to compare the model's
route with a physical energy. [docs/concepts.md](docs/concepts.md) describes each part.

## What the sampler shows

The same sampler runs on a 4,797-atom complex of protein, nucleotide and tRNA. In the EF-Tu·GppNHp·Phe-tRNA ternary
complex, every replica of Composite Explore fills the landscape along the RMSD of domain I to the GTP form, and the
walkers of the model replica move domain I relative to the GppNHp crystal. The animation covers the first 595
rounds, up to the last restart state stored for the run.

<p align="center">
  <img src="docs/images/eftu_ternary_composite_explore.webp" width="900" alt="The EF-Tu ternary complex sampled by Composite Explore">
</p>

A collective variable can also measure the proximity of a pose to the training set. For 8CJG with its ligand UV3,
from the [Runs N' Poses](https://github.com/plinder-org/runs-n-poses) benchmark, this variable is the benchmark's
similarity of the ligand pose to the training set, SuCOS weighted by pocket coverage. Composite MetaD finds two
wells along this similarity, and the walkers of the model replica nearest the two wells hold two different poses,
drawn over the crystal pose in grey. The left panel draws the negative bias of each replica, which takes the shape
of the landscape over the run.

<p align="center">
  <img src="docs/images/rnp_8cjg_composite_metad.webp" width="900" alt="8CJG with UV3 sampled by Composite MetaD: two wells in the similarity to the training set">
</p>

[`docs/images/make_animations.py`](docs/images/make_animations.py) makes the three animations from the runs in the
data release. The bias of every replica is rebuilt from the run's deposit journal and checked against the stored
bias, and the structures are the stored samples of the model replica.

## Installation

```bash
git clone https://github.com/muhammadhasyim/tps-cofolding.git
cd tps-cofolding
pixi install                     # pinned environment from pixi.lock; or: pip install -e ".[boltz2,structures]"
pixi run tps-cofolding doctor
```

See the [installation documentation](docs/installation.md) for the pixi environments, the pip extras and the
Boltz-2 weights.

## Running your first sampler

The analytic double well has a closed-form denoiser, so every method runs in about a minute on a CPU, with the exact
landscape for comparison.

```bash
pixi run python examples/toy_double_well/run.py opes_metad
```

A campaign file defines a run, with the model input, the sampler, the moves, the bias and the replicas. Three
commands sample, resume and analyse a run.

```bash
tps-cofolding run examples/toy_double_well/composite_explore.yaml --output runs/toy --rounds 300 --device cpu
tps-cofolding run examples/toy_double_well/composite_explore.yaml --output runs/toy --rounds 600 --device cpu
tps-cofolding analyze runs/toy examples/toy_double_well/composite_explore.yaml
```

On a GPU, [examples/chignolin/](examples/chignolin/) samples the ten-residue hairpin chignolin with Boltz-2 under
OPES MetaD and draws its landscape.

```bash
examples/chignolin/run.sh        # fetches the prepared input and the weights, then 1,000 rounds
examples/chignolin/analyze.sh
```

`tps_cofolding.api` offers an OpenMM-style scripting interface for single paths
([examples/openmm_style_tps.py](examples/openmm_style_tps.py)).

## Reproducing the paper

[`reproduce/`](reproduce/README.md) holds the 75 run definitions of the paper's cells, the Boltz-2 inputs and
alignments, the launch scripts, the scripts that wrote the campaigns and prepared the inputs, the analysis package
`tps_cofolding_paper`, and an index of every data file with its checksum. Its README goes through the paper figure
by figure. Without a GPU, the analyses start from the stored products.

```bash
export PYTHONPATH=$PWD/reproduce/paper_analysis
tps-cofolding fetch --for landscapes:analyze --tier product
python -m tps_cofolding_paper.landscapes analyze --targets chignolin
```

The comparison of methods took about 3,250 GPU-hours and the case studies of chignolin, Src, MAP2K1 and p38α
about 80, 610, 480 and 1,040 GPU-hours. A rerun is not expected to repeat the paper's samples bit for bit, since
the cells ran the compiled model in bfloat16 on several GPU types.

## Documentation

| Page | Contents |
|---|---|
| [Installation](docs/installation.md) | pixi environments, pip extras, model weights |
| [Concepts](docs/concepts.md) | paths and sampler inputs, the shooting move, the five methods, reweighting, landscapes |
| [Campaign files](docs/campaign.md) | every key of a campaign file, with its meaning and default |
| [Run outputs](docs/outputs.md) | every file a run writes and its format |
| [Command line](docs/cli.md) | `run`, `analyze`, `fetch`, `doctor` and the environment variables |
| [Analysis](docs/analysis.md) | `tps_cofolding.analysis`, from a run folder to states and minimum paths |
| [Adiabatic mapping](docs/adiabatic_mapping.md) | a physical system dragged along a minimum path of the model |
| [Tests](docs/development.md) | the test suite, the golden runs and the continuous integration |

## Package layout

```
src/tps_cofolding/
├── tps/                 path sampling: paths, the shooting move, acceptance, the round and the loop over rounds
├── diffusion/           Algorithm 18 of AlphaFold 3 with score tempering
├── backends/            the models behind one interface: boltz2/ and toy/ (the analytic double well)
├── enhanced/            opes/, tempering/, replica_exchange/, composite/, restraints
├── cvs/                 collective variables: distances, RMSD, contacts, ligand pose, SuCOS, AMARO energy
├── reweighting/         weights back to the model distribution: importance sampling, MBAR, epoch MBAR
├── analysis/            from the files of a run to landscapes, states, minimum paths and chances
├── forcefields/         AMBER force fields through OpenMM, and AMARO
├── adiabatic_mapping/   a physical system dragged along a minimum path of the model
├── campaign/            campaign files, their settings and the run driver
├── io/                  checkpoints, journals, collective-variable dumps, ensembles, structures
├── api/                 the OpenMM-style scripting interface
└── cli/                 tps-cofolding run | analyze | fetch | doctor
```

## Citing this work

Any publication that uses this software or its data should cite the paper.

```bibtex
@article{hasyim2026cofolding,
  title   = {What Do Co-Folding Models Learn? Insights from Enhanced Transition Path Sampling},
  author  = {Hasyim, Muhammad R.},
  journal = {arXiv preprint arXiv:2611.30062},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.30062}
}
```

`CITATION.cff` holds the same entry and one for the software.

## Acknowledgements

### Funding and computing resources

This work was supported by a grant from the Simons Foundation (Grant 839534, MET) and by the NYU IT High Performance
Computing resources, services and staff expertise. It used Jetstream2 at Indiana University and Delta at the National
Center for Supercomputing Applications through allocation CHE260231 from the Advanced Cyberinfrastructure
Coordination Ecosystem: Services & Support (ACCESS) program, which is supported by U.S. National Science Foundation
grants #2138259, #2138286, #2138307, #2137603 and #2138296. Additional computational resources were provided by
Mirror Physics through Axon, their agentic platform purpose-built for drug discovery, by Lambda through its Research
Grant Program, and by [CloudRift](https://www.cloudrift.ai). The Google Antigravity Science Program gave access to
the Gemini 4 Argon coding agent, and Antonio Mirarchi provided the AMARO-v1 checkpoint.

### Software

This package samples [Boltz-2](https://github.com/jwohlwend/boltz) and integrates its sampler as Algorithm 18 of
[AlphaFold 3](https://github.com/google-deepmind/alphafold3). Its OPES biases follow the method of Invernizzi and
Parrinello and are written to give the same numbers as the implementation in [PLUMED](https://www.plumed.org).
It also uses or ports code and data from the following projects, whose terms are listed in
[THIRD_PARTY.md](THIRD_PARTY.md):

- [RDKit](https://www.rdkit.org), [pubchem-align3d](https://github.com/ncbi/pubchem-align3d) and
  [Eigen](https://eigen.tuxfamily.org), for the exact SuCOS score of
  [Runs N' Poses](https://github.com/plinder-org/runs-n-poses);
- [Protenix](https://github.com/bytedance/Protenix), for the chemical-component templates with hydrogens;
- [OpenMM](https://openmm.org), [openmmforcefields](https://github.com/openmm/openmmforcefields),
  the [OpenFF Toolkit](https://github.com/openforcefield/openff-toolkit) and
  [AmberTools](https://ambermd.org/AmberTools.php), for the AMBER force fields;
- [AMARO](https://huggingface.co/compsciencelab/AMARO) and [TorchMD-Net](https://github.com/torchmd/torchmd-net),
  for the machine-learned protein potential;
- [ColabFold](https://github.com/sokrypton/ColabFold), whose server produced the multiple-sequence alignments in
  `reproduce/inputs/msa/`;
- [PyTorch](https://pytorch.org), [NumPy](https://numpy.org), [SciPy](https://scipy.org),
  [gemmi](https://gemmi.readthedocs.io) and [pandas](https://pandas.pydata.org).

## Getting in touch

Please report bugs and ask questions through
[GitHub issues](https://github.com/muhammadhasyim/tps-cofolding/issues).

## Licence and disclaimer

The source code is released under the MIT licence ([LICENSE](LICENSE)). Files ported from RDKit, Eigen,
pubchem-align3d, Runs N' Poses and Protenix keep the terms of their source; [THIRD_PARTY.md](THIRD_PARTY.md) lists
them and `LICENSES/` holds their texts. The Boltz-2 weights are distributed by their authors under the MIT licence,
the AMARO weights under CC BY-NC-ND 4.0; neither is part of this repository.

The structures sampled with this software are outputs of a machine-learned model, or of physical models applied to
its samples. They are for research only and are not validated for clinical use.

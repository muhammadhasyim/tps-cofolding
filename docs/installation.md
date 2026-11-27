# Installation

`tps-cofolding` runs on Linux with Python 3.11. Sampling with Boltz-2 needs an NVIDIA GPU; the analytic double
well, the analysis of stored samples and the test suite run on a CPU.

## With pixi (recommended)

[pixi](https://pixi.sh) installs the exact versions recorded in `pixi.lock` from conda-forge and PyPI: PyTorch
2.12.1 with MKL, NumPy 2.2.6, SciPy 1.13.1 and Boltz 2.2.1, as in the environment of the paper's runs.
Bit-identical results, including the digests of the golden runs, are defined in this environment on an Intel CPU
with AVX-512 ([Tests](development.md) says why).

```bash
git clone https://github.com/muhammadhasyim/tps-cofolding.git
cd tps-cofolding
pixi install                                   # the CPU environment `default`
pixi run tps-cofolding doctor                  # versions, optional parts, where the Boltz-2 weights are
pixi run -e gpu tps-cofolding run CAMPAIGN.yaml --output RUN_DIR --rounds N   # CUDA 12.9
```

| Environment | Contents |
|---|---|
| `default` | CPU PyTorch, Boltz 2.2.1, structure files and ligand chemistry (RDKit 2026.3.5 from PyPI), test tools |
| `gpu` | the same with PyTorch built for CUDA 12.9 (needs an NVIDIA driver for CUDA 12), and `fetch` |
| `full` | `default` with the force fields (OpenMM, openmmforcefields, OpenFF Toolkit, AmberTools) and `fetch` |
| `gpu-full` | `gpu` with the force fields |

In `full` and `gpu-full` RDKit is the conda-forge build that the OpenFF Toolkit depends on; the exact SuCOS ports
(`tests/rdkit_exact`) reproduce the PyPI build of `default` and `gpu`, not that one.

To change the lock file, run `pixi install --concurrent-solves 1` (a parallel solve can stall while a source
distribution of a Boltz dependency is built).

## With pip

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[boltz2,structures]"
tps-cofolding doctor
```

pip installs the PyTorch build it chooses. To select one (a CUDA version, or the CPU wheel from
`https://download.pytorch.org/whl/cpu`), install `torch` first and the package after it.

| Extra | Adds | Needed for |
|---|---|---|
| (none) | NumPy, SciPy, PyTorch, pandas, Matplotlib, PyYAML, Typer, opt-einsum | the analytic double well, the analysis of stored samples |
| `boltz2` | Boltz 2.2.1 | every Boltz-2 run, and the tests that use the mock Boltz-2 core |
| `structures` | gemmi, RDKit, biotite, Biopython | crystal-pose and SuCOS collective variables, mmCIF output, all-atom topologies |
| `forcefields` | OpenMM, openmmforcefields, OpenFF Toolkit, RDKit, gemmi | adiabatic mapping with AMBER force fields (AmberTools from conda-forge) |
| `amaro` | torchmd-net | the AMARO energy |
| `fetch` | huggingface_hub, pyarrow | `tps-cofolding fetch` (plain HTTPS without huggingface_hub) |
| `mpi` | mpi4py | checkpoints of a run spread over MPI ranks |
| `dev` | pytest, hypothesis, ruff, build | the tests |

Boltz 2.2.1 declares `numpy<2`, so pip resolves NumPy 1.26 next to the `boltz2` extra. Runs and analysis work with
it. With pip's NumPy and PyPI's PyTorch the runs take the same moves to the same samples, and the files written
from them agree with those of the pixi environment to the last digits rather than to the bit.

## Model weights

Boltz downloads `boltz2_conf.ckpt` and the CCD molecules (`mols.tar`, unpacked into `mols/`, about 4 GB in all)
into `~/.boltz` the first time it runs; `BOLTZ_CACHE` or `--boltz-cache` names another folder.
`tps-cofolding fetch --cells <cell>` downloads the same files at a pinned revision.

The AMARO weights (`amaro_v1.0.ckpt`, Hugging Face `compsciencelab/AMARO`) are distributed by their authors under
CC BY-NC-ND 4.0 and are not part of this repository. They are needed only for the AMARO energies and the
Runs N' Poses campaigns; `fetch` downloads them after `--accept-licence`.

## Checking the installation

```bash
tps-cofolding doctor                           # versions, optional parts, where the weights are looked for
python -m tests.golden.harness check           # the six golden runs (bit for bit in the pixi environment)
```

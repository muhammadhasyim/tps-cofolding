# The double well of the paper, as it was run

The paper tests every sampling operation on a one-dimensional double well whose score is known in closed form
(Supplementary Information, "Analytic Double-Well Model"). This folder holds that calculation: a scalar
Algorithm 18 with the analytic score, shooting moves on the sampler inputs, OPES deposits, score tempering and
replica exchange, with the seeds and settings of the paper (`config.json`). It is independent of the
`tps_cofolding` package; only `compare_with_package.py` imports it.

The model is the mixture 1/2 N(-a, v) + 1/2 N(+a, v) with a = 2, v = 1/2. The sampler takes L = 200 steps on the
noise levels from 20 to 0.001 (rho = 7) with the Boltz-2 values eta = 1.5, churn 0.8 above sigma = 0.1 and noise
scale 1.003. A finite number of steps and these values shape what the sampler reaches, so the reference of every
check is the terminal distribution of independent paths of the same sampler, not the data distribution.

To run the same model through the sampler of the package, see `examples/toy_double_well`.

## Requirements

Python with `numpy` and `scipy`. `numba` is optional: `core.py` compiles its two loops with it when it is installed
and otherwise runs NumPy versions that give the same bits and are about ten times slower. Nothing here draws a
figure.

## Commands

Run them from this folder. Each writes JSON into `--output` (default `build/`), to be compared with the file of
the same name in `expected/`.

| Paper | Command | Output | Run time (one core, with numba) |
|---|---|---|---|
| SI, "Analytic Double-Well Model": the sampling operations recover the reference within block-bootstrap uncertainty (frozen-bias reweighting of OPES MetaD, path weights of a tempered replica, identities of the exchange) | `python validation.py` | `results.json` | 30 s |
| Main text, score tempering: the hottest replica, gamma = 0.8, "widens the wells by 12 % and raises the barrier population 2.5-fold" | `python validation.py` | `tempering_statistics.json` (`well_sd_ratio`, `barrier_fraction_ratio`) | same run |
| Main text, OPES: share of samples on the barrier, \|x_L\| < 0.4, over the final 32,768 of 131,072 rounds: 8.12 % under OPES MetaD, 0.106 % under TPS | `python longer_comparison.py` | `longer_comparison_results.json` (`paper_numbers`: `ToyLongFlatPercent`, `ToyLongTPSPercent`) | 1.5 h |
| Figure 1A-C: shooting moves and their terminal states, TPS against OPES MetaD, the bias V_t over rounds | `python longer_comparison.py` | `figure1_numbers.json` | same run |
| Figure 1E,F and SI: with exchange the base replica samples the same biased distribution as without; ladder spaced by the KL rule; walker assignments | `python replica_ladder_opes.py` | `replica_ladder_opes_results.json`, `figure1_ladder_numbers.json` | 1 h |

Figure 1D is a drawing of one tempered step; its numbers are those of `tempering_statistics.json`. The panels of
Figure 1 exist in the paper only as drawings, so the two `figure1_*` files give what they show as numbers:
histograms and barrier counts of the terminal points in the windows drawn, the bias on a grid at the rounds drawn,
the rounds picked for display with the rule that picks them, and the replica each walker sits on over time.

`python validation.py --check-only` runs the identities alone (a few seconds). Nearly all of the time of the two
long runs goes into the OPES kernel bank, which is rebuilt on its grid at every deposit, as in the original.

What each expected file was checked against:

* `expected/results.json`, `expected/replica_ladder_opes_results.json`: the records stored with the paper's
  sources. `replica_ladder_opes.py` adds two entries to its output, `harmonic_check` and `verification`, that the
  original wrote to files of their own.
* `expected/longer_comparison_results.json`: the stored record without its chain at bias factor 100, which the
  paper does not use (`--finite-gamma` runs it as well), plus `paper_numbers`, the values as the paper prints
  them. The block-bootstrap uncertainties are drawn so that they do not depend on whether that chain is run.
* `expected/tempering_statistics.json`, `expected/figure1_record.json`: the values the figure build of the paper
  recorded (standard deviations and barrier shares of the two samplers; the rounds marked in Figure 1B, the barrier
  counts of the first 2,048 rounds, the trajectory window of Figure 1A).
* `expected/figure1_numbers.json`, `expected/figure1_ladder_numbers.json`: written by the scripts of this folder.

Agreement is to the last digits: the Markov chains are reproduced decision for decision, and sums over many
samples differ in their final bits between NumPy versions (the largest relative difference from the stored
records was 9e-13 when this folder was written; the tests allow 1e-9). This holds where the
C library returns the same `tanh` and NumPy the same random streams as on the machine of the paper; elsewhere a
chain can separate from the stored one and the results then agree only within their statistical uncertainties.

## Files

| File | Content |
|---|---|
| `core.py` | noise levels, the analytic score, `generate` (one path from its sampler inputs), `propose` (shooting move), path statistics and weights of a tempered replica, the exchange ratio, the OPES kernel bank |
| `validation.py` | identities, OPES with a frozen bias, independent references, block bootstrap |
| `longer_comparison.py` | TPS and OPES MetaD on common random numbers over 131,072 rounds |
| `replica_ladder.py`, `replica_ladder_opes.py` | spacing of the ladder; ten replicas with frozen OPES biases, with and without exchange |
| `compare_with_package.py` | the standalone code against the sampler of `tps_cofolding` on the same model |
| `config.json` | every setting and seed |

## Differences from the code of the paper

The numerics, seeds and settings are those of the paper. What changed:

* Nothing is drawn, and no LaTeX is written; the formatted numbers of the text are the entry `paper_numbers`.
* The original wrote every path, proposal and bias of every round to disk (about 60 GB in all) and read some of
  them back; here the records stay in memory and only what enters a number is kept. `--save-arrays` writes the
  per-round records (terminal points, shooting indices, acceptances, assignments).
* `longer_comparison.py` no longer asserts that its first rounds repeat two earlier, shorter runs, which are not
  part of this folder.
* `core.py` runs without numba.

Not carried over, because the paper as posted does not use them: the shorter comparison of 32,768 rounds, the
OPES variants at bias factor 100, the five-replica exchange illustration, the ten-replica run without bias, the
comparison with the bound on the spectral gap, and the tables and algorithm figures built from them.

## The saved data of the original runs

The complete output of the original runs (242 files, 59 GB; 29 GB compressed in 30 parts) is kept as the data
release `toy-double-well-data-2026-10-23` of the paper's source repository. It holds every path, proposal, noise
draw and bias of every round. It is not needed here: every number of the paper and of Figure 1 is recomputed by
the commands above from the seeds. What only that release can give is a redraw of the figures from the stored
arrays without running anything, and the runs listed above as not carried over.

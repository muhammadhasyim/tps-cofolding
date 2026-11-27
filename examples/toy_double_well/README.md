# Every method on an analytic double well

A model with a closed-form denoiser, so that the sampler of the package runs in seconds on a CPU, with no weights
and no `boltz`. The model is `tps_cofolding.backends.toy`: one coordinate (`well`) has the data distribution
1/2 N(-2, 1/2) + 1/2 N(+2, 1/2), a second one (`spectator`) is an independent Gaussian. Its score is known at every
noise level, and Algorithm 18, the shooting moves on the sampler inputs, the OPES biases and the replica exchange
are the code that runs Boltz-2.

```
python examples/toy_double_well/run.py iid                # independent generation
python examples/toy_double_well/run.py opes_metad         # shooting moves under OPES MetaD
python examples/toy_double_well/run.py opes_explore       # ... under OPES Explore
python examples/toy_double_well/run.py composite_metad    # score-tempered replicas with exchange + OPES MetaD
python examples/toy_double_well/run.py composite_explore  # ... + OPES Explore
```

Each command runs 300 rounds of 32 walkers (half a minute to a minute of CPU time) and prints the landscape
recovered from the run next to two exact ones:

* `F sampler`: the landscape of what Algorithm 18 samples with these steps, computed by quadrature
  (`tps_cofolding.backends.toy.sampler_reference`). This is the one the run must reproduce.
* `F data`: the landscape of the data distribution of the model, in closed form. The sampler does not reproduce it,
  even though the score is exact: with the step scale 1.5 and the churn of Boltz-2 the sampled wells are narrower
  and the barrier is higher (5.5 kT at the 64 steps used here, 6.2 kT at 200 steps, against 3.3 kT).

What to look for: independent generation fills the wells and puts about 20 of its 9,600 samples on the barrier
(|well| < 0.4); the biased methods put 70 to 500 of about 5,000 kept samples there and return the landscape of the
wells after reweighting, within a few tenths of kT. Under OPES alone the reweighted barrier comes out about 1 kT too
high in a run this short, because the bias is still growing while the samples are taken. In the default run of
`composite_metad`, whose base replica also receives paths from the tempered replicas by exchange, the barrier
population came out as 0.0021 against the reference 0.0019.

`--rounds`, `--seed` and `--out` change the length, the random-number seed and where the files go. The files of a
run are those of a Boltz-2 run and are read the same way:

```python
from tps_cofolding.analysis import bin_edges, load_cell, surface

cell = load_cell(run_dir, campaign_yaml)          # kept samples and their weights towards the unbiased model
F = surface(cell.on_plane(), cell.weights, bin_edges(-3.6, 3.6, 36), bin_edges(-2, 2, 20))
F.marginal_x                                      # the landscape along the well coordinate
```

## The campaign files

`iid.yaml`, `opes_metad.yaml`, `opes_explore.yaml`, `composite_metad.yaml` and `composite_explore.yaml` are
written like the campaigns of the paper in `reproduce/campaigns`, with the keys of a molecular target (input,
alignment, compilation, structure output) left out and three differences:

* `study.model_id` is `toy_double_well`, and `system.toy` holds the parameters of the model and of its sampler;
* `study.shoot_edm_sigma_data` is 1, the scale of the data of this model (16 for a molecule);
* the OPES bias evaluates all of its kernels (`nlist: false`); with a few dozen kernels there is nothing to gain
  from a neighbour list.

The bias energies are in kJ/mol at 300 K like those of the paper (`kbt: 2.49434`), so the cutoff
`barrier: 29.93208` is 12 kT.

The campaigns name the model with `study.model_id: toy_double_well`, so the command line runs them as it runs a
Boltz-2 campaign:

```
tps-cofolding run examples/toy_double_well/opes_metad.yaml --output runs/toy_opes_metad --rounds 300 --device cpu
tps-cofolding analyze runs/toy_opes_metad examples/toy_double_well/opes_metad.yaml
```

`run.py` does the same from Python and adds the comparison with the exact landscapes: it builds the model with
`tps_cofolding.backends.toy.build_double_well(campaign)`, to have its reference at hand, and passes the kernel and
the collective variables to the driver.

The standalone code that produced the double-well results of the paper is in `reproduce/toy_double_well`.

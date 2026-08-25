# Deprecated features

The supported surface is TPS MCMC of co-folding models with:

- a PLUMED bias interface
- GPU-native Torch OPES
- multiple walkers sharing a bias, replica exchange, and guided regrow
- co-folding backends (Boltz-2, DeCAF, Protenix, OpenFold-3+)

The modules below remain in the tree for reference but emit
`DeprecationWarning` on import and are no longer registered on the public CLI.

## Studies

- `tps_cofolding.evaluation.tps.studies.vmetad`
- `tps_cofolding.evaluation.tps.studies.funnel_metad`
- `tps_cofolding.evaluation.tps.studies.funnel_metad_driver`
- `tps_cofolding.evaluation.tps.studies.opes_explore_compare`

Use `tps-cofolding study replica-exchange` instead.

## Kernels

- `tps_cofolding.evaluation.tps.boltz_reverse_sde_kernel` — use `BoltzHeunKernel`
- `tps_cofolding.evaluation.tps.particle_gibbs` — use the default single-suffix shoot

## Benchmark suite scoring

- `tps_cofolding.evaluation.suite` (recall / precision / ranking / paper scoring)
- `tps_cofolding.cli.suite_*` — the `tps-cofolding suite` command group is unregistered

FES estimation is **not** deprecated: `run_tps_fes`, `oneopes_fes`,
`opes_fes_estimate`, and `physics.bias.opes_postprocess`.

## Data preparation

- `tps_cofolding.data.prep` (download / cache-build / YAML export runners)
- `tps_cofolding.data.msa_fetch`

Native-target loaders used by FES evaluation remain supported.

## Paper reproduction scripts

- `scripts/paper_run_*.py`
- `scripts/generate_pt24_particle_gibbs_yamls.py`

`scripts/paper_generate_reference_fes.py` is kept (MD reference FES).

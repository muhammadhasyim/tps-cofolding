# Documentation

| Page | What it covers |
|---|---|
| [installation.md](installation.md) | the pixi environments, the pip extras, the Boltz-2 and AMARO weights, checking an installation |
| [concepts.md](concepts.md) | paths and sampler inputs, the shooting move, the five methods (independent generation, OPES MetaD, OPES Explore, composite MetaD, composite Explore), weighting samples back to the model, landscapes, states and strings |
| [campaign.md](campaign.md) | every key of a campaign file (`system:`, `rollout:`, `adjoint_sde:`, `study:`, `bias:`, `replicas:`) with its meaning and default, the collective variables, relative paths, and the keys this release refuses |
| [outputs.md](outputs.md) | every file a run writes, when, and its format; what a resume and the analysis read |
| [cli.md](cli.md) | `tps-cofolding run`, `analyze`, `fetch`, `doctor`, and the environment variables |
| [analysis.md](analysis.md) | the entry points of `tps_cofolding.analysis`, from one run folder to the states and strings of a target |
| [adiabatic_mapping.md](adiabatic_mapping.md) | a physical system dragged along a string of the model; the AMBER and AMARO energies |
| [development.md](development.md) | the test suite, the golden runs and the continuous integration |

The paper's reproduction is described in [reproduce/README.md](../reproduce/README.md), the examples in
[examples/](../examples/).

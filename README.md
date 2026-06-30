# Third-party dependencies

All vendored code lives under `third_party/`. **Runtime vs reference tiers** are declared in [`manifest.yaml`](manifest.yaml) and checked by `genai-tps doctor`.

## Runtime (required for setup)

| Tier | Path | Role |
|------|------|------|
| required | `openmm/` | Fork OpenMM (AMOEBA, CUDA, tensor bridge) |
| required | `boltz/` | Boltz-2 structure/diffusion backbone |
| gpu | `openmm/plugins/tensor_bridge/` | `openmm_cuda_bridge` PyTorch extension |

Initialize runtime submodules:

```bash
git submodule update --init third_party/openmm third_party/boltz
```

Optional reference-only checkouts (papers, benchmarks — **not** required for `pixi install -e gpu-light`):

```bash
git submodule update --init --recursive third_party/adjoint_sampling  # example
```

See [`manifest.yaml`](manifest.yaml) for the full reference list.

## Reference (optional)

| Path | Role |
|------|------|
| `adjoint_sampling/` | Adjoint Sampling reference |
| `equiformer_v3/` | Equivariant model reference |
| `plinder/`, `runs-n-poses/` | PLINDER benchmark data |
| `openmm-torch/`, `openmmforcefields/` | Upstream references (not fork builds) |

## Native builds (pixi)

OpenMM and the CUDA bridge are built with pixi tasks (see [`docs/setup.md`](../docs/setup.md)):

```bash
pixi run build-native
```

Optional rattler-build recipes live under [`../packages/`](../packages/) for advanced packaging.

## Migration note

The former `md/` directory was merged here. After pulling:

```bash
git submodule sync --recursive
git submodule update --init third_party/mace third_party/graph_electrostatics third_party/ddX
pixi install -e gpu-full
```

> **Note**: MACE/ddX/graph_longrange energy teacher dependencies have been temporarily deprecated. The migration instructions above reference the legacy setup. For current setup, only `openmm` and `boltz` runtime submodules are required.# tps-cofolding

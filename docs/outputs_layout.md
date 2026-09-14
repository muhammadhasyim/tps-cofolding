# outputs/ layout

Scratch campaign trees live in `outputs/` (gitignored). The directory is a
working store, not a publication archive. This note is the convention for
**where new runs should land** and how the current corpus is grouped.

Regenerate the catalog:

```bash
pixi run python scripts/inventory_outputs.py
pixi run python scripts/migrate_outputs.py --dry-run
```

Review decisions that override the default classifier live in
[`data/outputs_inventory_overrides.yaml`](../data/outputs_inventory_overrides.yaml).
Moves are logged in `outputs/_migrations.log`. Historical trees live only
under their bucket; old top-level names are not kept as aliases.

Pin a tree that must not move by writing `outputs/<name>/.outputs_active`.

## Buckets

List the root with `find outputs -maxdepth 1 -type d | sort`.

| Path | Role |
|------|------|
| `outputs/gates/` | SDE convergence gates. Do not move while a gate is running or planned. |
| `outputs/profile/` | GPU / OF3p benches (`phase_timing.jsonl`, `summary.json`). |
| `outputs/ablation_smoke/` | 5-method smoke cells used by the local gate chain. |
| `outputs/ablation_5x11/` | Planned 55-cell production matrix. |
| `outputs/analysis/` | Post-hoc QC, inventories, bench JSON, galleries. |
| `outputs/campaigns/` | Finished campaign trees, grouped by family. |
| `outputs/benchmarks/` | Paper panels and reference FES. |
| `outputs/smoke/` | Short validation runs (not `ablation_smoke`). |
| `outputs/prep/` | Staging before a campaign. |
| `outputs/archive/` | Poisoned, crash, or superseded snapshots. |
| `outputs/scratch/` | Temporary `_tmp*` / `_phi_check*` dirs. |

Campaign families under `outputs/campaigns/`:

| Subdir | Typical contents |
|--------|------------------|
| `class_ladder/` | `shoot_edm_class_ladder*`, `class_ladder_*`, `tube_regrow_*` |
| `mek1/` | Finished MEK1 FES-survey iterations and local tube-MW experiments |
| `showcase/` | Score-tempering showcase trees (when marked finished) |
| `focused_paper/` | Focused-paper cells (when marked finished) |
| `oneopes/` | Default CLI root and funnel MBAR batches (when marked finished) |
| `membrane/` | PF0708 / tm0287 transfer campaigns |
| `perturbation/` | Perturbation ladder |
| `misc/` | Calibration, diagnostics, OpenMM-style TPS, and one-off locals |

## Canonical paths

Live / planned work still writes at the root:

- `outputs/ablation_5x11/{target}/{method}/`
- `outputs/ablation_smoke/{target}/{method}/`
- `outputs/gates/sde_convergence/{target}/verdict.json`
- `outputs/profile/{bench_name}/`
- `outputs/analysis/fes_qc/`

Finished history (no root alias):

- `outputs/campaigns/oneopes/oneopes/`
- `outputs/campaigns/showcase/showcase_prod/{model}/{target}/opes_pt/`
- `outputs/campaigns/focused_paper/focused_paper/{model}/{target}/{sampler}/`
- `outputs/campaigns/membrane/membrane_pf0708_transfer/`
- `outputs/benchmarks/paper/{benchmarks,memorization,pilot,repro}/`
- `outputs/benchmarks/ref_fes/{target}/`

## What stays at the root

Only the gate / 55-cell matrix surface plus bucket parents:

- `gates/`, `profile/`, `ablation_smoke/`, `ablation_5x11/`, `analysis/`
- `campaigns/`, `benchmarks/`, `smoke/`, `prep/`, `archive/`, `scratch/`

## Naming new runs

Prefer writing directly into a bucket:

```text
outputs/campaigns/<family>/<campaign_name>/
outputs/gates/<gate_name>/<target>/
outputs/profile/<bench_name>/
outputs/analysis/<report_name>/
```

Keep `*_slurm` vs `*_local`, `*_smoke`, and dated `*_archive_*` /
`*_poisoned_*` / `*_crash_*` suffixes. Resume a campaign in its existing
directory; start a new name when the YAML or protocol changes.

## Inventory status

`scripts/inventory_outputs.py` labels each top-level entry:

- `protected` — hard blocklist, launcher root, recent checkpoint, live cwd, or `.outputs_active`
- `finished` — safe to move (override or default prefix)
- `unknown` — needs a human decision in the override YAML
- `skip` — generated catalogs and bucket roots

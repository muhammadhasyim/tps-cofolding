# TPS-OPES benchmark manifests (deprecated scoring path)

YAML case manifests used by the retired evaluation suite and paper batch
scripts. Suite scoring (`tps_cofolding.evaluation.suite` and
`tps-cofolding suite`) is deprecated; see ``docs/deprecated.md``.
FES estimation (`run_tps_fes`, replica exchange) remains supported.

## Layout

| Path | Description |
|------|-------------|
| `mdd/tps_panel/*.yaml` | MDD protein–ligand panel (10 targets, `pli_leakage` tier) |
| `memorization/*.yaml` | SuCOS-pocket stratified memorization panel (Figure 5) |
| `ablations/*.yaml` | Bias-CV ablation (generic vs `rmsd_to_{state}`) |
| `hero/mek1_fzc_7xlp.yaml` | Figure 1 hero (MEK1/FZC 7XLP four-basin landscape) |
| `pilot/*.yaml` | Transfer pilots: kinase DFG-in/out, cryptic apo/holo (Figure 6) |
| `pilot/chignolin_multistate.yaml` | **Runnable** F6 pilot (chignolin folded/extended; TorchMD CVs) |
| `pilot/kinase_dfg_in_out.yaml` | Src DFG-in/out (`2SRC`/`1Y57`); prep then score-tempering replica exchange |
| `pilot/cryptic_apo_holo.yaml` | EF-Tu apo/holo (`1EXM`/`1HA3`); prep then score-tempering replica exchange |
| `trypsin/benzamidine.yaml` | Trypsin thermodynamics case (Figure 4 funnel MetaD) |

## Figure status (paper suite)

| Figure | Panel | Status |
|--------|-------|--------|
| F1 | MEK1/FZC hero | Prep via `scripts/prep_hero_mek1_fzc_7xlp.py`; run `scripts/paper_run_hero.py` |
| F2 | MDD 10-target baselines | Rescore with `paper_run_benchmarks.py --score-only --rescore-enhanced` |
| F3 | MD reference FES | `scripts/paper_generate_reference_fes.py` |
| F4 | Trypsin funnel MetaD | Prep `scripts/prep_trypsin_benzamidine.py`; run `scripts/paper_run_funnel_metad.py` |
| F5 | Memorization SuCOS | `scripts/paper_run_memorization_panel.py --score-only` after F3 |
| F6 | Transfer pilots | **Chignolin multistate runnable**; kinase/cryptic ready after prep (see replica exchange below) |

## Paper batch scripts

```bash
# Reference MD FES for landscape calibration (Figure 3)
pixi run python scripts/paper_generate_reference_fes.py --dry-run

# Cross-baseline panel runs (Figure 2)
pixi run python scripts/paper_run_benchmarks.py --dry-run

# Bias-CV ablation (trypsin)
pixi run python scripts/paper_run_bias_cv_ablation.py --dry-run

# Memorization / SuCOS stratification (Figure 5)
pixi run python scripts/paper_run_memorization_panel.py --dry-run

# Transfer pilots (Figure 6)
pixi run python scripts/paper_run_transfer_pilots.py --dry-run
pixi run python scripts/paper_run_transfer_pilots.py --only chignolin_multistate

# Hero (Figure 1) and funnel MetaD (Figure 4)
pixi run python scripts/prep_hero_mek1_fzc_7xlp.py
pixi run python scripts/paper_run_hero.py --dry-run
pixi run python scripts/prep_trypsin_benzamidine.py
pixi run python scripts/paper_run_funnel_metad.py --dry-run
```

## Score-tempering replica exchange (applicability systems)

Replica-exchange score tempering (`replicas.mode: score_tempering`) for kinase DFG,
cryptic apo/holo, and MEK1/FZC — same production pattern as chignolin/trypsin.

```bash
# 1) Kinase DFG (Src 2SRC / 1Y57)
pixi run python scripts/prep_pilot_kinase_dfg.py --device cuda:0
bash scripts/run_kinase_dfg_score_tempering_cuda0.sh
# smoke: N_ROUNDS=200 bash scripts/run_kinase_dfg_score_tempering_cuda0.sh

# 2) Cryptic apo/holo (EF-Tu 1EXM / 1HA3)
pixi run python scripts/prep_pilot_cryptic_apo_holo.py --device cuda:0
bash scripts/run_cryptic_score_tempering_cuda1.sh

# 3) MEK1/FZC (7XLP)
pixi run python scripts/prep_hero_mek1_fzc_7xlp.py
pixi run python scripts/prep_mek1_heavy_native.py
bash scripts/run_mek1_score_tempering_cuda0.sh
```

Campaigns live under `data/campaigns/studies/oneopes_*_score_tempering_aggressive.yaml`.
Offline model FES: `scripts/eval_oneopes_model_cv_fes.py --campaign-yaml ...`.

### SLURM (any free GPU; does not touch local interactive jobs)

```bash
# Smoke (4h, gpu48) then 7-day production (gpu168) with afterok dependency.
# Partitions: l40s_public,h200_public,a100_chemistry (same idea as cav-hoomd).
bash scripts/slurm/submit_oneopes_score_tempering_studies.sh

# Smoke only / dry-run / subset:
SMOKE_ONLY=1 bash scripts/slurm/submit_oneopes_score_tempering_studies.sh
DRY_RUN=1 bash scripts/slurm/submit_oneopes_score_tempering_studies.sh
SYSTEMS="kinase mek1" bash scripts/slurm/submit_oneopes_score_tempering_studies.sh

squeue -u $USER
ls logs/slurm/oneopes_st_*.out
```


## Baseline CLI (B0/B1/B2) — deprecated

The `tps-cofolding suite` command group is unregistered. The examples below
are historical; use `tps-cofolding eval` / `study replica-exchange` for FES work.

```bash
# B1 i.i.d. multi-sample Boltz-2
pixi run tps-cofolding suite baseline iid \
  --manifest data/benchmarks/mdd/tps_panel/1a9u.yaml \
  --yaml data/campaigns/eval/mdd_tps_boltz_eval.yaml \
  --output outputs/paper/iid/1a9u --n-samples 50 --score

# B2 plain TPS (no OPES)
pixi run tps-cofolding suite baseline plain-tps \
  --manifest data/benchmarks/mdd/tps_panel/1a9u.yaml \
  --yaml data/campaigns/eval/mdd_tps_boltz_eval.yaml \
  --output outputs/paper/plain_tps/1a9u --score
```

## Score and aggregate

```bash
pixi run tps-cofolding suite score \
  --manifest data/benchmarks/mdd/tps_panel/1a9u.yaml \
  --run-dir outputs/mdd_tps_fes/1a9u

pixi run tps-cofolding suite plot-coverage \
  --results-dir outputs/paper/benchmarks \
  --baseline-report outputs/paper/benchmarks/aggregate/baseline_comparison.json
```

See `data/boltz_yamls/mdd/tps_panel/README.md` for MDD prep and FES evaluation workflow.

# Current plan: map the MEK1 FES out to 100 kBT

This is the working copy of the survey plan plus live notes.
Cursor plan source (do not treat as the repo copy): `~/.cursor/plans/mek1_fes_survey_48e9a02a.plan.md`.

Snapshot time: 2026-09-01 13:10 EDT, host `gl054`.

---

## Status right now

| Phase | Item | State |
| --- | --- | --- |
| 0 | Stop 0.003 nm zoom cells | **Done.** Explore 114793 / Metad 114809 / wrappers 114726 and 114738 killed. `outputs/mek1_blog_recovery_pose_cvs/` kept. |
| 1 | Unbiased Boltz pose-support probe | **Done.** See numbers below. Gate: **redirect** (no tail under 2 Å). |
| 2 | Guardrail tests + survey YAMLs | **Done.** |
| 3 | Launch Explore GPU0 + Metad GPU1 | Adaptive-blob run kept under `outputs/mek1_fes_survey_100kbt/`. Restarting into `outputs/mek1_fes_survey_100kbt_fixedsigma/`. |
| 4 | Histogram / Scott + block-average gates | Dumps at 700 and 1000 on the blob run (`fes_four_r0r1/`). |
| 5 | Redefine `ligand_pocket_dist` to nearest pocket Cα | **Not edited.** Needs an explicit go-ahead. Recommendation below: do not change it yet. |
| 6 | Cap adaptive σ / leave ADAPTIVE | **Done.** Step 50: Explore r0 106 kernels σ≤0.033 nm; Metad r0 62 kernels σ≤0.027 nm. FES at `fes_four_r0r1/`. |

### Live survey cells

Launcher: `scripts/run_mek1_fes_survey_local.sh`.
`RESUME=never`. Do not resume the zoom checkpoints.

| Cell | YAML | GPU | Wrapper PID | Python PID | Output |
| --- | --- | --- | --- | --- | --- |
| Explore (blob, stopped) | `oneopes_mek1_fzc_fes_survey_explore.yaml` | 0 | 344853 | 345492 | `outputs/mek1_fes_survey_100kbt/replay` |
| Metad (blob, stopped) | `oneopes_mek1_fzc_fes_survey_metad.yaml` | 1 | 344865 | 345523 | `outputs/mek1_fes_survey_100kbt/metad` |
| Explore (fixed σ) | `oneopes_mek1_fzc_fes_survey_explore.yaml` | 0 | 739057 | 739128 | `outputs/mek1_fes_survey_100kbt_fixedsigma/replay` |
| Metad (fixed σ) | `oneopes_mek1_fzc_fes_survey_metad.yaml` | 1 | 739069 | 739145 | `outputs/mek1_fes_survey_100kbt_fixedsigma/metad` |

Logs: `logs/mek1_fes_survey_100kbt_fixedsigma/{replay,metad}/study.log`. Do not resume the blob root.

FES dump (2026-09-01 08:08) used checkpoint **700**, `--replica-idx-max 1 --sample-density histogram`.

| Cell | r0 occupancy (live ~699) | all-rung occupancy | n_bins | frozen |
| --- | --- | --- | --- | --- |
| Explore | 0.225 | 0.925 | 80 | False |
| Metad | 0.2125 | 0.9125 | 80 | False |

### Phase 4 gate read (round 700, r0–r1)

Artifacts: `outputs/mek1_fes_survey_100kbt/{metad,replay}/fes_four_r0r1/` (`fes_2d_four.png`, `fes_four_summary.json`, …).

Versus zoom (`ess_over_n` SNIS ~0.0016, MBAR ~0.004, min RMSD 3.07 Å):

| Gate | Metad | Explore | Note |
| --- | --- | --- | --- |
| STATE floor config | barrier 250 / γ 10 → **111 kBT** | barrier 250 / γ 50 → **102 kBT** | Present in checkpoint STATE |
| STATE mintozero shape | span **0.69 kBT**, median≈0.69 | span **0.69 kBT**, median≈0.69 | **Tabletop** over the plotted support (not a deep well yet) |
| SNIS `ess_over_n_pooled` | **0.0051** | **0.0016** | Metad up vs zoom; Explore flat |
| MBAR `mbar_ess_over_n` (2 states) | **0.905** | **0.905** | High on r0–r1 ladder only |
| Block-avg err median / max (kBT) | 0.48 / 1.00 | 0.66 / 1.00 | Small next to a 100 kBT claim; STATE itself has no deep well yet |
| `min_rmsd_a` | 3.15 | **1.72** | Explore dipped under 2 Å once; B0/B1–B2 fractions still **0** |

Plot crash note: first attempt failed because mintozero STATE vmax &lt; contour step (one level). Fixed in `scripts/plot_shoot_edm_four_fes.py` (PR contour fix).

Configured STATE epsilon floors (from YAML, not yet read off a late STATE surface):

- Explore: `barrier 250`, `biasfactor 50` → **102 kBT**
- Metad: `barrier 250`, `biasfactor 10` → **111 kBT**

Occupancy freeze: `n_bins` raised from 20 to **80** so bin width stays 0.025 nm after `grid_max` went 0.5 → 2.0 nm. Thresholds `r0_threshold: 0.75` and `all_rung_threshold: 0.15` unchanged. `max_bias_height_kbt: 1.0` kept.

### Phase 1 probe (this is the important measurement)

Script: `scripts/probe_boltz_pose_support.py`.
Artifacts:

- `outputs/mek1_fes_survey_100kbt/pose_support.json`
- `outputs/mek1_fes_survey_100kbt/pose_support.npz`
- `outputs/mek1_fes_survey_100kbt/pose_support_hist.png`

1024 unbiased Boltz-2 terminals on `data/boltz_yamls/hero/mek1_fzc_7xlp.yaml`, scored against the rebuilt 7XLP native (`ligand_rmsd` × `ligand_pocket_dist`):

| Stat | Value |
| --- | --- |
| min RMSD | **3.76 Å** |
| p10 / median / p90 | 4.68 / 5.49 / 5.90 Å |
| max RMSD | 7.77 Å |
| fraction under 2 Å | **0** |
| pocket COM–COM (median) | 0.89 Å |

That is the same 4–8 Å clump the zoom cells sat in. **B0 (blog 0.07 Å) is outside Boltz support on this construct.** Raising barrier / widening σ cannot invent a pose the prior does not propose. The survey is still worth running as a map of the *reachable* landscape out to 100 kBT. It will not recover the four blog basins unless the reference or the generative setup changes.

### Phase 4 gates (what to check after a few hundred rounds)

Versus the zoom baseline (`outputs/mek1_blog_recovery_pose_cvs/`, min RMSD 3.07 Å, SNIS `ess_over_n` ~0.0016, MBAR ~0.004):

1. STATE floor at 102 or 111 kBT, not 15–20.
2. STATE well interior is not a flat tabletop over the sampled support.
3. SNIS / MBAR `ess_over_n` rising off 0.0016 / 0.004.
4. Block-average error in `fes_four_summary.json` small next to the claimed well depth.
5. `rmsd_basin_occupancy.min_rmsd_a` trending down from 3.07 Å. Given the probe, do **not** expect this to reach B0.

Plot command once a dump exists (checkpoint interval 50):

```bash
pixi run --frozen -e default python scripts/plot_shoot_edm_four_fes.py \
  outputs/mek1_fes_survey_100kbt/metad \
  --replica-idx-max 1 \
  --sample-density histogram
```

`--sample-density` choices: `plumed`, `histogram`, `scott`. The script warns if `dump_sigma` is narrower than one grid bin.

### r0 STATE blob (why the yellow tabletop)

`--replica-idx-max 1` combines group 0 + group 1 STATE banks via `-logsumexp(-F)`. Group 0 is a **0.69 kBT (`ln 2`) tabletop**: contour step is 2 kBT, so `contourf` paints one slab.

Root cause: group-0 adaptive σ exploded, then every deposit merged into one kernel. `recursive_merge_off: true` only disables the recursive merge *loop*. `_find_mergeable` still runs. Merge if `||(c_new-c_old)/σ||² < compression_threshold²`. Huge σ → every new center merges. There was `sigma_min: 0.01` nm and **no ceiling**.

At checkpoint 1000:

- Explore r0: 1 kernel at (0.55, 0.089) nm, `σ ≈ 4.4×10⁵ × 1.3×10⁵` nm, height ≈ 10 walkers × 1000 rounds × kBT.
- Metad r0: 2 kernels, one with `σ ≈ 142 × 43` nm.
- Group 1 is healthy: 118 / 155 kernels, `σ ≈ 0.04 × 0.013` nm.

The live cells **cannot be healed in place**. The blob is already in the r0 checkpoint. Do **not** resume these checkpoints after adding the cap.

### Adaptive σ ceiling (ready, not live)

`TorchOPESBias` now clamps deposition, first-kernel add, and merge to `[sigma_min, sigma_max]` (`sigma_max=0` means no ceiling). Factory forwards `params["sigma_max"]`. Both survey YAMLs have:

```yaml
sigma_max:
- 0.05
- 0.05
```

That is 0.5 Å. At cutoff ~14σ the reach is ~7 Å, enough to leave the 5.6 Å clump, not enough to cover the 20 Å grid. Adaptive stays on.

Tests: `tests/test_opes_sigma_max.py` (25 related tests passed with `test_mek1_fes_survey_campaign.py` and `test_opes_fes_state.py`).

**Next start only.** Current r0 STATE stays a blob until you approve killing wrappers 344853 / 344865 and relaunching with `RESUME=never` into a **new** output root (or wipe/replace `outputs/mek1_fes_survey_100kbt/{replay,metad}`). Do not resume the 0.003 nm zoom cells or these exploded-σ checkpoints.

To look at a real STATE surface on the current run without restarting, plot **group 1 only** (the plotter default `--replica-idx-max 1` lets the flat r0 sheet wipe the panel).

### Phase 5 recommendation (no CV edit)

Do **not** change `ligand_pocket_dist` to nearest pocket Cα until you say so.

- Current definition: ligand-heavy COM to pocket-Cα COM. Native self-CV is ~0.8 Å, not the blog 5.37 Å.
- Blog 5.37 Å matches closest pocket Cα (~5.47 Å on the same 7XLP overlay).
- The probe already shows no sub-2 Å `ligand_rmsd`. Remapping s2 cannot create B0.

If you later want the blog axis anyway, that is a CV-definition change and needs an explicit OK.

### Constraints still in force

- Settings / YAMLs / launch / plot / native data only. No sampling-algorithm edits.
- Do not kill `gpu_burn.py` keepers or leftover `shedm_*` class-ladder jobs.
- Do not resume `outputs/mek1_blog_recovery_pose_cvs/` into the survey (σ 0.003 nm vs ADAPTIVE).
- OneOPES study path stores pose CVs in **nm** (`scale_distance_to_nm=True`). Factory CVs are Å.

---

## Plan (as written)

### Why the zoom cells cannot do it

The two recovery cells were a zoom lens, not a map. Three settings cap them, and none of them is the sampler.

- **`barrier` is the flattening budget.** Metad `barrier: 50` with `biasfactor: 10` gives an OPES epsilon floor of `50 / ((1 - 1/10) * 2.4943)` = **22 kBT**. The 15.3 kBT 1-D plateau was that 2-D floor after Boltzmann-marginalizing 160 pocket bins. Explore `barrier: 120` with `biasfactor: 50` gives `50 * 120 / (49 * 2.4943)` = **49 kBT**. Neither can express a 100 kBT surface.
- **`sigma: 0.003` nm caps OPES reach.** `r_cut = sigma * sqrt(2 * barrier / ((1 - 1/gamma) * kBT))` = 14.9 × 0.003 nm = **0.2 Å**. A 0.2 Å kernel cannot push a walker from 5.6 Å to sub-Å at any barrier.
- **The grid truncates the data.** Dump and FES grid `[0, 0.5]` nm stops at 5 Å while hot rungs already run past it, and `dump_sigma = 0.003` is what turned every reweighted panel into a bed of needles.

`barrier: 500` alone does not fix this. At sigma 0.003 the reach only grows to 0.63 Å, and 200 kBT of overfill just pumps r0 into other high-RMSD Boltz poses.

### Target settings

kBT = 2.4943398 kJ/mol, so 100 kBT = 249.4 kJ/mol.

- **Metad**: `barrier: 250`, `biasfactor: 10` → epsilon floor **111 kBT**, cutoff 14.9 σ
- **Explore**: `barrier: 250`, `biasfactor: 50` → epsilon floor **102 kBT**, cutoff 14.2 σ
- **`sigma: ADAPTIVE`** on both. At the measured weighted RMSD spread of 0.034 nm, 14 σ is roughly **4.8 Å of reach**.
- Dump and `model_fes` grids: RMSD `[0, 2.0]` nm, pocket `[0, 2.0]` nm, `dump_sigma` ≈ 0.02 nm.

### Files added or changed for this plan

- `tests/test_mek1_fes_survey_campaign.py`
- `tests/test_probe_boltz_pose_support.py`
- `scripts/probe_boltz_pose_support.py`
- `scripts/run_mek1_fes_survey_local.sh`
- `data/campaigns/studies/oneopes_mek1_fzc_fes_survey_explore.yaml`
- `data/campaigns/studies/oneopes_mek1_fzc_fes_survey_metad.yaml`
- `scripts/plot_shoot_edm_four_fes.py` (`--sample-density`, undersmoothing warning, block-average fields in `fes_four_summary.json`)
- `tests/scripts/test_plot_shoot_edm_four_fes.py`
- `src/tps_cofolding/physics/bias/opes_gpu.py` (`sigma_max` clamp on deposit / add / merge)
- `src/tps_cofolding/physics/bias/factory.py` (forwards `sigma_max`)
- `tests/test_opes_sigma_max.py`

### Flow

```mermaid
flowchart TD
    stopZoom["Phase 0: stop 0.003 nm zoom cells"] --> probe["Phase 1: unbiased Boltz pose-support probe"]
    probe -->|"tail under 2 A"| tests["Phase 2: guardrail test, then survey YAMLs"]
    probe -->|"wall at 4-8 A"| redirect["B0 outside Boltz support: revisit reference and CVs"]
    tests --> launch["Phase 3: launch Explore GPU0 + Metad GPU1"]
    launch --> gates["Phase 4: histogram/Scott plus block-average gates"]
    gates --> decide["Phase 5: pocket CV definition decision"]
```

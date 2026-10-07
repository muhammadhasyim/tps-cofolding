# Evaluation CVs: AMARO energy and SuCOS-pocket memorization

Two CV families for OneOPES/TPS evaluations. At run time both are pure torch
on the kernel device, batched over walkers (`(B, N, 3)` Å → `(B,)`), with no
host synchronisation, no numpy and no RDKit on the call path; every lookup
table is built once. Neither imports `boltz`, so both run in the `of3p` env.
Code: `src/tps_cofolding/physics/cv/`.

| name | meaning | bias? |
|---|---|---|
| `amaro_energy` | AMARO NNP energy U(x) − U(native), kJ/mol | dump only |
| `amaro_force_sq` | \|∇U\|², (kJ/mol/Å)² | dump only |
| `amaro_laplacian` | Hutchinson ∇²U, kJ/mol/Å² | dump only |
| `sucos_pocket_protein` | max over memorised poses of pocket_qcov × SuCOS, ligand placed through the pocket frame | **yes** |
| `sucos_pocket_shape` | same, ligand shape-aligned to each reference (Runs N' Poses headline) | diagnostic |
| `sucos_pocket_qcov` / `sucos_pocket_ref` | pocket coverage / index of the dominant reference | dump only |
| `ligand_rmsd_xtal` | ligand RMSD (Å) to the crystal pose after binding-site backbone superposition, symmetry softmin | **yes** |
| `lddt_pli_xtal` | LDDT-PLI vs the crystal (6 Å, 0.5/1/2/4 Å, model contacts added, max over symmetries) | dump only |

## AMARO energy (Boltzmann diagnostic)

AMARO (compsciencelab, `third_party/amaro`) is a heavy-atom TensorNet
potential force-matched on mdCATH (320–450 K), so its absolute energy is an
arbitrary offset. Checkpoint: `.cache/amaro/amaro_v1.0.ckpt` (md5
`073eae51…`, override with `TPS_AMARO_CKPT`); code: torchmd-net v2.6.2
checked out at `third_party/torchmd-net` (pure python; needs only torch,
triton and `lightning_utilities`, all in `default` and `of3p`).

**Bead types.** AMARO embeds each heavy atom as element + bonded-H count
(CH0…SH1). The typing now reproduces the typed PSFs of AMARO's own test
proteins (chignolin, villin, a3D, Trp-cage) exactly, with CHARMM protonation
(HIS → HSD), charged termini (NH3⁺/COO⁻, Pro NH2⁺) and disulfides from the
native. The earlier wiring (removed from main in `4a7e289`) typed every Boltz
atom with zero hydrogens and mistyped termini; energies from it are not usable.

**Neighbour list.** torchmd-net's Triton kernel scans every atom pair of the
flattened batch (O((B·N)²)) and its output reduction calls `.item()`. We use a
per-walker top-64 search in plain torch (observed maximum 52 heavy-atom
neighbours within 5 Å) and a reshape-sum reduction. Energy parity with the
stock model: 1e-3 kJ/mol (float32).

Measured on the wrap node's L40S *while shared with two other training
jobs* (so upper bounds), 4k-atom chunks: chignolin 4292 walkers × 76 atoms
6.4 s for energies, 191 s with force + Laplacian (4 probes), 2.7 GiB peak;
PF0708 148 × 3460 atoms 9.4 s / 298 s, 8.4 GiB; mek1 148 × 2726 atoms 7.7 s.
Energies alone are cheap enough for dumps; keep force/Laplacian to post-hoc.
No host synchronisation (checked under `torch.cuda.set_sync_debug_mode("error")`).

**Native offset.** In-run `amaro_energy` subtracts U(native) when the cached
native is usable. Some cached natives park unresolved atoms on one
placeholder point (mek1's has 72k coincident pairs); those are rejected and
raw energies are reported instead, with a warning.

**Configurational temperature.** For samples from a Boltzmann distribution,
`k_B T = ⟨|∇U|²⟩ / ⟨∇²U⟩` — no likelihood or normaliser needed. Laplacians use
Hutchinson probes with Hessian-vector products from central differences of
forces (h = 0.01 Å; first-order memory only; ~0.3% truncation bias, and within
0.1% of the exact Hessian trace with 4096 probes). Matching T is necessary, not sufficient;
variation of T_conf across CV basins shows where an ensemble departs from
Boltzmann (`T_conf < T`: closer to minima than thermal; `> T`: strained).
First look at single snapshots: Boltz-2 iid chignolin **T_conf ≈ 102 K**,
OF3p (pre-fix legacy) PF0708 opes_explore ≈ 187 K. Composite ladders mix
tempered rungs (γ < 1) whose structures are strained (mek1 composite
snapshot: ≈ 5600 K pooled), so the report groups rungs into bands and γ = 1
is the number to read.

**Temperature bands.** A rung with temperature factor β samples at
`T = T0 / β` (`docs/thermal_tempering.md`), so the report also reads each
band of rungs against the base rung (`by_beta`): the ratio of `T_conf`, and
of the virial temperature `k_B T_vir = ⟨(x − x̄)·∇U⟩ / (3n − 3)` when
`amaro_virial` was evaluated, to their β = 1 values, beside the target `1/β`.
`T_conf` is weighted by stiffness and answers whether covalent geometry stays
sane; `T_vir` weights every mode equally. Rungs are labelled by the
`beta_scale` recorded in the snapshot, and by `β = 2γ − 1` where none was.
Neither is the model's own temperature: on the mek1 composite cell `T_conf`
is 1.6 times the base rung's at β = 0.88 and over 1000 times at β = 0.43,
against targets `1/β` of 1.14 and 2.3, which the model's own virial
thermometer follows within 5% on that cell.

## SuCOS-pocket (memorization CV)

Runs N' Poses (Škrinjar et al., `docs/s41594-026-01797-5-skrinjar`) scores
similarity to training data as max over pre-cutoff training systems of
`pocket_qcov × SuCOS`, with SuCOS = ½·FeatMap score + ½·(1 − shape protrude)
after superposing the ligands (`third_party/runs-n-poses/similarity_scoring.py`).

Generalisation implemented here:
- **Soft pocket coverage**: residue membership is a sigmoid of a soft-min
  residue–ligand distance around 6 Å; coverage = weighted fraction aligned to
  the reference pocket.
- **Frame**: `sucos_pocket_protein` superposes through the pocket (weighted
  Horn/Kabsch of aligned pocket Cα), so it depends on *where* the ligand sits —
  the direction to bias. `sucos_pocket_shape` re-optimises a rigid placement
  (shape + feature overlap, 40 fixed steps, 4 starts; gradients by the
  envelope theorem), as the paper's headline does with RDKit.
- **Features**: RDKit `BaseFeatures.fdef`, the paper's 8 families, Gaussian
  `exp(−d²)` with the 2.5 Å cutoff — *exactly* RDKit's FeatMap score. Feature
  weights (equal for rings, one-hot for e.g. ZnBinder) are recovered at build
  time by displacing atoms.
- **Shape**: first-order Gaussian overlap / self-overlap with radii 0.9 × vdW.
  Against RDKit `1 − ShapeProtrudeDist` over 540 placements (0.01–1.0):
  Spearman 0.989, MAE 0.049.
- **Aggregation**: softmax-weighted mean over references (τ = 0.01), a smooth
  maximum that never exceeds the hard one.
- **Superposition** without a library eigensolver (which checks status on the
  host): Horn's quaternion matrix, top eigenvalue by fixed-count Newton on its
  characteristic polynomial (QCP), rotation from the adjugate. Matches SVD
  Kabsch to 1e-11; finite on collinear/coincident points.

Cost: `sucos_pocket_protein` 10 ms per 148 mek1 walkers (8 references),
0.3 s with `sucos_pocket_shape`; forward and backward are sync-free, and
values/gradients stay finite on states noised up to σ = 160 Å. First look,
mek1 composite snapshot vs the Boltz-2 bundle: mean 0.40, max 0.88, and 120
of 148 walkers closest to 7xlp's own crystal pose.

**Memory set = reference bundle** (`scripts/build_sucos_reference_bundle.py`):
top-K Runs N' Poses training neighbours released before the model's cutoff
(Boltz-2 2023-06-01; OF3p/AF3 and the Runs N' Poses headline 2021-09-30),
plus the target's own crystal when it predates the cutoff. Residue
correspondences use a BLOSUM62 alignment refined structurally (TM-align-style
superpose / rescore / DP), in place of the paper's Foldseek.

Validation, 7xlp vs its nearest pre-2021 training system 7b33:

| quantity | ours | Runs N' Poses |
|---|---|---|
| pocket_qcov (hard) | 81.1 | 81 |
| SuCOS, shape-aligned | 56.5 | 57.05 |
| SuCOS_shape × qcov | 44.6 | 46.2 |
| SuCOS_protein × qcov | 37.1 | 35.0 (Foldseek global frame) |

Built bundles: `cache/sucos_refs/mek1_fzc_7xlp/{boltz2,of3p}.json` (the
Boltz-2 set contains 7xlp itself: MEK1/FZC is training data for Boltz-2),
`cache/sucos_refs/mdd_1a9u/boltz2.json` (1a9u is not a Runs N' Poses system;
native only). Neighbour tables: `data/sucos_refs/*.rnp_neighbours.csv`
(extracted from `all_similarity_scores.parquet`, which needs pyarrow — use
`pixi exec --spec pyarrow --spec pandas`).

Note: `data/benchmarks/hero/mek1_fzc_7xlp.yaml` has
`stratification.sucos_pocket: 0.72`, which matches neither the Runs N' Poses
2021-cutoff value (0.462) nor the Boltz-2-cutoff value (1.0).

## Using them

In a campaign: name the CVs in `study.fes.dump_cvs` (or `bias.cvs` for
`sucos_pocket_protein`) and, for SuCOS, set `study.sucos.bundle`. Optional
`study.amaro` keys: `checkpoint`, `hutchinson_probes`, `max_atoms_per_call`,
`seed`; `study.sucos`: `temperature`, `pocket_width`, `radius_scale`,
`shape_align_steps`. `scripts/generate_memorization_campaigns.py` writes the
iid diagnostic and the anti-memorization (OPES-explore on
`sucos_pocket_protein` + `ligand_pocket_dist`) campaigns for mek1 and 1a9u
into `data/campaigns/studies/memorization/`.

On existing runs (read-only on the cell, writes `<cell>/posthoc_cvs/`):

```bash
pixi run python scripts/eval_cvs_on_checkpoints.py outputs/ablation_5x11_adaptive_sigma/chignolin/iid \
    --cvs amaro_energy amaro_force_sq amaro_laplacian --max-samples 200000
pixi run python scripts/amaro_boltzmann_report.py outputs/ablation_5x11_adaptive_sigma/chignolin/iid
# a tempered ladder: add the virial, one band per rung
pixi run python scripts/eval_cvs_on_checkpoints.py <cell> \
    --cvs amaro_energy amaro_force_sq amaro_laplacian amaro_virial
pixi run python scripts/amaro_boltzmann_report.py <cell> --beta-bands rung
```

Tests: `tests/test_amaro_energy.py`, `tests/test_sucos_pocket.py`,
`tests/test_session_cvs.py`.

## Crystal-pose CVs (`physics/cv/xtal_pose.py`)

`scripts/build_xtal_reference.py` maps an experimental complex onto the live
slots (protein by `label_seq_id` + atom name, ligand by CCD atom name) and
writes `reference.npz` (set `study.xtal.reference`), a crystal mmCIF in live
numbering (the `--query-cif` for SuCOS bundles) and a summary. The CVs follow
OpenStructure's ligand scorer as used by Runs N' Poses: binding site = residues
within 4 Å of the crystal ligand (backbone superposition), LDDT-PLI inclusion
radius 6 Å with model-added contacts, symmetries from CCD automorphisms. On the
50 published Boltz-2 predictions of 8c3u and 8a3a they reproduce the benchmark:
RMSD max |Δ| 0.09 Å (8c3u, ~24 Å poses) and 0.01 Å (8a3a, ~0.3 Å poses);
LDDT-PLI max |Δ| 0.000 and 0.005.

## Runs N' Poses duality runs

`scripts/generate_rnp_duality_campaigns.py` → `data/campaigns/studies/rnp_duality/`:
OPES composite MetaD (the ablation 5x11 composite MetaD cell: 148 walkers,
γ = 1 ×10 plus 138 tempered rungs) with a 2-D bias on
`[sucos_pocket_protein, ligand_rmsd_xtal]`, dumping `lddt_pli_xtal`, the SuCOS
diagnostics and AMARO energy/force²/Laplacian (1 Hutchinson probe).

| system | role | Boltz-2 in Runs N' Poses | similarity to training |
|---|---|---|---|
| 8c3u / T9C (153 res) | poorest: every model of every method fails | mean RMSD 24 Å, LDDT-PLI 0.00 | 6.6 (memory set ≈ empty: 6P9E) |
| 8a3a / KYR (159 res) | best: every model of every method succeeds | mean RMSD 0.28 Å, LDDT-PLI 0.99 | 85 (5ANW, 6US3, 6AA5, …) |

Both released after Boltz-2's cutoff. Jobs: `scripts/slurm/run_oneopes_campaign.slurm`
under QoS `gpu168` (separate 4-GPU per-user pool; >48 h walltime) on
`a100_chemistry`, so they do not use the ablation array's `gpu48` slots.

## RMSD CVs against the deposited structure (30 Sep 2026)

Every RMSD the study biases or reports is error to the crystal, superposed on
the part of the protein that does not move. The rules, after the audit that
found the mek1, 1a9u, kinase and cryptic surfaces of run sets 1–2 uninterpretable:

- **Unresolved reference atoms never enter a superposition or a reading.** A
  reference mapped onto the live layout leaves the residues the deposition
  does not resolve at the origin. `rmsd_to_<state>` masks them whatever their
  share (`_reference_atom_mask_from_npz`; it used to keep them below 5 %, which
  added ~5 Å to the kinase readings and 3.4 Å to cryptic-holo), and the pose
  indexer superposes only on the Cα the reference resolves (36 of mek1's 348
  Cα were at the origin; `ligand_rmsd` read 5.6 Å for a 0.5 Å pose).
- **Ligand targets bias `ligand_rmsd_xtal`** (this table), built by
  `scripts/build_xtal_reference.py` from the deposited mmCIF into
  `cache/xtal_refs/<name>/reference.npz` and named in `study.xtal.reference`.
  The builder matches crystal residues to the live sequence per chain at the
  numbering offset that reproduces the residue names (1A9U's entity starts
  three residues before the sampled construct). `ligand_rmsd` (all resolved
  protein Cα, the MDD convention) stays as a dump column for comparison with
  MD reference surfaces.
- **State targets superpose on a rigid core and read the moving element**:
  `study.reference_states[state]` takes `align_residues`, `measure_residues`
  (live residue numbers, inclusive ranges) and `atoms` (`CA` default,
  `backbone`, `heavy`). Kinase (Src): core = kinase domain without αC, the
  DFG..APE activation segment and the C-tail; read αC + activation segment
  (2SRC vs 1Y57: 7.9 Å there, 1.5 Å on the core). Cryptic (EF-Tu): core = G
  domain; read the Cα of the residues within 5 Å of aurodox in 1HA3 chain B
  (apo vs holo 5.2 Å). The table of definitions is `GROUND_TRUTH_CVS` in
  `scripts/ablation_5x11_campaigns.py`; `scripts/derive_sigma0_from_structure_dumps.py`
  re-derives the OPES `sigma0` and dump boxes for them from i.i.d. structure dumps.

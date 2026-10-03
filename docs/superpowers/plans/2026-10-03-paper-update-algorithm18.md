# Plan: bring `boltz-tps-paper` up to the code and the third run set

Paper: `third_party/boltz-tps-paper` (repo `muhammadhasyim/boltz-tps-paper`, branch `main`, Overleaf syncs `main`).
Sources: `main.tex` (762 lines), `theory.tex` (861), `appendix_theory.tex` (420), `references.bib`.
Written 3 Oct 2026. Paper deadline 9 Oct.

## 1. Why the paper is out of date

The text describes the sampler and the study as they stood on 29 Sep. Since then:

| Paper says | True now | Where it appears |
|---|---|---|
| Boltz-2 runs `stochastic_heun`, OpenFold3p runs `reverse_sde_euler` | Every arm on both models runs one kernel, AF3 Algorithm 18 (`rollout.integrator: af3`), with each model's native `sigma_min` and alignment | Table 1 caption, Sec. 3.2, Def. 5, Alg. 4, App. A.1, Discussion par. 3, Limitations |
| Seed noise variance `nu_k = sigma_k^2 - sigma_{k+1}^2` on every step | `nu_k = tau_k^2 = lambda^2 (t_hat_k^2 - sigma_k^2)` on noisy steps, no noise on the last ~46 steps; the seed also carries a rigid motion `(R_k, t_k)` per step | Def. 3, Def. 4, Alg. 1 |
| Tempering shifts by `b_j h_j g_j` with the pre-noise score, ramp `schedule_power 2`, `tempering_sigma_min 160` | Shift `s_i d_k` with `d_k = tau_k^2 u_{k-1} R_k` (prefix velocity, no extra denoiser call), no ramp, the deterministic tail is the floor | Def. 5, Alg. 4, Sec. 3.2 |
| Ladder: 148 walkers, 10 cold, 139 rungs, spaced from one pilot `Q`; PF0708 `Q = 2.1866e5` | Ladder planned per target from `Q ~ 73` per degree of freedom (chignolin 1.66e4 / 228, MEK1 6.12e5 / 8277), shift down to `s = -0.2`; rung count grows with system size | Sec. 3.2 |
| "RMSD to a reference may be unaligned or Kabsch-aligned, depending on the campaign"; ligand RMSD after C-alpha alignment of the whole protein | RMSD is always to the ground-truth structure: fit on one atom set, read on another; unresolved atoms excluded; ligand RMSD after binding-site backbone superposition with symmetry correction; kinase and cryptic RMSD fit on a rigid core and read on the mobile segment | Sec. 3.3, Table 1 |
| Outputs under `outputs/ablation_5x11_adaptive_sigma/` | Run set 3 under `outputs/ablation_5x11_af3/` and `outputs/rnp_duality_af3/`; run sets 1 and 2 are not comparable across arms (different samplers per arm) | Sec. 3.2, Reproducibility |
| Two result blocks (Boltz-2 FES, ConforNet transfer) | Two more studies exist: the tempering pilot (thermometers on the native sampler) and the Runs N' Poses duality (poorest and best post-cutoff system) | Abstract, Sec. 3, Sec. 4 |
| One OPES barrier | MEK1 recipe 250 kBT; 1a9u 40 kBT on every kernel; chignolin Explore 30 kBT, with the ESS/N evidence that forced the change | Sec. 3.2 |
| "noise tempering disables replica exchange" | Noise tempering is exact on Algorithm 18 but costs ~290 rungs on MEK1; it was measured and rejected | Limitations |

## 2. Writing rules (binding for every edited sentence)

The introduction is the reference voice. What it does, and what the new text must do:

1. First person plural, active, past tense for what was done ("we sought", "we use"), present for what holds.
2. One claim per sentence. A paragraph opens with the claim and the following sentences give the reason, then the consequence. Typical connectives in the paper: "Thus,", "However,", "In particular,", "As a result,", "Although ...,". Use these and no others as sentence openers of that kind.
3. A new object is defined before it is used, with its symbol, and gets a `definition`; a result gets a `proposition` or `theorem` with a proof or sketch in the appendix. Text between environments says what the statement is for, in one or two sentences.
4. Numbers carry their meaning in the same sentence ("the PF0708 path quadratic ... is Q = ..., and that number, not the rung count, sets whether a spacing exchanges").
5. Citations as `~\citep{}` after the claim they support; cross-references with `\cref`.
6. American spelling (crystallized, generalization). "i.i.d.\ ", "co-folding", "free-energy surface", "collective variables (CVs)", "walker", "rung", "seed" used exactly as the paper already uses them. No new name for an existing object.

Forbidden, checked by grep before every commit (Sec. 7):

- em-dashes and the " -- " aside; "not only ... but also" beyond the one already in the introduction; "it is worth noting", "importantly", "notably", "crucially", "interestingly", "in essence", "at its core";
- "delve", "leverage", "harness", "seamless", "robust" (unless a statistical term), "powerful", "novel", "comprehensive", "key insight", "paves the way", "sheds light", "landscape" (except free-energy landscape), "showcase", "underscore", "pivotal";
- rule-of-three lists written for rhythm, a closing sentence that restates the paragraph, a rhetorical question followed by its answer inside a paragraph, colon-then-fragment headlines, bold run-in phrases other than `\paragraph`;
- code identifiers in running text outside Sec. 3 tables and the reproducibility statement; file paths anywhere else.

Every new paragraph is drafted against two existing paragraphs of the same kind (a theory paragraph against Sec. 2.2, a setup paragraph against Sec. 3.1), then read aloud once for rhythm. Existing sentences that are still true are kept verbatim.

## 3. Structure after the update

```
Abstract                      2 sentences changed
1 Introduction                1 sentence added, Fig. 1 caption touched
2 Theory and algorithms
  2.1 Overview                unchanged
  2.2 TPS of diffusion models one-step map, seed, moves rewritten for Algorithm 18
  2.3 OPES                    unchanged
  2.4 Replica exchange        tempered seed measure, Alg. 4, ladder rule rewritten;
                              new paragraph "What a rung heats"
3 Experimental setup
  3.1 Systems                 Table 1 revised; Runs N' Poses pair added
  3.2 Sampler                 NEW (short): the one kernel, per-model natives
  3.3 Method matrix           ladders, barriers, walker layout revised
  3.4 Tempering pilot         NEW: cells, thermometers, gates
  3.5 Metrics                 RMSD definitions rewritten; pose metrics added
4 Results
  4.1 Tempering on the native sampler   NEW
  4.2 Boltz-2 free-energy surfaces      text kept, figure and numbers from set 3
  4.3 ConforNet transfer                text kept, numbers from set 3
  4.4 Runs N' Poses duality             NEW
5 Discussion, 6 Conclusion    integrator paragraph and limitations rewritten
Reproducibility               rewritten, dated
Appendix A.1                  Algorithm 18 as a seed-space map (replaces stochastic Heun)
Appendix A.x                  harmonic-mode temperature recursion (new)
Appendix B                    matrix tables regenerated from set 3; CV definitions table (new)
```

## 4. Tasks

### Task 0. Paper repository state (needs the user)

The main checkout's copy has `main.tex` modified 29 Sep and `theory.tex` 18 Sep, after the last commit (14 Sep). This session works in a worktree whose `third_party/boltz-tps-paper` is empty and may not run git in the main checkout.

- Ask the user to commit or hand over the uncommitted edits (or allow this session to commit them as "wip: local edits through 29 Sep").
- Then `git submodule update --init third_party/boltz-tps-paper` in the worktree and create branch `algorithm18-update` in the paper repo. All edits go there. Nothing is pushed and `main` (which Overleaf mirrors) is untouched until the user says so.
- If the user edits on Overleaf during the week, rebase the branch on `origin/main` before each session.

### Task 1. Theory: the sampler (Sec. 2.2, App. A.1)

Source of truth: `src/tps_cofolding/backends/af3/{params,step,segment,augmentation}.py`, `docs/thermal_tempering.md` Sec. 12.

1. Def. 2 (one-step map): keep the abstract form `x_{k+1} = T_k(x_k, eps_k; c)`. Replace the sentence that points to the Heun step by one that says the experiments use the sampler shipped with the models, Algorithm 18 of AlphaFold 3, and give it in three displayed lines: rigid motion, noise injection to `t_hat_k = sigma_k (1 + gamma_k)` with variance `tau_k^2`, one Euler step of size `eta`. State `gamma_k = 0` once `sigma_{k+1} <= 1 A`, so the last steps are deterministic.
2. Def. 3 (seed): `Omega = (x_0, {R_k, t_k}, {eps_k : k noisy})`, base measure = `rho_0` x Haar x translation law x `prod N(0, tau_k^2 I)`. Replace `nu_k = sigma_k^2 - sigma_{k+1}^2` by `nu_k = tau_k^2`, zero on the tail. One sentence: deterministic steps contribute no seed coordinates.
3. Def. 4 and Alg. 1: shooting keeps the stored rigid motions of the suffix and redraws only the Gaussian part. Confirm in `loop.py` how a shoot index inside the deterministic tail is handled (a suffix with no noise reproduces the path) and state the index law accordingly. pCN acts on the Gaussian coordinates in the holder rung's frame; say so in one sentence and point to the appendix.
4. Prop. 1 and Thm. 1 are unchanged in statement. Check each proof line that uses `nu_k > 0` and restrict products to noisy steps.
5. App. A.1: replace "Stochastic Heun as a seed-space map" by "Algorithm 18 as a seed-space map": the step in full, the per-model natives (Boltz-2 aligns `x_hat` onto the denoised structure and stops at `1e-4 * 16 A`; OpenFold3 does not align and stops at `4e-4 * 16 A`), and the argument that the map is deterministic given the seed. Delete Def. "Stochastic-Heun tempering direction". One remark (three sentences) records that earlier versions used a stochastic Heun kernel and why it was dropped: the arms did not sample the same law.

### Task 2. Theory: tempering (Sec. 2.4, appendix)

1. Def. 5 (tempered seed measure): rung `i` draws `eps_k ~ N(s_i d_k, c_i^2 tau_k^2 I)` on noisy steps, identical on the tail. Keep `m_i = c_i^2 gamma_i - 1` as the shift so Prop. 3 (Radon-Nikodym weight) and Prop. 4 (KL) stand as written; only `nu_k` and the sentence on the direction change.
2. Direction: `d_k = tau_k^2 u_{k-1} R_k`, `u_{k-1} = (D(x_hat_{k-1}, t_hat_{k-1}) - x_hat_{k-1}) / t_hat_{k-1}^2`, `d_0 = 0`. It depends on the prefix only and reuses the previous denoiser call. Mention the pre-noise score direction in one sentence as the alternative that costs one call per noisy step.
3. Alg. 4: rewrite as "Tempered Algorithm 18 suffix" in the same kit (`\algphase`, comments with the triangle). Lines: rigid motion, direction, draw, denoise, Euler step, store `(E_k, L_k, Q_k)`; tail branch stores nothing.
4. New remark "What cannot be tempered": two step sizes `eta` give two maps with no common path weight, and the noiseless tail makes step-scale rungs mutually singular. Three sentences, no proof.
5. New paragraph "What a rung heats" with one proposition: for a harmonic mode of variance `a`, the step is a contraction `x_{k+1} = m_k (x_k + eps_k)`, the variance obeys `V_hat_k = (1 + s delta_k)^2 V_k + c^2 tau_k^2`, `V_{k+1} = m_k^2 V_hat_k`, and the relative temperature is `T_rel = V_L(rung) / V_L(base)`. Corollary: the noise knob gives `T_rel = c^2` on every mode; the tilt knob is mode dependent. Derivation in a new appendix subsection, copied from `tempering_theory._carry_mode` and checked against it numerically (Task 8).
6. Ladder rule after Prop. 4: tilt rungs spaced by `Delta s = sqrt(2 K / Q)`; noise rungs pay `D/2 (rho - 1 - ln rho)` with `D` the noisy degrees of freedom of a path. One sentence each on what that implies for cost; the measured numbers go to Sec. 4.1.
7. Replica-exchange algorithm (Alg. 5): comment on line "suffix from Alg. 4" updated; nothing else.

### Task 3. Setup (Sec. 3)

1. Table 1: caption says one sampler, 200 steps, three recycles, natives per model. CV column uses the ground-truth definitions. Add two rows for Runs N' Poses (8C3U-T9C, poorest; 8A3A-KYR, best), CVs: training-pose similarity (SuCOS-pocket) and ligand RMSD to the crystal pose.
2. Sec. 3.1: one paragraph for the Runs N' Poses pair, written like the MAP2K1 paragraph: what the system is, why it was chosen (both released after the Boltz-2 cutoff; every method fails on one and succeeds on the other), which plane is biased. Cite Skrinjar et al.
3. Kinase row: 2SRC and 1Y57 are both DFG-in. Rename the states to what the structures are (assembled inactive and open active Src) or change the references. **User decision** (Sec. 8).
4. New Sec. 3.2 "Sampler": four sentences. Same kernel for the i.i.d. control, OPES and the ladders; why that matters (run sets 1 and 2 compared arms that sampled different laws).
5. Sec. 3.3 "Method matrix": five methods unchanged. Composite rows: ten walkers on the base rung plus one walker per tilt rung; the rung count per target from the ladder rule (table in App. B from `scripts/plan_tilt_ladders.py`). Remove the ramp parameters and the PF0708 `Q` sentence; replace by the per-degree-of-freedom number. OPES barriers per target with the one-sentence reason for 1a9u and chignolin Explore.
6. New Sec. 3.4 "Tempering pilot": cells (chignolin and MEK1, i.i.d. arm, no exchange; shift `s` in {0, -0.05, -0.1, -0.2, -0.3}, two directions, with and without a band gate; noise knob `beta` in {1, ..., 0.5}); thermometers (injected noise scale, mode variance ratio against `T_rel(a)`, Stein ratio, bonded-pair variance ratio, lDDT to the base medoid); pass criteria. Definitions as equations, thresholds in one table.
7. Sec. 3.5 "Metrics": delete "may be unaligned or Kabsch-aligned". Write the RMSD once: superpose on atom set `A` by Kabsch, read on atom set `M`, both restricted to atoms resolved in the reference. Then the three uses: ligand pose (`A` binding-site backbone, `M` ligand heavy atoms, minimum over symmetry-equivalent atom maps), state RMSD (`A` rigid core, `M` mobile segment; residue ranges in App. B), transporter state RMSD. Add lDDT-PLI and SuCOS-pocket with their one-line definitions and citations. Text from `docs/evaluation_cvs_amaro_sucos.md` and the progress page's CV section, rewritten in the paper's voice.

### Task 4. Results (Sec. 4)

Each subsection is written only from files produced by a script named in the reproducibility statement. Data freeze: **7 Oct, 18:00**; cells not converged by then are reported as such in App. B with their round count.

1. Sec. 4.1 "Tempering on the native sampler" (new, ~0.6 column + one figure + one table).
   Content available today: tilt at `s = -0.2` raises the mode-variance law by 1.16 (chignolin) and 1.06 (MEK1) with bonded-pair variance and lDDT unchanged; the noise knob needs about 290 rungs on MEK1 and was dropped; `Q / dof ~ 73` on both systems; predicted against observed swap acceptance (MEK1 validation ladder; OCC_13226 0.30 observed, 0.32 predicted).
   Figure: (a) `T_rel` per mode, theory curve and pilot points; (b) `Q` against degrees of freedom; (c) swap acceptance predicted vs observed for all ladders. Script to write: `scripts/paper/fig_tempering.py` reading `outputs/tempering_pilot_af3/` and the ladder audit logs.
2. Sec. 4.2 Boltz-2 surfaces. Keep the three paragraphs; change claims only where set 3 contradicts them. Fig. 3 from `scripts/progress_report/fes2d.py` data (set 3 only), one column per target, basin count and barrier in the caption from `scripts/fes_structure_report.py`. Add the sentence that the i.i.d. control and the biased arms now agree where they overlap, with the number (ΔF between arms on the common support), because that is the test the old run sets could not pass.
3. Sec. 4.3 ConforNet transfer. Table 3 is from the step-20 i.i.d. campaign on the old sampler. Regenerate it from the set-3 i.i.d. cells; keep the old table only if set 3 is not ready, labelled as such. Figs. 4 and 5 from `scripts/score_confornet_transfer_ladder.py` pointed at `outputs/ablation_5x11_af3`.
4. Sec. 4.4 "Runs N' Poses duality" (new, ~0.5 column + one two-panel figure). Surface on (training-pose similarity, RMSD to crystal) for the poorest and the best system; where the model's mass sits relative to the crystal pose and to the memorized pose; lDDT-PLI of the reweighted ensemble against the single-prediction value reported by the benchmark. Both cells are still queued (jobs 19079943/44); if they have fewer than 250 rounds at the freeze the subsection states the design and the figure is omitted, not placeheld.
5. Remove the sentence "Placeholder panels marked pending remain" once figures exist; no `placeholder.png` in the submitted build except Fig. 1 if the overview drawing is not ready (user's figure).

### Task 5. Abstract, introduction, discussion, conclusion

1. Abstract: replace the last two sentences. New content, in two sentences: the chain runs on the models' own sampler, so the control and every enhanced arm sample one law; the matrix, plus the pilot and the two post-cutoff pose systems. No numbers unless final by the freeze.
2. Introduction: text stays. Add one sentence to the last paragraph naming the sampler choice and its consequence, and extend the forward reference to the tempering section. Delete the commented-out drafts only if the user agrees (they are the user's working notes).
3. Fig. 1 caption: "reverse-SDE" wording checked; add the rigid motion only if the drawing shows it.
4. Discussion par. 3: "choose the reverse-SDE Heun integrator ... without inverting the nonlinear Heun map" becomes the native-sampler statement. Limitations: remove "noise tempering disables replica exchange"; add (a) the tilt knob is not one temperature, (b) the native sampler is itself cold and mode dependent, so the surface is that of the sampler as shipped, (c) barrier choice per target, (d) homology-model references (kept).
5. Conclusion: one clause on the common sampler; one sentence on the pose pair if Sec. 4.4 has data.

### Task 6. Appendix B and reproducibility

1. Matrix tables regenerated by `scripts/ablation_matrix.py` / `convergence_from_dump.py --run-root outputs/ablation_5x11_af3`: rounds, ESS/N, swap rate, tau_int per cell.
2. New table: per-target CV definitions (atom sets `A`, `M`, residue ranges, reference PDB, numbering offset), generated from `GROUND_TRUTH_CVS` in `scripts/ablation_5x11_campaigns.py` so the paper cannot drift from the campaigns.
3. New table: ladder per target (degrees of freedom, `Q`, rungs, hottest shift, predicted and observed swap rate) from `scripts/plan_tilt_ladders.py` and the audit logs.
4. Reproducibility statement rewritten: run set 3 roots, sampler fingerprint fields, scripts for each figure and table, date of the freeze. The launcher-timing anecdote is cut to one sentence or removed.

### Task 7. Bibliography

Add or confirm: AlphaFold 3 supplement for Algorithm 18 (already `abransom2024af3`; cite the algorithm number in text), OpenFold3, Runs N' Poses (`skrinjar2026memorization` exists; check it is the benchmark paper), SuCOS, lDDT-PLI / OpenStructure, PoseBusters (exists). Each entry verified against the publisher record before it goes in.

### Task 8. Checks before anything is shown to the user

| Check | How |
|---|---|
| Builds | `make` (tectonic) in the paper repo; zero undefined references, zero overfull boxes above 5 pt in new text |
| Stale terms gone | `grep -n "stochastic_heun\|reverse_sde_euler\|Karras Heun\|adaptive_sigma\|tempering_sigma_min\|schedule power\|pending\|placeholder"` returns only intended hits |
| Style | `grep -n -i` over the banned list of Sec. 2 on the diff; `grep -n -- "---"` for em-dashes |
| Maths equals code | A notebook-free script `scripts/paper/check_paper_maths.py`: Algorithm 18 step as typeset vs `af3_step` on the Gaussian mock; weight of Prop. 3 vs recorded `log_w`; recursion of the new proposition vs `harmonic_mode_temperature`; RMSD as typeset vs `kabsch_rmsd_align_measure_torch` on a random structure |
| Every number traceable | Each number in Secs. 3 to 4 and App. B carries a `% src: <script> <file>` comment on its line |
| Length | Main text within the ICML page limit; if over, App. B absorbs Sec. 3.4's threshold table and the per-model sampler details |
| Diff review | `latexdiff` PDF against the 14 Sep commit for the user |

## 5. Order and time

| Day | Work |
|---|---|
| 3 Oct | Task 0 (user), Tasks 1 and 2 drafted (no data needed), `check_paper_maths.py` |
| 4 Oct | Task 3; figure scripts for 4.1; App. B generators |
| 5 Oct | Sec. 4.1 written from pilot data; Tasks 5 and 7; first full build and latexdiff to the user |
| 6 Oct | User's comments; Sec. 4.2 and 4.3 drafted on whatever set 3 has, numbers marked by `% src` |
| 7 Oct | Freeze 18:00; regenerate every figure and table; Sec. 4.4 decided |
| 8 Oct | Checks of Task 8, page fitting, final read for voice |
| 9 Oct | Buffer; merge to `main` and push only on the user's word |

Theory and setup do not depend on the running jobs and can be finished first. Results depend on set 3: at the 3 Oct snapshot 13 cells run, 11 are requeued, 10 are queued, and the 1a9u column and both pose cells have restarted or not started.

## 6. Risks

- Set 3 incomplete at the freeze. The paper then reports the converged cells and lists the rest with round counts; no surface from run sets 1 or 2 is used for a between-arm comparison.
- The pose-pair cells may not start in time. Sec. 4.4 falls back to the design paragraph in Sec. 3.1 and one sentence in the Discussion.
- The claim "mostly unimodal" was written before set 3. If the fixed RMSD definitions or the common sampler change the picture on MEK1, kinase or EF-Tu, Sec. 4.2, the Discussion and the Conclusion are rewritten from the data, not patched.
- Overleaf and local edits diverge. Mitigated by the branch and by Task 0.

## 7. Decisions for the user

1. Uncommitted edits in the paper repo (Task 0): commit as they are, or do you want to look first?
2. Kinase state names: rename the two Src references to what they are, or swap in a true DFG-out reference (which means rerunning that column)?
3. Stochastic Heun: cut from the paper except for one remark (recommended), or keep App. A.1 as a second kernel?
4. Runs N' Poses: a results subsection if the data arrive (recommended), or setup and outlook only?
5. Commented-out drafts in the introduction: leave, or delete for the submission build?
6. Other Boltz-2 targets still at the 250 kBT barrier (Explore ESS/N 0.06 to 0.14): rerun at 40 before the freeze, or report as is with the ESS in App. B?

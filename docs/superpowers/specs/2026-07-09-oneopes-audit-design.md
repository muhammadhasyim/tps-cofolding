# OneOPES Full Audit: Paper + PLUMED2 vs GPU Port

**Date:** 2026-07-09  
**Scope:** Audit only (no fixes applied).  
**References:** OneOPES paper (`one_opes_paper/61d750d8-06ee-40ac-aa41-0eb8e83074e5.tex`), PLUMED2 `OPESmetad.cpp` / `OPESexpanded.cpp`, paper study inputs (`third_party/plumed_studies/oneopes/`), torch port (`opes_gpu.py`, `opes_expanded_gpu.py`, `replica_exchange.py`).

---

## Executive summary

**Replica exchange is implemented** in our codebase at [`replica_exchange.py`](../../src/tps_cofolding/evaluation/tps/replica_exchange.py) (`attempt_replica_swap`, `run_oneopes`). It is **not** in PLUMED2 — the paper relies on **GROMACS Hamiltonian REMD** with per-replica `plumed.dat`. Confusing `WALKERS_MPI` (shared bias) or `OPES_EXPANDED` (expanded-ensemble bias) with paper OneOPES replica exchange is the main source of “where is RE?” confusion.

The port is **not** a wholesale missing implementation, but the audit finds **several P0 physics bugs** (missing bare physical energy in Eq. 3 acceptance; explore fixed-σ not scaled by √γ) and **multiple P1 parity / completeness gaps** (Zed drift, batched walkers without aux/multithermal, `shared_explore` violating local biases, FES estimator confusion in eval vs study paths).

**Bottom line:** Treat paper-faithful OneOPES as **partially implemented** until P0 exchange energy and explore σ scaling are fixed and validated against PLUMED + paper study inputs.

---

## Where is replica exchange? (call graph)

```mermaid
flowchart TD
  study[oneopes.py run_oneopes_study]
  runner{runner}
  seq[replica_exchange.run_oneopes]
  bat[replica_exchange.run_oneopes_batched]
  shoot[tps_step / run_tps_walkers]
  swap[attempt_replica_swap Eq3]
  bias[replica_total_bias V_TOT]

  study --> runner
  runner -->|n_walkers==1| seq
  runner -->|n_walkers>1| bat
  seq --> shoot
  bat --> shoot
  seq -->|mc_step % exchange_interval==0| swap
  bat -->|mc_step % exchange_interval==0| swap
  swap --> bias
```

| Layer | Location | Role |
|-------|----------|------|
| Paper Eq. 3 | GROMACS H-REMD | Coordinate swaps; PLUMED supplies per-replica bias only |
| PLUMED2 | — | **No** Hamiltonian REMD; `WALKERS_MPI` is unrelated shared-bias MW |
| Our exchange | `attempt_replica_swap` L385–447 | Metropolis on cross-evaluated bias stack |
| Our driver | `run_oneopes` L456–639 | Per-replica `tps_step` + periodic neighbor swaps |
| Campaign | `oneopes.py` L178–351 | Builds per-replica stacks, validates cadence, collects replica-0 samples |

---

## Audit matrix — Eq. 3 Replica exchange

| Requirement (paper) | PLUMED2 | Our implementation | Status | Evidence / notes |
|---------------------|---------|-------------------|--------|------------------|
| N replicas (paper: 8) with **independent local** bias stacks | Separate `plumed.dat` per folder | `_build_torch_per_replica_stacks` builds distinct `TorchOPESBias` per replica | **PASS** | `oneopes.py` L97–175 |
| `V_i^TOT` = explore + aux MultiCV + multithermal | Composite per replica | `replica_total_bias` sums stack via `_replica_bias_stack` | **PASS** | `replica_exchange.py` L207–355 |
| **Not** shared multi-walker global bias | `WALKERS_MPI` warns if replicas don't share | Default torch path: per-replica objects; `shared_explore` mode shares one explore bias | **FAIL** (mode) | `oneopes.py` L207–210, `replica_exchange.py` L557 |
| Eq. 3: `α = min(1, exp(β(-Ū_i(x_j)+Ū_i(x_i)-Ū_j(x_i)+Ū_j(x_j))))` | GROMACS | `log_accept = β * (-V_i(x_j)+V_i(x_i)-V_j(x_i)+V_j(x_j))` — **bias only** | **FAIL** | `replica_exchange.py` L300–355, L435–437; `_physical_energy` L195–204 **defined but never called** |
| `Ū = U + V_TOT` | MD engine + PLUMED bias | Exchange uses `V_TOT` only; bare `U` omitted even when `energy_fn` is set | **FAIL** | Multithermal `V_MT(U)` included via `energy_fn`, but `U` itself missing from acceptance |
| Equal `kBT` across replicas at exchange | Same thermostat T | `attempt_replica_swap` raises on `kbt` mismatch | **PASS** | `replica_exchange.py` L399–404 |
| Cross-evaluation does not deposit kernels | N/A (MD engine swaps coords) | `replica_total_bias` uses `evaluate` only | **PASS** | `test_replica_exchange.py` L211–225 |
| Staggered even/odd neighbor pairing | GROMACS REMD convention | `_exchange_pair_starts` | **PASS** | `replica_exchange.py` L450–453; tests L206–208 |
| Exchange interval = leading PACE / 10 | Paper Methods | `oneopes_cadence.py`; alanine YAML `exchange_interval: 500` with `pace: 5000` | **PASS** | Validated in `test_oneopes_parity.py` |
| Swap **coordinates** only; biases stay with replica index | GROMACS | Swaps `path` + `cv_committed`; bias objects stay on replica | **PASS** | `replica_exchange.py` L443–445 |
| Exchange uses **full** structure coordinates | Full MD config | `_exchange_terminal` uses path **terminal frame only** | **ADAPT** (TPS) | `replica_exchange.py` L224–229 — intentional TPS adaptation, not continuous MD |
| Monitor acceptance > ~10% | Paper guidance | Logged in stats; no automated gate | **PARTIAL** | Stats only; no acceptance-rate assertion in production runs |
| Progressive MultiCV aux on replicas 1–7 | Per-folder `plumed.dat` | `multicv_aux_count_for_replica` + `SliceCVBias` | **PASS** (n_walkers=1) | `oneopes.py` L151–173 |
| Progressive multithermal `TEMP_MAX` ladder | Per-replica inputs | trypsin/chignolin YAML progressive; alanine flat 600 | **PASS** | `test_replica_exchange.py` L228–250 |
| Batched walkers + full OneOPES stack | N/A | **Blocked** when aux or multithermal present | **INCOMPLETE** | `run_oneopes_batched` L744–749; `oneopes.py` L210–215 |

---

## Audit matrix — Eq. 1 OPES Explore (`TorchOPESBias` vs `OPESmetad` explore)

| PLUMED operation | PLUMED locus | Torch locus | Status | Tests |
|------------------|--------------|-------------|--------|-------|
| `bias_prefactor = γ - 1` | `OPESmetad.cpp` L401–404 | `opes_gpu.py` L214–217 | **PASS** | Parity stage D |
| `epsilon = exp(-BARRIER/(pref*kBT))` | L442 | L219–223 | **PASS** | `test_default_biasfactor_is_barrier_over_kbt` |
| Explore `kernel_cutoff = sqrt(2*BARRIER/kBT)` | L449–450 | L229–231 | **PASS** | — |
| Default `γ = BARRIER/kBT` | L388 | factory L220–226 | **PASS** | parity test L246 |
| Explore `height = 1` (unweighted KDE) | L1036–1038 | L1090–1094, L1051–1053 | **PASS** | — |
| Explore `KDEnorm = counter` | L1037 | L318–322, L1083–1087 | **PASS** | `test_fes_state_explore_scale_and_zed_denominator` |
| Skip first deposition step | update() step 0 | `_is_first_step` | **PASS** | — |
| PACE-gated deposition | `stride_` | `mc_step % pace` | **PASS** | — |
| Truncated Gaussian kernel | `evaluateKernel` | `_raw_kde` / `_raw_kde_batch` | **PASS** | Stage A parity |
| Kernel merge / compression | `mergeKernels` | `_merge_kernel_at` | **PASS** (residual drift) | Stage D relaxed tol |
| Zed = mean P at centers | L1175–1228 | `_update_zed` L976–1033 | **PARTIAL** | Documented drift; `test_ws6_opes_gpu` periodic fix |
| **Explore fixed SIGMA × √γ** | L427–431 | **Not applied** when `fixed_sigma` set | **FAIL** | `opes_gpu.py` L273–274 uses `fixed_sigma` directly; alanine `sigma: 0.2` |
| Adaptive SIGMA (paper: avoid for OneOPES) | L413–423 | Supported; campaigns use fixed σ | **PASS** (config) | — |
| Silverman σ rescale on deposit | L1081–1091 | `_deposition_sigma` L706–744 | **PASS** | `test_fixed_sigma_no_shrink` |
| `sigma_0/sigma` height ratio | L1096–1098 | L1095–1096 | **PASS** | — |
| `WALKERS_MPI` shared deposition | L1107–1154 | **Not implemented** (torch) | **N/A** for paper OneOPES | PLUMED-only; correct omission for paper |
| NLIST acceleration | `updateNlist` | Disabled (`_nlist_indices_for_grid` returns None) | **P2** | `opes_gpu.py` L512–518 |
| `max_bias_height_kbt` cap | — (extension) | Optional flooding cap | **N/A** | Intentional non-parity |
| `deposition_mode=opescom` / `batch_update` | — (FKC extension) | `batch_update` L1310+ | **N/A** | Not paper OneOPES |

### Critical explore σ bug (detail)

Paper alanine input: `SIGMA=0.2`, `BARRIER=50`, `kBT≈2.494` → `γ≈20.04`.

PLUMED explore internally sets `sigma0 = 0.2 * sqrt(γ) ≈ 0.895`.

Torch campaign passes `params.sigma: 0.2` → `fixed_sigma=0.2` → `sigma_0 = 0.2` with **no √γ scaling**.

Parity suite has **no** fixed-σ explore stage; stage D uses `ADAPTIVE` only. This gap was not caught by existing golden tests.

---

## Audit matrix — Eq. 2 Multithermal (`TorchOPESExpanded` vs `OPESexpanded`)

| Requirement | PLUMED | Torch | Status | Evidence |
|-------------|--------|-------|--------|----------|
| `V(U) = -kBT * log(Σ exp(-ECV + βΔF)/N)` | `calculate` L525–583 | `_bias_from_energy` L282–288 | **PASS** | `opes_expanded_gpu.py` |
| Online `ΔF` update | `updateDeltaF` L891–914 | `_update_delta_f` L375–397 | **PASS** | Structure matches PLUMED |
| Observation bootstrap | `init_fromObs` L771–834 | `_init_from_obs` L327–373 | **PASS** | — |
| PACE = leading / 100 | Paper; alanine `PACE=50` | `oneopes.py` L138 `pace // 100` | **PASS** | `oneopes_cadence.py` |
| `ECV_MULTITHERMAL` ladder | `4/plumed.dat` `TEMP_MAX=600` | `TorchOPESExpanded(temp_max=600)` | **PASS** | Alanine replicas 4–7 |
| MPI observation merge | `Allgather` on PACE | `mpi_comm.allgather` | **PASS** (PLUMED path) | `opes_expanded_gpu.py` L310–325 |
| Exchange includes multithermal via `energy_fn` | GROMACS Ū | `replica_total_bias` evaluates `V_MT(U)` | **PARTIAL** | Bias term present; bare `U` still missing (P0) |
| Multithermal deposition in batched walkers | N/A | **Not implemented** | **FAIL** | `run_tps_walkers` L650–654 rejects `energy_fn` |

---

## Audit matrix — FES estimation

Three estimators must stay separate:

| Estimator | Paper role | Our code | PLUMED ref | Status |
|-----------|------------|----------|------------|--------|
| **Replica-0 reweight** (instantaneous explore bias, 10% burn-in) | **Primary published analysis** | `oneopes_fes.py` → `fes_reweight_grid` | `FES_from_Reweighting.py` | **PASS** (formula); **PARTIAL** (σ for reweight uses campaign `sigma`, not √γ-scaled deposition σ) |
| **FES from STATE kernels** (`sf=γ` explore) | Internal OPES landscape | `fes_state_grid` / `opes_fes_estimate.py` | `FES_from_State.py` L115–117, L288 | **PASS** (formula matches PLUMED script) |
| **`F ≈ −V/(γ−1)`** | Convergence OPES only | Warned in `docs/opes_postprocessing.md` L70 | Same | **PASS** (documented) |

### FES formula checks

| Check | Expected | Our code | Status |
|-------|----------|----------|--------|
| `prob = KDE/(Zed·norm) + ε` | PLUMED STATE | `prob_grid` L491–505; CPU ref `fes_state.py` L73–79 | **PASS** |
| Bias `V = kBT·pref·log(prob/Zed+ε)` | `calculate` | `evaluate` L588–589 uses `prob=raw/kde_norm` | **PASS** (consistent with prob_grid) |
| Explore FES `F/kBT = -γ·log(prob/ref)` | `FES_from_State.py` L288 | `fes_scale_factor_tensor` L551–557 | **PASS** | `test_fes_state_explore_scale_and_zed_denominator` |
| Reweight `F = -kBT·logsumexp(bias_kbt - ½dist²)` | PLUMED | `fes_reweight_grid` L66–77 | **PASS** | `test_fes_reweight_cpu_matches_torch_grid` |
| Reweight uses **leading explore bias only** | Paper | `_replica0_explore_bias_kbt` L253–268 | **PASS** | Not total V_TOT |
| TPS eval primary FES | Kernel STATE | `fes_runner.py` → `estimate_opes_kernel_fes` | **OK** for eval | Different from paper study analysis path |
| Study FES | Replica-0 reweight on `phi` | `oneopes.py` L353–410 | **PASS** (intended) | `oneopes_alanine.yaml` `reweight_cv: phi` |

### FES risks

1. **Wrong estimator in reports:** TPS eval writes `opes_fes_*.npz` from kernel STATE; paper figures use replica-0 reweight. Both are valid but answer different questions — easy to miscompare.
2. **Reweight σ mismatch:** Study uses configured `sigma: 0.2` for reweight KDE bandwidth, but PLUMED explore deposition uses √γ-scaled σ₀ (when fixed σ bug is fixed, reweight σ must match deposition σ policy).
3. **STATE dump round-trip:** `state_io.py` writes PLUMED-compatible STATE; covered by `test_opes_fes_state.py` and parity FES stage E — not exercised on full OneOPES production checkpoints.

---

## P0–P3 bug inventory

### P0 — Wrong physics / wrong published analysis

| ID | Bug | Location | Impact |
|----|-----|----------|--------|
| **P0-1** | Eq. 3 exchange omits bare physical energy `U`; uses `V_TOT` only | `replica_exchange.py` L300–355, L435–437; `_physical_energy` unused | Metropolis acceptance does not match paper Ū=U+V; swaps can accept/reject incorrectly whenever `U(x_i)≠U(x_j)` |
| **P0-2** | Explore fixed `SIGMA` not multiplied by `√γ` (PLUMED explore semantics) | `opes_gpu.py` L273–274; `factory.py` L188–189 | Kernel width ~γ× too narrow vs PLUMED for alanine-like campaigns; biases and FES landscapes wrong |
| **P0-3** | `oneopes_mode: multiple_walkers` / `shared_explore` shares one explore bias across replicas | `oneopes.py` L207–210; `replica_exchange.py` L557, L849 | Violates paper “each replica builds its own local bias”; exchange cross-terms use wrong explore state |

### P1 — Parity drift / materially wrong landscapes

| ID | Bug | Location | Impact |
|----|-----|----------|--------|
| **P1-1** | Long explore streams: Zed incremental merge bookkeeping drift vs PLUMED | `opes_gpu.py` module doc L33–34; Stage D relaxed tolerance | Bias grid and STATE FES diverge over long runs |
| **P1-2** | Batched `run_tps_walkers` cannot run aux/multithermal (energy_fn blocked) | `loop.py` L650–654; `run_oneopes_batched` L744–749 | GPU batching path is explore-only; incomplete OneOPES |
| **P1-3** | `update_batch` implemented but production walker loop uses per-walker `update()` | `loop.py` L761–763 vs `opes_gpu.py` L1176–1247 | Slower; potential Zed ordering differences at scale |
| **P1-4** | Replica-0 reweight uses campaign `sigma`, not actual deposition σ (post-√γ / Silverman) | `oneopes.py` L374–378 | Reweight FES bandwidth may not match samples |
| **P1-5** | Cadence validation logs warning only on mismatch | `oneopes.py` L321–322 | Campaigns can run with wrong exchange/multithermal pacing |

### P2 — Incomplete features / performance

| ID | Bug | Location | Impact |
|----|-----|----------|--------|
| **P2-1** | NLIST disabled (always full kernel sum) | `opes_gpu.py` L512–518 | Correctness OK; performance only |
| **P2-2** | No torch `WALKERS_MPI` | By design for paper OneOPES | OK for paper; blocks PLUMED MW parity on torch |
| **P2-3** | Exchange acceptance rate not monitored/enforced | `run_oneopes` stats | Paper recommends >10%; no automated check |
| **P2-4** | TPS terminal-only exchange vs full-coordinate MD swap | `_exchange_terminal` | Documented adaptation; limits paper comparability |

### P3 — Documentation / naming confusion

| ID | Issue | Location |
|----|-------|----------|
| **P3-1** | `OPES_EXPANDED` ≠ replica exchange | PLUMED docs; easy to conflate with OneOPES RE |
| **P3-2** | `WALKERS_MPI` ≠ paper replica exchange | `plumed_mpi_walkers.py` docstring; `oneopes_mpi.py` |
| **P3-3** | Eval kernel-STATE FES vs study replica-0 reweight not prominent in one doc | Split across `opes_postprocessing.md` and study YAML |

---

## Test coverage map

| Area | Existing tests | Gap |
|------|----------------|-----|
| Eq. 3 cross-terms (mock bias) | `test_replica_exchange.py`, `test_oneopes_integration.py` | No test with physical `U` in acceptance |
| Per-replica independent deposits | `test_oneopes_per_replica_bias.py` | — |
| Cadence | `test_oneopes_parity.py` | No fail-on-warn integration |
| Replica-0 reweight FES | `test_oneopes_parity.py` L74+ | No alanine golden vs PLUMED COLVAR |
| FES STATE explore sf/ζ | `test_fes_state_explore_scale_and_zed_denominator` | — |
| Torch vs PLUMED OPES | `tests/parity/test_opes_plumed_parity.py` stages A–E | **Missing: fixed-σ explore stage** (alanine regime) |
| Multithermal live | `test_plumed_composite_live.py` | No torch `TorchOPESExpanded` vs PLUMED ΔF parity |
| Batched + multithermal gate | `test_oneopes_batched_gate.py` | — |
| Zed periodic CV | `test_ws6_opes_gpu.py` | — |

### Recommended new tests (evidence pack)

1. `test_exchange_includes_physical_energy` — hand-computed Eq. 3 with mock `U` and `V`.
2. `test_explore_fixed_sigma_sqrt_gamma` — torch `sigma=0.2` matches PLUMED `sigma0` after √γ.
3. `test_oneopes_alanine_plumed_parity_short` — drive PLUMED study `0/plumed.dat` vs torch for N depositions.
4. `test_reweight_sigma_matches_deposition` — study FES uses deposition σ not raw YAML σ.
5. `test_shared_explore_rejected_for_oneopes_campaign` — fail or warn if `oneopes_mode: multiple_walkers`.

---

## Architecture: TPS vs MD OneOPES

| Aspect | Paper (GROMACS+PLUMED) | Our TPS port | Classification |
|--------|------------------------|--------------|----------------|
| Sampling moves | Continuous MD + bias forces | TPS shooting + MC | ADAPT |
| Exchange unit | Full atomic coordinates | Whole `TPSPath` (terminal used for acceptance) | ADAPT |
| Replica bias ownership | Per-replica files | Per-replica `TorchOPESBias` objects | MATCH |
| Analysis replica | Replica 0, 10% burn-in, explore bias weights | `Replica0Sample` + `compute_replica0_reweight_fes` | MATCH |
| MPI | GROMACS replica MPI | Optional PLUMED `WALKERS_MPI` only | PARTIAL |

---

## Ordered fix plan (post-audit)

Execute in this order — each step gated by a new failing test.

### Phase 1 — P0 physics (blocking)

1. **P0-1:** Add `U(x)` to `replica_total_bias` / `attempt_replica_swap` via `energy_fn`; update Eq. 3 tests with hand-computed `U+V` acceptance.
2. **P0-2:** Apply explore `sigma_0 = fixed_sigma * sqrt(γ)` in `TorchOPESBias.__init__` (match `OPESmetad.cpp` L429–431); add parity stage `stage_e_explore_fixed_sigma`.
3. **P0-3:** Deprecate or hard-error `oneopes_mode: multiple_walkers` for `engine: torch` OneOPES campaigns; document PLUMED-only MW path.

### Phase 2 — P1 parity & completeness

4. **P1-1:** Tighten Zed incremental path or force full recompute threshold; reduce Stage D tolerance after fix.
5. **P1-2 / P1-3:** Wire `update_batch` + `energy_fn` into `run_tps_walkers` / batched OneOPES for aux+multithermal, or document permanent `n_walkers=1` requirement in all multithermal YAML.
6. **P1-4:** Record deposition σ per replica-0 sample; use in `compute_replica0_reweight_fes`.
7. **P1-5:** Promote cadence `validate_oneopes_cadence` failure to hard error in study driver.

### Phase 3 — P2 / validation

8. **P2-1:** Fix or remove NLIST; re-enable with correct bounding box.
9. **P2-3:** Log and assert exchange acceptance rate in long runs.
10. Run short alanine OneOPES torch vs PLUMED (`third_party/plumed_studies/oneopes/Alanine/OneOPES/`) parity campaign.

### Phase 4 — P3 docs

11. Add `docs/oneopes.md` clarifying: RE location, three FES estimators, torch vs plumed engines, TPS adaptations.

---

## Success criteria (audit complete)

- [x] Every paper Eq. 1–3 requirement mapped with pass/fail/adapt status
- [x] Replica exchange call graph documented
- [x] FES paths labeled (reweight vs STATE vs wrong identity)
- [x] P0–P3 inventory with file references
- [x] Ordered fix plan by root cause
- [x] Test gaps enumerated

**Next step:** User review this spec; then implement Phase 1 tests + fixes in a follow-up session.

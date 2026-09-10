# Composite OPES + MultiCV Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Attach the paper OneOPES MultiCV layer to every *hot* composite rung so transversal CVs can flatten hidden barriers, while r0 stays leading-CVs-only on the shared MW kernel.

**Architecture:** Keep `CompositeOpesBias` (leading 2D kernel + optional `V_mt`) as `explore_bias`. Add progressive `SliceCVBias` auxiliaries via the existing `replica.auxiliary_biases` stack. Schedule by **MW group index**, not flat walker slot: group 0 (γ=1, 10 walkers) gets zero aux; group 1 gets aux 0; group 2 gets aux 0–1; groups ≥3 (including the hottest rungs) get all three. Do not fold MultiCV into `CompositeOpesBias`. Do not put aux on the multi-walker r0 group. Steer and occupancy stay on `ligand_rmsd` / `ligand_pocket_dist`.

**Tech Stack:** Python, pytest, `TorchOPESBias` + `SliceCVBias`, existing `replica_total_bias` / `tps_step` aux deposit, Particle Gibbs cSMC.

## Global Constraints

- Do not edit `/home/mh7373/.cursor/plans/r0_particle_gibbs_split_4071a087.plan.md` or the Particle Gibbs plan file.
- Do not `scancel` SLURM / wrap-node jobs. Do not kill the live `pg_split_v1` pair unless the user asks.
- Do not resume `outputs/mek1_opes_composite_pt_pg_split_v1/` (or `pg_v1` / unsteer / steer+MH) into a MultiCV root.
- `bias.method` stays `opes_composite`. `replicas.mode: mw`, `bias_sharing: per_group`.
- r0 (`tempering_params == (1, 1)`) never receives MultiCV. Every hot group does.
- Leading CVs stay `ligand_rmsd`, `ligand_pocket_dist`. Default aux CVs: `ligand_theta`, `ligand_phi`, `ligand_contacts` (already in `study.fes.dump_cvs`).
- Paper aux knobs: `aux_barrier: 3.0` kJ/mol, `aux_pace = 2 * bias.pace`, 1D `opes_explore` kernels.
- FKC steer stays `steer_cv_names: [ligand_rmsd, ligand_pocket_dist]`. Do not steer on aux.
- cSMC incremental weights must see `V_TOT = V_composite + Σ V_aux`. Exchange already sums the stack.
- Cross-replica / cohort cSMC batching must stay on. Aux is a CV-space potential, not a Heun-kernel change.
- Invariant: a group with `n_walkers > 1` must have zero aux (only r0 is multi-walker).
- Tests before implementation. Imports at module top. No commit unless the user asks.

## File map

- Modify: `src/tps_cofolding/evaluation/tps/studies/oneopes.py` — lift MW+aux ban for composite; pass aux into `_build_composite_oneopes_stacks`; validate the MW invariant.
- Modify: `src/tps_cofolding/evaluation/tps/replica_exchange.py` — `can_batch_cross_replica_shoots` must allow aux; `_deposit_after_csmc_cohorts` must `aux.update`.
- Modify: `src/tps_cofolding/evaluation/tps/particle_gibbs.py` — add aux `V/kBT` into `_v_kbt_rows`.
- Modify: `tests/test_composite_oneopes_stacks.py`, `tests/test_mek1_composite_campaign.py`, `tests/test_particle_gibbs.py`.
- Create: `tests/test_composite_multicv.py` — schedule, MW invariant, batching, deposit.
- Modify (hand-maintained, do not wait on the generator):  
  `data/campaigns/studies/oneopes_mek1_fzc_opes_composite_pt_metad_steer_pg.yaml`  
  `data/campaigns/studies/oneopes_mek1_fzc_opes_composite_pt_explore_steer_pg.yaml`  
  **or** new `*_multicv.yaml` twins plus launcher `GIBBS=1` / `MULTICV=1` output root `outputs/mek1_opes_composite_pt_pg_multicv_v1/`. Prefer **new twins** so the running split pair’s YAML is not rewritten under it.

---

### Task 1: MW invariant and group-index schedule

**Files:**
- Modify: `src/tps_cofolding/evaluation/tps/studies/oneopes.py` (`validate_composite_score_pt_campaign`, MW `aux_cvs` raise ~L1662)
- Test: `tests/test_composite_multicv.py`

**Interfaces:**
- Consumes: `multicv_aux_count_for_replica(replica_index, n_aux_cvs) -> int` in `src/tps_cofolding/physics/bias/plumed_composite.py` (already: index 0 → 0, 1 → 1, 2 → 2, ≥3 → `min(3, n_aux)`).
- Produces: `validate_composite_multicv_groups(replica_cfg, aux_cvs) -> None`. Composite MW may list `aux_cvs`; a group with `n_walkers > 1` and `multicv_aux_count_for_replica(group_idx, n) > 0` is illegal.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_composite_multicv.py
from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig, ReplicaExchangeConfig
from tps_cofolding.evaluation.tps.studies.oneopes import (
    MW_MODE,
    validate_composite_multicv_groups,
)
from tps_cofolding.physics.bias.plumed_composite import multicv_aux_count_for_replica


def test_schedule_r0_zero_hot_rungs_full() -> None:
    aux = ("ligand_theta", "ligand_phi", "ligand_contacts")
    assert multicv_aux_count_for_replica(0, 3) == 0
    assert multicv_aux_count_for_replica(1, 3) == 1
    assert multicv_aux_count_for_replica(2, 3) == 2
    assert multicv_aux_count_for_replica(3, 3) == 3
    assert multicv_aux_count_for_replica(138, 3) == 3  # hottest MEK1 group


def test_mw_r0_with_aux_cvs_is_legal() -> None:
    cfg = ReplicaExchangeConfig(
        mode=MW_MODE,
        bias_sharing="per_group",
        replicas=[
            ReplicaConfig(kbt=2.5, score_scale=1.0, n_walkers=10),
            ReplicaConfig(kbt=2.5, score_scale=0.99, n_walkers=1),
            ReplicaConfig(kbt=2.5, score_scale=0.98, n_walkers=1),
            ReplicaConfig(kbt=2.5, score_scale=0.97, n_walkers=1),
        ],
    )
    validate_composite_multicv_groups(
        cfg, aux_cvs=("ligand_theta", "ligand_phi", "ligand_contacts"),
    )


def test_mw_group_with_walkers_and_aux_is_illegal() -> None:
    cfg = ReplicaExchangeConfig(
        mode=MW_MODE,
        bias_sharing="per_group",
        replicas=[
            ReplicaConfig(kbt=2.5, score_scale=1.0, n_walkers=10),
            ReplicaConfig(kbt=2.5, score_scale=0.99, n_walkers=4),  # would get 1 aux
        ],
    )
    try:
        validate_composite_multicv_groups(cfg, aux_cvs=("ligand_theta",))
    except ValueError as exc:
        assert "n_walkers > 1" in str(exc)
    else:
        raise AssertionError("expected ValueError")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pixi run pytest tests/test_composite_multicv.py -v`  
Expected: FAIL — `validate_composite_multicv_groups` is not defined.

- [ ] **Step 3: Implement the validator and lift the composite MW ban**

Add next to `validate_composite_score_pt_campaign` in `oneopes.py`:

```python
def validate_composite_multicv_groups(
    replica_cfg: ReplicaExchangeConfig,
    *,
    aux_cvs: Sequence[str],
) -> None:
    """MultiCV is legal on composite MW only when multi-walker groups have zero aux."""
    names = tuple(str(c) for c in aux_cvs)
    if not names:
        return
    n_aux = len(names)
    for group_idx, rep in enumerate(replica_cfg.replicas):
        depth = multicv_aux_count_for_replica(group_idx, n_aux)
        if int(rep.n_walkers) > 1 and depth > 0:
            raise ValueError(
                "composite MultiCV cannot attach to a multi-walker group "
                f"(group {group_idx} n_walkers={rep.n_walkers} n_aux={depth}); "
                "keep aux off r0 / any n_walkers>1 rung",
            )
```

In `run_oneopes_study`, replace the hard MW ban:

```python
        if aux_cvs:
            raise ValueError("multi-walker rungs do not support auxiliary MultiCV replicas yet")
```

with:

```python
        if aux_cvs and not composite_score_pt:
            raise ValueError(
                "multi-walker rungs do not support auxiliary MultiCV replicas yet"
            )
```

`composite_score_pt` is assigned a few lines later today. **Move** the `expanded_score_pt` / `composite_score_pt` assignments **above** this MW block, then call `validate_composite_multicv_groups(replica_cfg, aux_cvs=aux_cvs)` inside `if composite_score_pt and aux_cvs`.

- [ ] **Step 4: Run the new tests**

Run: `pixi run pytest tests/test_composite_multicv.py -v`  
Expected: PASS.

---

### Task 2: Attach progressive aux to composite stacks

**Files:**
- Modify: `src/tps_cofolding/evaluation/tps/studies/oneopes.py` (`_build_composite_oneopes_stacks`)
- Test: `tests/test_composite_oneopes_stacks.py`, `tests/test_composite_multicv.py`

**Interfaces:**
- Consumes: `validate_composite_multicv_groups`, `multicv_aux_count_for_replica`, `SliceCVBias`, `build_bias_from_config`.
- Produces: `_build_composite_oneopes_stacks(..., aux_cvs=(), aux_barrier=3.0, aux_sigma=...)` returns `auxiliary_biases_list` aligned with **walker slots** (r0 repeated `n_walkers` times, all `()`).

- [ ] **Step 1: Write the failing stack test**

```python
def test_build_composite_stacks_hot_rungs_get_progressive_aux(tmp_path: Path) -> None:
    replica_cfg = _mw_cfg(n_r0=3, n_rungs=6)
    explore_cfg = {
        "engine": "torch",
        "method": "opes_composite_score_pt",
        "cvs": ["ligand_rmsd", "ligand_pocket_dist"],
        "kbt": 2.5,
        "pace": 1,
        "params": {
            "kernel_method": "opes_explore",
            "barrier": 50.0,
            "biasfactor": 50.0,
            "sigma": [0.05, 0.02],
            "multithermal_start_replica": 4,
        },
    }
    explore_biases, aux = _build_composite_oneopes_stacks(
        replica_cfg,
        explore_cfg=explore_cfg,
        device="cpu",
        work_dir=tmp_path,
        mpi_comm=None,
        aux_cvs=("ligand_theta", "ligand_phi", "ligand_contacts"),
        aux_barrier=3.0,
        aux_sigma=(0.08, 0.25, 0.10),
    )
    assert len(explore_biases) == 8
    assert all(a == () for a in aux[:3])          # r0 walkers
    assert len(aux[3]) == 1                       # group 1
    assert len(aux[4]) == 2                       # group 2
    assert len(aux[5]) == 3                       # group 3
    assert len(aux[6]) == 3                       # group 4 (also has V_mt)
    assert len(aux[7]) == 3                       # group 5 hottest
    from tps_cofolding.physics.bias.slice_cv_bias import SliceCVBias
    assert all(isinstance(b, SliceCVBias) for b in aux[7])
    assert aux[7][0].cv_index == 2
    assert aux[7][1].cv_index == 3
    assert aux[7][2].cv_index == 4
```

`cv_index` is `leading_ndim + aux_idx` with `leading_ndim=2`, so 2, 3, 4 on a dump vector `(rmsd, pocket, theta, phi, contacts, ...)`.

- [ ] **Step 2: Run it — expect FAIL** (`_build_composite_oneopes_stacks` still returns `[()] * n` and does not take `aux_cvs`).

- [ ] **Step 3: Implement stack attachment**

Change the signature and the per-group loop. After building `bias` for `group_idx`:

```python
def _build_composite_oneopes_stacks(
    replica_cfg: ReplicaExchangeConfig,
    *,
    explore_cfg: dict[str, Any],
    device: str,
    work_dir: Path,
    mpi_comm: Any | None,
    aux_cvs: tuple[str, ...] = (),
    aux_barrier: float = 3.0,
    aux_sigma: float | Sequence[float] = 0.1,
    aux_pace: int | None = None,
) -> tuple[list[Any], list[tuple[Any, ...]]]:
    ...
    leading_ndim = len(tuple(explore_cfg.get("cvs") or ()))
    leading_pace = int(explore_cfg.get("pace", 1))
    pace_aux = int(aux_pace) if aux_pace is not None else max(1, 2 * leading_pace)
    auxiliary_lists: list[tuple[Any, ...]] = []
    for group_idx, rep in enumerate(replica_cfg.replicas):
        ...
        n_walkers = int(sizes[group_idx]) if replica_cfg.is_mw else 1
        ...
        n_aux = multicv_aux_count_for_replica(group_idx, len(aux_cvs))
        aux_biases: list[Any] = []
        for aux_idx in range(n_aux):
            sigma_i = (
                float(aux_sigma[aux_idx])
                if isinstance(aux_sigma, (list, tuple))
                else float(aux_sigma)
            )
            inner = build_bias_from_config(
                {
                    "engine": explore_cfg["engine"],
                    "method": "opes_explore",
                    "cvs": [aux_cvs[aux_idx]],
                    "kbt": float(rep.kbt),
                    "pace": pace_aux,
                    "params": {"barrier": float(aux_barrier), "sigma": sigma_i},
                },
                device=device,
                work_dir=work_dir / f"replica_{group_idx}" / f"aux_opesE{aux_idx + 1}",
                mpi_comm=mpi_comm,
            )
            aux_biases.append(
                SliceCVBias(inner=inner, cv_index=leading_ndim + aux_idx),
            )
        aux_tuple = tuple(aux_biases)
        explore_biases.extend([bias] * n_walkers)
        auxiliary_lists.extend([aux_tuple] * n_walkers)
    return explore_biases, auxiliary_lists
```

Call site (`composite_score_pt` branch) must pass `aux_cvs`, `aux_barrier=float(explore_params.get("aux_barrier", 3.0))`, and `aux_sigma=explore_params.get("aux_sigma", (0.08, 0.25, 0.10))`.

The extended study `cv_fn` must already include aux names (existing `need_extended = bool(aux_cvs) or bool(dump_cvs)`). Confirm dump order is leading CVs then aux CVs then leftover dump extras, or set `cv_index` from the **resolved** name list, not assume `leading_ndim + aux_idx` if dump order differs.

**Name-index rule (do this, do not guess):** after `aux_names` / dump concat is built (~L1810), compute

```python
aux_cv_index = {name: stored_cv_names.index(name) for name in aux_cvs}
```

and pass that map into the stack builder so `SliceCVBias.cv_index` is the real column. Add a test that `ligand_theta` lands on the dump index, not blindly `2`, if dump is `(rmsd, pocket, contacts, rmsd_to_bound, theta, phi)`.

Current MEK1 dump order:

```
ligand_rmsd, ligand_pocket_dist, ligand_contacts, rmsd_to_bound, ligand_theta, ligand_phi
```

So default aux `(theta, phi, contacts)` maps to indices **4, 5, 2**, not 2, 3, 4. The stack builder **must** take `aux_cv_indices: tuple[int, ...]`.

- [ ] **Step 4: Run stack tests**

Run: `pixi run pytest tests/test_composite_oneopes_stacks.py tests/test_composite_multicv.py -v`  
Expected: PASS. Existing `test_build_composite_stacks_local_per_group` still sees empty aux when `aux_cvs=()`.

---

### Task 3: Keep batched cSMC; include aux in V and deposit

**Files:**
- Modify: `src/tps_cofolding/evaluation/tps/replica_exchange.py` (`can_batch_cross_replica_shoots`, `_deposit_after_csmc_cohorts`)
- Modify: `src/tps_cofolding/evaluation/tps/particle_gibbs.py` (`csmc_suffix_update_batch`, `_v_kbt_rows`)
- Test: `tests/test_composite_multicv.py`, `tests/test_particle_gibbs.py`

**Interfaces:**
- Consumes: `replica.auxiliary_biases`, `SliceCVBias.evaluate` / `update`.
- Produces: `can_batch_cross_replica_shoots` ignores aux. `_v_kbt_rows(..., auxiliary_biases=...)` adds `Σ V_aux/kBT`. `_deposit_after_csmc_cohorts` calls `aux.update(committed_cv, mc_step)` on the **full** CV (not the leading slice).

Why this is required: `can_batch_cross_replica_shoots` currently returns `False` if any replica has aux. That would serialize 148 `tps_step`s and kill the split-PG throughput. Aux does not change `generate_suffix`. Incremental `log G_j` without aux would make cSMC sample the old `π_V` and ignore MultiCV.

- [ ] **Step 1: Write failing tests**

```python
def test_cross_replica_batch_allows_hot_aux() -> None:
    from tps_cofolding.evaluation.tps.replica_exchange import (
        ReplicaState,
        can_batch_cross_replica_shoots,
    )
    # build two ReplicaState stubs with matching path length, walker dim 1,
    # one empty aux, one SliceCVBias dummy; assert can_batch_cross_replica_shoots
    # is True. Reuse the existing replica fixtures in test_replica_exchange
    # if a OneOPESRunState helper is already there.


def test_csmc_log_g_includes_aux_delta_v() -> None:
    # Unit-level: _v_kbt_rows with a mock aux whose evaluate is 2.0 * cv[index]
    # differs from the no-aux row by 2.0 / kbt.
    ...


def test_deposit_after_csmc_updates_aux(monkeypatch) -> None:
    # After _deposit_after_csmc_cohorts, a recording SliceCVBias.inner.update
    # was called once with the full committed CV.
    ...
```

Follow existing `OneOPESRunState` / path fixtures in `tests/test_replica_exchange.py` and `tests/test_particle_gibbs.py` rather than inventing a new path class. If a full `ReplicaState` is heavy, test `can_batch_cross_replica_shoots` by constructing the minimal state the function reads: `n_walkers_per_replica=1`, `path.n_steps`, `path.trajectory.shape[1]==1`, `auxiliary_biases`, `explore_bias` not a per-group expanded PT.

- [ ] **Step 2: Run — expect FAIL** (batch still False; `_v_kbt_rows` has no aux kwarg).

- [ ] **Step 3: Implementation**

In `can_batch_cross_replica_shoots`, **delete** the

```python
        if replica.auxiliary_biases:
            return False
```

loop body. Update the docstring: aux is allowed; it is CV-space only.

In `particle_gibbs.py`, extend `_v_kbt_rows`:

```python
def _v_kbt_rows(
    biases: Sequence[Any | None],
    x: torch.Tensor,
    cv_fn: Callable[[torch.Tensor], torch.Tensor] | None,
    *,
    n_particles: int,
    auxiliary_biases: Sequence[Sequence[Any]] | None = None,
) -> torch.Tensor:
    out = ...  # existing explore / composite V
    if not auxiliary_biases:
        return out
    for r, aux_stack in enumerate(auxiliary_biases):
        if not aux_stack:
            continue
        sl = slice(r * n_p, (r + 1) * n_p)
        out[sl] = out[sl] + _evaluate_aux_v_kbt(aux_stack, x[sl], cv_fn)
    return out
```

`_evaluate_aux_v_kbt` evaluates each `SliceCVBias` on the **full** `cv_fn(x)` (same as `tps_step`). Thread `auxiliary_biases` from `csmc_suffix_update_batch` (new optional kwarg, default empty) and from `_csmc_replicas_cross_batched` as `[list(replicas[i].auxiliary_biases) for i in slots]`.

Girsanov / steer stays on the leading kernel only (`resolve_steer_bias` of `explore_bias`). Do not add aux gradients to `guide_fn`.

In `_deposit_after_csmc_cohorts`, after `_journal_and_update_single` / shared deposit, for each slot:

```python
        committed_full = rep.cv_committed
        if committed_full is None:
            committed_full = cv_fn(rep.path.terminal)
        for aux in rep.auxiliary_biases:
            aux.update(committed_full, mc_step)
```

Do **not** pass the leading-only `cv_dep` into aux.

- [ ] **Step 4: Run**

Run: `pixi run pytest tests/test_composite_multicv.py tests/test_particle_gibbs.py tests/test_composite_oneopes_stacks.py tests/test_replica_exchange.py -q`  
Expected: PASS. If a pre-existing MockBias `kernel.centers` failure appears on the MH path, do not treat it as this task unless this diff caused it.

---

### Task 4: Campaign YAML twins and launcher root

**Files:**
- Create: `data/campaigns/studies/oneopes_mek1_fzc_opes_composite_pt_metad_steer_pg_multicv.yaml`
- Create: `data/campaigns/studies/oneopes_mek1_fzc_opes_composite_pt_explore_steer_pg_multicv.yaml`
- Modify: `scripts/run_mek1_opes_composite_local.sh` (`MULTICV=1` → new out/log roots)
- Test: `tests/test_mek1_composite_campaign.py`

**Interfaces:**
- Consumes: `bias.params.aux_cvs`, `aux_barrier`, `aux_sigma` already popped in `run_oneopes_study`.
- Produces: two new campaigns; live `*_steer_pg.yaml` files used by `pg_split_v1` stay untouched.

- [ ] **Step 1: Write campaign tests first**

```python
MULTICV_METAD = ROOT / "data/campaigns/studies/oneopes_mek1_fzc_opes_composite_pt_metad_steer_pg_multicv.yaml"
MULTICV_EXPLORE = ROOT / "data/campaigns/studies/oneopes_mek1_fzc_opes_composite_pt_explore_steer_pg_multicv.yaml"


def test_mek1_composite_multicv_yaml() -> None:
    for path, kernel in (
        (MULTICV_METAD, "opes_metad"),
        (MULTICV_EXPLORE, "opes_explore"),
    ):
        with path.open() as fh:
            doc = yaml.safe_load(fh)
        params = doc["bias"]["params"]
        assert params["aux_cvs"] == [
            "ligand_theta",
            "ligand_phi",
            "ligand_contacts",
        ]
        assert float(params["aux_barrier"]) == 3.0
        assert list(params["aux_sigma"]) == [0.08, 0.25, 0.10]
        assert params["kernel_method"] == kernel
        assert doc["replicas"]["mode"] == "mw"
        assert doc["study"]["opes_steer_lambda"] > 0.0
        assert "ligand_theta" in doc["study"]["fes"]["dump_cvs"]
```

- [ ] **Step 2: Run — expect FAIL** (files missing).

- [ ] **Step 3: Copy the current PG YAMLs to the `*_multicv.yaml` names.** Add only:

```yaml
  params:
    # ... existing composite knobs ...
    aux_cvs:
    - ligand_theta
    - ligand_phi
    - ligand_contacts
    aux_barrier: 3.0
    aux_sigma:
    - 0.08
    - 0.25
    - 0.10
```

Header comment: do not resume `pg_split_v1` / `pg_v1` / unsteer into this root.

Launcher: `MULTICV=1` (implies the PG YAMLs) sets

```
OUT_ROOT=outputs/mek1_opes_composite_pt_pg_multicv_v1
LOG_ROOT=logs/mek1_opes_composite_pt_pg_multicv_v1
```

and points `--yaml` at the `*_multicv.yaml` files. Default `MULTICV=0` keeps the running split pair.

- [ ] **Step 4: Run**

Run: `pixi run pytest tests/test_mek1_composite_campaign.py tests/test_composite_multicv.py tests/test_composite_oneopes_stacks.py tests/test_particle_gibbs.py -q`  
Expected: PASS.

- [ ] **Step 5: Do not launch** unless the user asks. When they do: leave `pg_split_v1` running; start MultiCV on free GPUs only, or wait until they stop the split pair. Confirm the log line lists aux CVs and `can_batch` still fires (cSMC cohort timings stay ~50–90 s, not serial).

---

## What this will and will not do

MultiCV on hot rungs is the Rizzi et al. extra: weak 1D Explore biases on θ, φ, contacts so those replicas can leave geometries that `ligand_rmsd` has already flattened. Exchange is what should raise r0 occupancy. Exact cSMC on r0 is unchanged (still no aux there).

Success signal at age-matched r50: explore r0 occupancy above the current split plateau (0.15) and/or live r0 CVs leaving 0.43–0.65 nm after a hot→cold swap, not merely `all_rung` staying ~0.85.

---

## Self-review

- Spec coverage: progressive MultiCV on all hot groups, r0 clean, composite MW preserved, batching preserved, cSMC sees `V_TOT`, deposit aux, new YAML/root, no job kills. Covered by Tasks 1–4.
- Placeholders: none. Aux indices must come from the resolved dump name list (called out in Task 2).
- Types: `aux_cvs: tuple[str, ...]`, `aux_cv_indices: tuple[int, ...]`, `auxiliary_biases: tuple[EnhancedSamplingBias, ...]` per walker slot.

"""Regression tests for second-pass audit fixes across balance, CVs, and analysis."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.mock_boltz_diffusion import GaussianPosteriorMockDiffusion
from tps_cofolding.adiabatic_mapping.drag import lower_leg
from tps_cofolding.adiabatic_mapping.exact_band import BandResult, refine_band
from tps_cofolding.adiabatic_mapping.structure_checks import bonded, chirality_volumes
from tps_cofolding.analysis.cell import REPLICA0_DUMP, read_cv_dump
from tps_cofolding.analysis.rigid_motion import screw_axis
from tps_cofolding.analysis.surfaces import weighted_quantile
from tps_cofolding.analysis.weights import pre_deposit_rows
from tps_cofolding.backends.boltz2.kernel import BoltzHeunKernel
from tps_cofolding.backends.boltz2.sampler_core import BoltzSamplerCore
from tps_cofolding.campaign.bias_stacks import apply_yaml_update_until_on_resume
from tps_cofolding.campaign.replicas import ReplicaConfig
from tps_cofolding.cvs.alignment import kabsch_rmsd_aligned_torch
from tps_cofolding.cvs.batch import _cv_batch
from tps_cofolding.cvs.builders import make_cv_function
from tps_cofolding.cvs.chignolin_hbonds import make_chignolin_hill_cv_fn
from tps_cofolding.cvs.crystal_pose import (
    XtalPoseEvaluator,
    XtalReference,
    native_live_coords,
)
from tps_cofolding.cvs.registry import make_gpu_cv_fn_from_specs
from tps_cofolding.enhanced.base import SliceCVBias
from tps_cofolding.enhanced.composite.bias import CompositeOpesBias
from tps_cofolding.enhanced.composite.expanded_ladder import TorchOPESExpandedScorePT
from tps_cofolding.enhanced.from_campaign import build_bias
from tps_cofolding.enhanced.opes.bias import TorchOPESBias
from tps_cofolding.enhanced.opes.deposit_records import append_deposit_records
from tps_cofolding.enhanced.opes.occupancy_freeze import (
    OccupancyFreezeConfig,
    apply_occupancy_freeze_if_ready,
    occupancy_from_samples,
)
from tps_cofolding.enhanced.opes.scaled_explore import ScaledExploreBias, _unwrap_opes_bias
from tps_cofolding.enhanced.replica_exchange.acceptance import attempt_replica_swap
from tps_cofolding.enhanced.restraints import (
    CompositeBias,
    HarmonicUmbrellaBias,
    OneSidedWallBias,
    WallSpec,
)
from tps_cofolding.enhanced.tempering.distribution import drift_shift_scale
from tps_cofolding.enhanced.tempering.path_weight import PathStatSums
from tps_cofolding.io.terminals import _apply_pre_deposit_journal
from tps_cofolding.reweighting.epoch_mbar import replay_journal
from tps_cofolding.tps.local_moves import (
    _pcn_replicas_cross_batched,
    _shoot_replicas_cross_batched,
    can_batch_cross_replica_shoots,
)
from tps_cofolding.tps.recording import _record_replica_sample
from tps_cofolding.tps.samples import Replica0Sample, ReplicaCVSample
from tps_cofolding.tps.shooting import PCNConfig, replica_base_draws
from tps_cofolding.tps.single_walker import tps_step
from tps_cofolding.tps.state import ReplicaState, RunProgress, RunState


def _mock_kernel(*, n_atoms: int = 8, n_real: int = 5, n_steps: int = 4) -> BoltzHeunKernel:
    diffusion = GaussianPosteriorMockDiffusion(mode_variance=2.0)
    diffusion.gamma_0 = 0.8
    mask = torch.zeros(1, n_atoms)
    mask[:, :n_real] = 1.0
    core = BoltzSamplerCore(diffusion, mask, {}, multiplicity=1, sampling_solver="af3")
    core.build_schedule(n_steps)
    core.record_tilt_direction = True
    return BoltzHeunKernel(core, n_steps=n_steps, schedule_power=0.0)


def _two_dist_cv(x: torch.Tensor) -> torch.Tensor:
    b_in = x.ndim == 3
    xb = x if b_in else x.unsqueeze(0)
    xb = xb.to(dtype=torch.float64)
    d0 = (xb[:, 0] - xb[:, 1]).norm(dim=-1)
    d1 = (xb[:, 0] - xb[:, 2]).norm(dim=-1)
    out = torch.stack([d0, d1], dim=-1)
    return out[0] if (not b_in or out.shape[0] == 1) else out


def _make_opes(*, ndim: int = 1, explore: bool = True) -> TorchOPESBias:
    return TorchOPESBias(
        ndim=ndim,
        kbt=2.5,
        barrier=20.0,
        biasfactor=8.0,
        explore=explore,
        fixed_sigma=torch.full((ndim,), 0.2, dtype=torch.float64),
        pace=1,
        compression_threshold=0.0,
        device="cpu",
        dtype=torch.float64,
    )


def _make_run_state(replicas: list[ReplicaState]) -> RunState:
    return RunState(
        replicas=replicas,
        completed_round=0,
        exchange_round=0,
        replica0_terminals=[],
        replica0_samples=[],
        all_replica_samples=[],
        progress=RunProgress(
            n_shoot=0,
            n_shoot_accepted=0,
            n_exchange=0,
            n_exchange_accepted=0,
            per_replica=[{"n_shoot": 0, "n_shoot_accepted": 0} for _ in replicas],
        ),
    )


def test_batched_local_moves_apply_and_deposit_auxiliary_biases() -> None:
    torch.manual_seed(7)
    kernel = _mock_kernel()
    p0 = kernel.generate_path(batch_size=1)
    p1 = kernel.generate_path(batch_size=1)
    main0 = _make_opes(ndim=1)
    main1 = _make_opes(ndim=1)
    aux_inner = _make_opes(ndim=1)
    aux_slice = SliceCVBias(inner=aux_inner, cv_index=1)
    umb = SliceCVBias(inner=HarmonicUmbrellaBias(center=0.0, kappa=50.0, kbt=2.5), cv_index=1)

    r0 = ReplicaState(
        config=ReplicaConfig(kbt=2.5, score_scale=1.0),
        path=p0,
        explore_bias=main0,
        auxiliary_biases=(aux_slice, umb),
        group_idx=0,
        walker_idx=0,
    )
    r1 = ReplicaState(
        config=ReplicaConfig(kbt=2.5, score_scale=0.9),
        path=p1,
        explore_bias=main1,
        auxiliary_biases=(aux_slice,),
        group_idx=1,
        walker_idx=1,
    )
    state = _make_run_state([r0, r1])
    rng = random.Random(11)
    # Round 1 consumes OPES _is_first_step; round 2 deposits into both main and auxiliary banks.
    _pcn_replicas_cross_batched(
        state, mc_step=1, kernel=kernel, cv_fn=_two_dist_cv, rng=rng,
        leading_ndim=1, pcn_config=PCNConfig(rho=0.8), deposit_bias=True,
    )
    _pcn_replicas_cross_batched(
        state, mc_step=2, kernel=kernel, cv_fn=_two_dist_cv, rng=rng,
        leading_ndim=1, pcn_config=PCNConfig(rho=0.8), deposit_bias=True,
    )
    assert aux_inner.n_kernels > 0
    assert len(umb.inner.samples) == 2

    prev_aux_kernels = aux_inner.n_kernels
    _shoot_replicas_cross_batched(
        state, mc_step=3, kernel=kernel, cv_fn=_two_dist_cv, rng=rng,
        leading_ndim=1, deposit_bias=True,
    )
    assert aux_inner.n_kernels > prev_aux_kernels


def test_batched_local_moves_mixed_biased_and_unbiased_slots_keep_cv_fresh() -> None:
    torch.manual_seed(13)
    kernel = _mock_kernel()
    p0 = kernel.generate_path(batch_size=1)
    p1 = kernel.generate_path(batch_size=1)
    bias0 = _make_opes(ndim=2)
    r0 = ReplicaState(
        config=ReplicaConfig(kbt=2.5, score_scale=1.0),
        path=p0,
        explore_bias=bias0,
        cv_committed=_two_dist_cv(p0.terminal),
    )
    # Simulate an unbiased slot holding a stale cv_committed from an earlier swap with r0.
    stale_cv = torch.tensor([999.0, 999.0], dtype=torch.float64)
    r1 = ReplicaState(
        config=ReplicaConfig(kbt=2.5, score_scale=1.0),
        path=p1,
        explore_bias=None,
        cv_committed=stale_cv.clone(),
    )
    state = _make_run_state([r0, r1])
    rng = random.Random(19)
    _pcn_replicas_cross_batched(
        state, mc_step=1, kernel=kernel, cv_fn=_two_dist_cv, rng=rng,
        leading_ndim=2, pcn_config=PCNConfig(rho=0.5), deposit_bias=True,
    )
    assert r1.cv_committed is not None
    assert not torch.allclose(r1.cv_committed, stale_cv)
    assert torch.allclose(r1.cv_committed, _two_dist_cv(r1.path.terminal))


def test_replica_base_draws_leaves_padded_ghost_atoms_unscaled_across_noise_scales() -> None:
    torch.manual_seed(23)
    kernel = _mock_kernel(n_atoms=8, n_real=5, n_steps=4)
    c_born, g_born = 1.25, 0.9
    c_hold, g_hold = 1.0, 1.0
    path = kernel.generate_path(batch_size=1, score_scale=g_born, noise_scale=c_born)
    mask = kernel.core._mask_terms(path.trajectory.device, path.trajectory.dtype)[0]
    draws = replica_base_draws(
        path,
        shift=drift_shift_scale(score_scale=g_hold, noise_scale=c_hold),
        noise_scale=c_hold,
        atom_mask=mask,
    )
    # Padded slots 5..7 must equal stored step_eps so rho=1.0 replay on holder reproduces all N slots.
    assert path.step_eps is not None
    assert torch.allclose(draws[:, :, 5:, :], path.step_eps[:, :, 5:, :], atol=1e-7)
    assert not torch.allclose(draws[0, :, :5, :], path.step_eps[0, :, :5, :], atol=1e-4)

    cand, _acc, _lr, _cv = tps_step(
        kernel,
        path,
        opes_bias=None,
        cv_fn=None,
        mc_step=1,
        pcn=True,
        pcn_config=PCNConfig(rho=1.0, augmentation="pcn"),
        score_scale=g_hold,
        noise_scale=c_hold,
        rng=random.Random(29),
    )
    assert torch.allclose(cand.trajectory, path.trajectory, atol=1e-5)


def test_composite_opes_unwrapping_occupancy_freeze_and_walls_guard() -> None:
    k0 = _make_opes(ndim=1)
    k1 = _make_opes(ndim=1)
    comp0 = CompositeOpesBias(kernel=k0, multithermal=None, cv_names=("d0",))
    comp1 = CompositeOpesBias(kernel=k1, multithermal=None, cv_names=("d0",))
    assert _unwrap_opes_bias(comp0) is k0
    assert _unwrap_opes_bias(ScaledExploreBias(comp0, bias_scale=0.5)) is k0

    cfg = OccupancyFreezeConfig(enabled=True, grid_min=0.0, grid_max=1.0, n_bins=10, r0_threshold=0.5)
    r0_samps = [Replica0Sample(mc_step=i, cv=(float(v),), explore_bias_kbt=0.0) for i, v in enumerate(np.linspace(0.0, 1.0, 20))]
    rep = occupancy_from_samples(r0_samps, None, grid_min=0.0, grid_max=1.0, n_bins=10)
    assert apply_occupancy_freeze_if_ready([comp0, comp1], completed_round=50, report=rep, config=cfg)
    assert k0.update_until == 50
    assert k1.update_until is None

    apply_yaml_update_until_on_resume([comp0, comp1], update_until=75, completed_round=50)
    assert k0.update_until == 75
    assert k1.update_until == 75

    kernel = _mock_kernel()
    r0 = ReplicaState(
        config=ReplicaConfig(kbt=2.5, score_scale=1.0),
        path=kernel.generate_path(batch_size=1),
        explore_bias=comp0,
    )
    out: list[ReplicaCVSample] = []
    _record_replica_sample(
        r0, lambda x: torch.tensor([1.0], dtype=torch.float64),
        replica_idx=0, mc_step=80, leading_ndim=1, out=out,
    )
    assert out[0].frozen_bias_kbt is not None
    assert out[0].frozen_total_bias_kbt is not None

    with pytest.raises(ValueError, match="does not support bias walls"):
        build_bias(
            ["d0"],
            engine="torch",
            method="opes_composite",
            kbt=2.5,
            pace=1,
            params={"kernel_method": "opes_explore", "barrier": 20.0, "sigma": [0.1]},
            walls=[WallSpec(cv="d0", kind="upper", at=5.0, kappa=100.0)],
        )


def test_expanded_score_pt_swap_acceptance_with_auxiliary_biases() -> None:
    bias = TorchOPESExpandedScorePT(
        kbt=2.5, score_scales=[1.0, 0.9], noise_scales=[1.0, 1.0], pace=1, observation_steps=1,
    )
    sums = PathStatSums(eps_quadratic=12.0, linear=1.5, quadratic=0.8, noise_dof=15.0)
    assert bias.evaluate_from_sums(sums) == 0.0
    bias.update_from_path_sums(sums, mc_step=1)
    assert bias.initialized

    kernel = _mock_kernel()
    umb = SliceCVBias(inner=HarmonicUmbrellaBias(center=0.0, kappa=10.0, kbt=2.5), cv_index=0)
    r0 = ReplicaState(
        config=ReplicaConfig(kbt=2.5, score_scale=1.0),
        path=kernel.generate_path(),
        explore_bias=bias,
        auxiliary_biases=(umb,),
    )
    r1 = ReplicaState(
        config=ReplicaConfig(kbt=2.5, score_scale=0.9),
        path=kernel.generate_path(),
        explore_bias=bias,
    )
    state = _make_run_state([r0, r1])
    assert can_batch_cross_replica_shoots(state, move_kind="shoot")
    ok, log_acc = attempt_replica_swap(r0, r1, explore_bias=bias, cv_fn=_two_dist_cv, rng=random.Random(3))
    assert isinstance(ok, bool) and np.isfinite(log_acc)
    from tps_cofolding.enhanced.replica_exchange.sweep import attempt_replica_swaps_batched

    swaps = list(attempt_replica_swaps_batched([r0, r1], exchange_round=0, explore_bias=bias, cv_fn=_two_dist_cv, rng=random.Random(5)))
    assert len(swaps) == 1 and np.isfinite(swaps[0][2])


def test_crystal_pose_native_live_coords_and_inference_mode_cache() -> None:
    import reproduce.prepare.crystal_refs  # noqa: F401

    ref = XtalReference(
        lig_idx=np.array([3, 4], dtype=np.int64),
        lig_ref=np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
        perms=np.array([[0, 1]], dtype=np.int64),
        site_idx=np.array([0, 1, 2], dtype=np.int64),
        site_ref=np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        prot_idx=np.array([0, 1, 2], dtype=np.int64),
        prot_ref=np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        n_live=8,
    )
    live = native_live_coords(ref)
    assert live.shape == (8, 3)
    assert np.isfinite(live[:5]).all()
    assert np.isnan(live[5:]).all()

    ev = XtalPoseEvaluator(ref, device="cpu")
    with torch.inference_mode():
        x_inf = torch.randn(2, 8, 3)
    vals = ev.cached(x_inf, ("ligand_rmsd_xtal", "lddt_pli_xtal"))
    assert vals["ligand_rmsd_xtal"].shape == (2,)
    assert torch.isfinite(vals["ligand_rmsd_xtal"]).all()


def test_cv_padding_mask_excludes_boltz_window_ghost_slots() -> None:
    # 10 residues (77 heavy atoms) padded to 96 slots with huge drifting ghost coordinates in 77..95.
    atom_keys: list[tuple[str, int, str]] = []
    ca_indices: list[int] = []
    for res in range(1, 11):
        for aname in ("N", "CA", "C", "O", "CB", "CG", "CD", "OE1"):
            if len(atom_keys) >= 77:
                break
            if aname == "CA":
                ca_indices.append(len(atom_keys))
            atom_keys.append(("A", res, aname))

    cv_fn, _names, _idx = make_chignolin_hill_cv_fn(
        atom_keys,
        cv_names=("d_asp3n_gly7o", "d_asp3n_thr8o", "rg", "end_to_end"),
        ca_indices=np.asarray(ca_indices, dtype=np.int64),
        n_atoms=96,
    )
    torch.manual_seed(31)
    coords_a = torch.randn(2, 96, 3)
    coords_b = coords_a.clone()
    coords_b[:, 77:, :] = 1.0e4  # drifting garbage in padded ghost slots 77..95
    out_a = cv_fn(coords_a)
    out_b = cv_fn(coords_b)
    assert out_a.shape == (2, 4)
    assert torch.allclose(out_a, out_b, atol=1e-12)

    # Zero-RMSD autograd safety + B > 1 batch return on builders.make_cv_function("rmsd") and masked lddt.
    ref = coords_a[0, :77].clone()
    mask96 = torch.zeros(96, dtype=torch.bool)
    mask96[:77] = True
    rmsd_fn = make_cv_function("rmsd", reference_coords=coords_a[0], atom_mask=mask96)
    lddt_fn = make_cv_function("lddt", reference_coords=ref, atom_mask=mask96)
    assert rmsd_fn(coords_b).shape == (2,)
    assert torch.allclose(rmsd_fn(coords_a), rmsd_fn(coords_b), atol=1e-6)
    assert torch.allclose(lddt_fn(coords_a[0]), lddt_fn(coords_b[0]), atol=1e-6)

    x_grad = coords_a[:1, :10].clone().double().requires_grad_(True)
    zero_rmsd = kabsch_rmsd_aligned_torch(x_grad, x_grad.detach())
    assert float(zero_rmsd.item()) == pytest.approx(0.0, abs=1e-12)
    zero_rmsd.sum().backward()
    assert x_grad.grad is not None and torch.isfinite(x_grad.grad).all()


def test_cv_batch_no_rd_aliasing_and_single_call_on_one_walker() -> None:
    # Two non-batch-aware CVs (ca_contact_count, clash_count) evaluated on R == D == 2 walkers.
    fn, _names, ndim = make_gpu_cv_fn_from_specs(["ca_contact_count", "clash_count"])
    assert ndim == 2
    x0 = torch.zeros(1, 10, 3)  # all 10 atoms coincident -> high contacts and clashes
    x1 = torch.arange(10, dtype=torch.float32).view(1, 10, 1).expand(1, 10, 3) * 20.0  # 20 A apart -> 0
    batch = torch.cat([x0, x1], dim=0)
    got = _cv_batch(fn, batch)
    assert got.shape == (2, 2)
    assert torch.allclose(got[0], fn(x0).reshape(-1))
    assert torch.allclose(got[1], torch.zeros(2, dtype=torch.float64))

    calls = [0]

    def _counted_cv(x: torch.Tensor) -> torch.Tensor:
        calls[0] += 1
        return _two_dist_cv(x)

    one = _cv_batch(_counted_cv, batch[:1])
    assert one.shape == (1, 2)
    assert calls[0] == 1


def test_deposit_record_kernel_bias_separates_walls_for_epoch_mbar_replay() -> None:
    bank = _make_opes(ndim=1)
    bank.update(torch.tensor([1.0], dtype=torch.float64), mc_step=1)
    bank.update(torch.tensor([1.0], dtype=torch.float64), mc_step=2)
    wall = OneSidedWallBias(cv_index=1, at=2.0, kappa=50.0, kind="upper", kbt=2.5)
    wrapped = CompositeBias(bank, (wall,), cv_names=("d0", "d1"), main_ndim=1)

    kernel = _mock_kernel()
    rep = ReplicaState(
        config=ReplicaConfig(kbt=2.5, score_scale=1.0),
        path=kernel.generate_path(batch_size=1),
        explore_bias=wrapped,
        cv_committed=torch.tensor([1.0, 3.0], dtype=torch.float64),  # wall active: 0.5 * 50 * 1^2 / 2.5 = 10 kBT
    )
    fresh = _make_opes(ndim=1)
    journal = []
    # Step 1 (no deposit, _is_first_step) + step 2 (deposit with active wall).
    for step in (1, 2):
        wrapped_step = CompositeBias(fresh, (wall,), cv_names=("d0", "d1"), main_ndim=1)
        rep.explore_bias = wrapped_step
        append_deposit_records(
            journal, kept=[rep], slots=[0], mc_step=step, height_scales=None, leading_ndim=1, inner=fresh,
        )
        fresh.update_batch(torch.tensor([[1.0]], dtype=torch.float64), step, walker_ids=[0])

    assert journal[0].kernel_bias_kbt == pytest.approx(-8.0)  # PLUMED OPES floor: -barrier / kbt = -20 / 2.5
    assert journal[0].explore_bias_kbt - journal[0].kernel_bias_kbt == pytest.approx(10.0)
    replay = replay_journal(journal, fresh, check=True)
    assert replay.max_abs_err_kbt < 1e-10


def test_pre_deposit_matching_tolerates_float32_ulp_drift_and_reads_single_walker_dump(tmp_path: Path) -> None:
    journal_path = tmp_path / "deposit_journal.jsonl"
    base_cv = (3.1415927, 5.2345678)
    ulp_cv = (base_cv[0] + 5.96e-8, base_cv[1] - 5.96e-8)
    swapped_cv = (base_cv[0] + 0.05, base_cv[1])
    rows_json = [
        {"mc_step": 1, "replica_idx": 0, "walker_idx": 0, "cv": list(base_cv), "explore_bias_kbt": 1.25},
        {"mc_step": 1, "replica_idx": 0, "walker_idx": 1, "cv": list(base_cv), "explore_bias_kbt": 2.50},
    ]
    journal_path.write_text("\n".join(json.dumps(r) for r in rows_json) + "\n", encoding="utf-8")

    samples = [
        ReplicaCVSample(replica_idx=0, mc_step=1, walker_idx=0, cv=ulp_cv, explore_bias_kbt=1.75),
        ReplicaCVSample(replica_idx=0, mc_step=1, walker_idx=1, cv=swapped_cv, explore_bias_kbt=3.00),
    ]
    replaced, report = pre_deposit_rows(samples, journal_path)
    assert report.n_replaced == 1 and report.n_swapped == 1
    assert replaced[0].explore_bias_kbt == pytest.approx(1.25)
    assert replaced[1].explore_bias_kbt == pytest.approx(3.00)

    r0_samples = [
        Replica0Sample(mc_step=1, walker_idx=0, cv=ulp_cv, explore_bias_kbt=1.75),
        Replica0Sample(mc_step=1, walker_idx=1, cv=swapped_cv, explore_bias_kbt=3.00),
    ]
    r0_out = _apply_pre_deposit_journal(r0_samples, journal_records=rows_json, state_path=tmp_path / "state.pt")
    assert r0_out[0].explore_bias_kbt == pytest.approx(1.25)
    assert r0_out[1].explore_bias_kbt == pytest.approx(3.00)

    # Single-walker replica0_cv_dump.json fallback via rank_000/state.pt
    gen = tmp_path / "step_000000000010"
    (gen / "rank_000").mkdir(parents=True)
    torch.save(
        {"replica0_samples": [{"mc_step": 1, "cv": [1.0, 2.0], "explore_bias_kbt": 0.5, "walker_idx": 0}]},
        gen / "rank_000" / "state.pt",
    )
    dump_file = gen / REPLICA0_DUMP
    dump_file.write_text(json.dumps({"stored_cv_names": ["d0", "d1"], "dump_cvs": ["d0", "d1"]}), encoding="utf-8")
    dump = read_cv_dump(dump_file)
    assert len(dump.rows) == 1 and dump.rows[0].cv == (1.0, 2.0)


def test_adiabatic_mapping_and_analysis_edge_guards() -> None:
    # refine_band must not overwrite a feasible point (viol <= 1) with an infeasible restored point (viol > 1).
    path = np.array([[0.0, 0.0], [1.0, 0.0]])
    x = np.array([[0.0], [1.0]])
    u = np.array([5.0, 5.0])
    lam = np.zeros((2, 2))
    s = path.copy()

    def _infeasible_point(_r, _target, _lam):
        return BandResult(
            x=np.array([9.0]), u=1.0, s=np.array([0.0, 0.0]), lam=np.zeros(2),
            viol=3.5, gmax=0.0, n_eval=1, converged=True, ref=0, outer=1,
        )

    _x2, u2, _l2, _s2, changed = refine_band(_infeasible_point, path, x, u, lam, s, max_sweeps=1)
    assert changed == [0]
    assert np.allclose(u2, [5.0, 5.0])

    # lower_leg prefers feasible converged leg over infeasible lower-energy leg.
    dt = [("leg", "i4"), ("u", "f8"), ("viol", "f8"), ("converged", "?"), ("x", "f8", (1,)), ("lam", "f8", (1,))]
    recs = np.array(
        [(0, 4.0, 0.2, True, [1.0], [0.0]), (1, 1.0, 5.0, True, [9.0], [0.0])],
        dtype=dt,
    )
    x_sel, u_sel, _lam_sel = lower_leg(recs)
    assert float(u_sel[0]) == pytest.approx(4.0) and float(x_sel[0, 0]) == pytest.approx(1.0)

    # Multi-chain residue 1 collision & Mg2+ ion coordination exclusion in structure_checks.
    atoms = [
        (1, "ALA", "N", "N"), (1, "ALA", "CA", "C"), (1, "ALA", "C", "C"), (1, "ALA", "CB", "C"),
        (1, "LIG", "MG", "MG"), (1, "LIG", "O1", "O"),
        (1, "PHE", "N", "N"), (1, "PHE", "CA", "C"), (1, "PHE", "C", "C"), (1, "PHE", "CB", "C"),
    ]
    xyz = np.array([
        [0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [2.0, 1.3, 0.0], [2.0, -0.8, 1.0],
        [10.0, 0.0, 0.0], [11.9, 0.0, 0.0],  # Mg-O at 1.90 A (< 1.95 A): coordination, NOT covalent bond
        [20.0, 0.0, 0.0], [21.4, 0.0, 0.0], [22.0, 1.3, 0.0], [22.0, -0.8, 1.0],
    ])
    vols = chirality_volumes(atoms, xyz)
    assert vols.shape == (2,)
    bmat = bonded(atoms, xyz)
    assert not bmat[4, 5]

    # weighted_quantile at q=1.0 and screw_axis at 0 / 180 deg.
    assert weighted_quantile(np.array([1.0, 2.0, 3.0]), np.array([0.3, 0.3, 0.4]), 1.0) == 3.0
    ang0, ax0, pt0 = screw_axis(np.eye(3), np.array([1.0, 0.0, 0.0]), np.zeros(3))
    assert ang0 == pytest.approx(0.0) and np.isfinite(ax0).all() and np.isfinite(pt0).all()
    r180 = np.diag([1.0, -1.0, -1.0])
    ang180, ax180, pt180 = screw_axis(r180, np.zeros(3), np.zeros(3))
    assert ang180 == pytest.approx(180.0) and np.isfinite(ax180).all() and np.isfinite(pt180).all()


def test_identity_augmentation_core_keeps_identity_frames_under_pcn_default() -> None:
    from tps_cofolding.backends.toy import build_double_well
    from tps_cofolding.tps.shoot_index import ShootIndexConfig
    from tps_cofolding.tps.single_walker import tps_step

    toy = build_double_well({"rollout": {"n_sde_steps": 12}})
    torch.manual_seed(19)
    p0 = toy.kernel.generate_path(batch_size=1)
    p1 = toy.kernel.generate_path(batch_size=1)

    # 1. Ragged independent-k batched pCN with default PCNConfig (augmentation="pcn").
    reps_indep = [
        ReplicaState(config=ReplicaConfig(kbt=2.5, score_scale=1.0), path=p0),
        ReplicaState(config=ReplicaConfig(kbt=2.5, score_scale=0.9), path=p1),
    ]
    st_indep = _make_run_state(reps_indep)
    _pcn_replicas_cross_batched(
        st_indep,
        mc_step=1,
        kernel=toy.kernel,
        cv_fn=toy.cv_fn,
        rng=random.Random(7),
        leading_ndim=2,
        shoot_index_config=ShootIndexConfig(mode="uniform", independent_shoot_index=True),
        pcn_config=PCNConfig(rho=0.8, augmentation="pcn"),
    )
    eye = torch.eye(3, dtype=p0.step_rot.dtype).view(1, 1, 3, 3).expand(12, 1, 3, 3)  # type: ignore[union-attr]
    for rep in st_indep.replicas:
        assert rep.path.step_rot is not None and rep.path.step_trans is not None
        assert torch.equal(rep.path.step_rot, eye)
        assert torch.count_nonzero(rep.path.step_trans) == 0
        assert rep.path.step_quat is None

    # 2. Shared-k batched pCN and single-walker tps_step with augmentation="pcn".
    reps_shared = [
        ReplicaState(config=ReplicaConfig(kbt=2.5, score_scale=1.0), path=p0),
        ReplicaState(config=ReplicaConfig(kbt=2.5, score_scale=0.9), path=p1),
    ]
    st_shared = _make_run_state(reps_shared)
    _pcn_replicas_cross_batched(
        st_shared,
        mc_step=1,
        kernel=toy.kernel,
        cv_fn=toy.cv_fn,
        rng=random.Random(8),
        leading_ndim=2,
        shoot_index_config=ShootIndexConfig(mode="uniform", independent_shoot_index=False),
        pcn_config=PCNConfig(rho=0.8, augmentation="pcn"),
    )
    for rep in st_shared.replicas:
        assert torch.equal(rep.path.step_rot, eye)  # type: ignore[arg-type]
        assert torch.count_nonzero(rep.path.step_trans) == 0  # type: ignore[arg-type]

    step_res = tps_step(
        toy.kernel,
        p0,
        None,
        toy.cv_fn,
        mc_step=1,
        rng=random.Random(9),
        pcn=True,
        pcn_config=PCNConfig(rho=0.8, augmentation="pcn"),
        shoot_index=3,
    )
    next_path = step_res[0]
    assert torch.equal(next_path.step_rot, eye)  # type: ignore[arg-type]
    assert torch.count_nonzero(next_path.step_trans) == 0  # type: ignore[arg-type]

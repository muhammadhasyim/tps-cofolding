"""Regression and parity tests for the unified-shooting paper rerun audit fixes and GPU/I/O speedups."""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import random
from unittest.mock import patch

import numpy as np
import pytest
import torch

from tps_cofolding.analysis.cell import read_sample_table
from tps_cofolding.api import System, TPSIntegrator, Topology
from tps_cofolding.api.simulation import Simulation
from tps_cofolding.backends.base import CofoldBackendCapability
from tps_cofolding.backends.toy import build_double_well
from tps_cofolding.cvs.contacts import clash_count, clash_count_batch
from tps_cofolding.cvs.batch import collecting_samples
from tps_cofolding.io.terminals import (
    _save_terminal_ensemble_npz,
    _save_terminal_ensemble_npz_streamed,
    write_samples_parquet,
)
from tps_cofolding.tps.ragged_shoot import _generate_suffixes_ragged, _ragged_pcn_overrides
from tps_cofolding.tps.round import advance_round
from tps_cofolding.tps.samples import Replica0Sample
from tps_cofolding.tps.shoot_index import ShootIndexConfig
from tps_cofolding.tps.shooting import AUGMENTATION_PCN, PCNConfig
from tps_cofolding.tps.single_walker import run_tps_walkers
from tps_cofolding.tps.state import ReplicaConfig, ReplicaState, RoundSettings, RunProgress, RunState


def _build_mock_kernel(n_steps: int = 8, n_atoms: int = 6):
    from tests.mock_boltz_diffusion import GaussianPosteriorMockDiffusion
    from tps_cofolding.backends.boltz2.kernel import BoltzHeunKernel
    from tps_cofolding.backends.boltz2.sampler_core import BoltzSamplerCore

    diff = GaussianPosteriorMockDiffusion(mode_variance=4.0)
    diff.gamma_0 = 0.8
    mask = torch.tensor([[1.0] * (n_atoms - 1) + [0.0]])
    core = BoltzSamplerCore(diff, mask, {}, multiplicity=1, sampling_solver="af3", record_tilt_direction=True)
    core.build_schedule(n_steps)
    core.tempering_direction = "prefix_velocity"
    return BoltzHeunKernel(core, n_steps=n_steps, schedule_power=0.0)


def test_shoot_index_config_validation_and_simulation_uniform_p_zero() -> None:
    with pytest.raises(ValueError, match="p_zero"):
        ShootIndexConfig(mode="edm", p_zero=-0.01)
    with pytest.raises(ValueError, match="p_zero"):
        ShootIndexConfig(mode="uniform", p_zero=1.5)
    with pytest.raises(ValueError, match="shoot_index_mode"):
        ShootIndexConfig(mode="invalid_mode")

    toy = build_double_well(n_steps=12)
    system = System(
        kernel=toy.kernel,
        capability=CofoldBackendCapability(name="toy_double_well", n_atoms=toy.model.n_atoms, has_explicit_hydrogens=False),
        device="cpu",
    )
    system.cv_fn, system.cv_names = toy.cv_fn, ("well", "spectator")
    # Set shoot_p_zero=1.0 under uniform mode to verify Simulation.step no longer zeroes p_zero.
    integ = TPSIntegrator(
        temperature=300.0,
        shoot_index_mode="uniform",
        shoot_p_zero=1.0,
        pcn_rho=0.5,
        seed=42,
    )
    sim = Simulation(Topology(boltz_yaml="double_well"), system, integ)
    sim.step(1)
    x0_first = sim.context._path.trajectory[0].clone()
    sim.step(1)
    x0_second = sim.context._path.trajectory[0].clone()
    assert not torch.allclose(x0_first, x0_second)


def test_multi_walker_slot_preserves_fields_indep_k_and_exact_accept_counts() -> None:
    torch.manual_seed(101)
    kernel = _build_mock_kernel(n_steps=8, n_atoms=6)
    init = kernel.generate_path(batch_size=4)
    # Strip step_quat to exercise legacy single-lift detailed-balance path.
    legacy_init = replace(init, step_quat=None)
    assert legacy_init.has_joint_tempering_stats

    class _SteepMockBias:
        num_walkers = 4
        n_kernels = 1

        def compute_acceptance_factor_batch(self, cv_old: torch.Tensor, cv_new: torch.Tensor) -> torch.Tensor:
            # Deterministically reject walkers 1 and 3, accept walkers 0 and 2.
            return torch.tensor([2.0, 0.0, 2.0, 0.0], dtype=torch.float64)

        def update_batch(self, cv_committed: torch.Tensor, mc_step: int) -> None:
            pass

    def _cv(x: torch.Tensor) -> torch.Tensor:
        return (x[:, 0] - x[:, 1]).norm(dim=-1, keepdim=True).double()

    rep = ReplicaState(
        config=ReplicaConfig(kbt=2.5, score_scale=1.0, noise_scale=1.0),
        path=legacy_init,
        explore_bias=_SteepMockBias(),  # type: ignore[arg-type]
    )
    state = RunState(
        replicas=[rep],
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
            per_replica=[{"n_shoot": 0, "n_shoot_accepted": 0}],
        ),
    )
    settings = RoundSettings(
        exchange_interval=0,
        reshuffle_prob=0.0,
        pcn_prob=1.0,
        pcn_config=PCNConfig(rho=0.7, augmentation=AUGMENTATION_PCN),
        n_walkers_per_replica=4,
        shoot_index_config=ShootIndexConfig(mode="edm", p_zero=0.1, independent_shoot_index=True),
        record_terminal_clash_count=False,
    )
    advance_round(state, 1, kernel, _cv, settings, rng=random.Random(77))

    assert state.progress.n_shoot == 4
    assert state.progress.n_shoot_accepted == 2
    out_path = state.replicas[0].path
    assert out_path.step_quat is not None
    assert out_path.has_joint_tempering_stats
    # Walkers 1 and 3 were rejected, so their terminals must equal legacy_init cleanly.
    assert torch.allclose(out_path.terminal[1], legacy_init.terminal[1])
    assert torch.allclose(out_path.terminal[3], legacy_init.terminal[3])


def test_quantile_ragged_subbatching_is_bit_identical_to_unchunked() -> None:
    torch.manual_seed(303)
    kernel = _build_mock_kernel(n_steps=10, n_atoms=6)
    n_w = 6
    replicas = [
        ReplicaState(
            config=ReplicaConfig(kbt=2.5, score_scale=1.0 - 0.03 * i, noise_scale=1.0),
            path=kernel.generate_path(batch_size=1),
        )
        for i in range(n_w)
    ]
    k_list = [7, 0, 5, 2, 8, 1]
    x_starts = [rep.path.trajectory[k] for rep, k in zip(replicas, k_list, strict=True)]
    score_scale = torch.tensor([rep.config.score_scale for rep in replicas], dtype=torch.float64)
    noise_scale = torch.ones_like(score_scale)
    cfg = PCNConfig(rho=0.8, augmentation=AUGMENTATION_PCN)

    packed_a = _ragged_pcn_overrides(
        replicas, start_steps=k_list, pcn_config=cfg, aug_mode=AUGMENTATION_PCN, rng=random.Random(909),
    )
    packed_b = _ragged_pcn_overrides(
        replicas, start_steps=k_list, pcn_config=cfg, aug_mode=AUGMENTATION_PCN, rng=random.Random(909),
    )

    from tps_cofolding.tps.ragged_shoot import _ragged_prefix_velocities

    pvels = _ragged_prefix_velocities(kernel, replicas, k_list, score_scale=score_scale, noise_scale=noise_scale)

    with patch.dict(os.environ, {"TPS_RAGGED_SUBBATCH_SIZE": "999"}):
        unchunked = _generate_suffixes_ragged(
            kernel, x_starts, k_list, end_step=10, score_scale=score_scale, noise_scale=noise_scale,
            mc_step=1, master_seed=1, packed_overrides=packed_a, prefix_velocities=pvels,
        )
    with patch.dict(os.environ, {"TPS_RAGGED_SUBBATCH_SIZE": "2"}):
        chunked = _generate_suffixes_ragged(
            kernel, x_starts, k_list, end_step=10, score_scale=score_scale, noise_scale=noise_scale,
            mc_step=1, master_seed=1, packed_overrides=packed_b, prefix_velocities=pvels,
        )

    for w in range(n_w):
        assert torch.equal(unchunked[w].trajectory, chunked[w].trajectory)
        assert torch.equal(unchunked[w].step_eps, chunked[w].step_eps)
        assert torch.equal(unchunked[w].step_rot, chunked[w].step_rot)
        assert torch.equal(unchunked[w].step_quat, chunked[w].step_quat)
        assert torch.allclose(unchunked[w].step_score_linear, chunked[w].step_score_linear, atol=0.0, rtol=0.0)


def test_boltz2_diffusion_accel_matches_upstream_atom_diffusion() -> None:
    pytest.importorskip("boltz")
    from boltz.model.modules.diffusionv2 import AtomDiffusion
    from tps_cofolding.backends.boltz2.diffusion_accel import (
        AcceleratedPreconditionedDenoiser,
        prepare_accelerated_forward_kwargs,
    )

    torch.manual_seed(515)
    n_tok = 6
    n_atoms = 32  # 1 window of 32 queries
    token_s = 16
    atom_s = 16
    atom_z = 8

    diff = AtomDiffusion(
        score_model_args={
            "token_s": token_s,
            "atom_s": atom_s,
            "atoms_per_window_queries": 32,
            "atoms_per_window_keys": 128,
            "sigma_data": 16.0,
            "dim_fourier": 16,
            "atom_encoder_depth": 2,
            "atom_encoder_heads": 2,
            "token_transformer_depth": 2,
            "token_transformer_heads": 2,
            "atom_decoder_depth": 2,
            "atom_decoder_heads": 2,
            "conditioning_transition_layers": 1,
        },
        num_sampling_steps=8,
    ).eval()

    # Build a synthetic single-window to_keys repeating 32 -> 128 keys
    def _to_keys(x: torch.Tensor) -> torch.Tensor:
        # x: [B, 32, D] -> [B, 1, 128, D]
        return x.unsqueeze(1).repeat(1, 1, 4, 1)

    a2t = torch.zeros((1, n_atoms, n_tok), dtype=torch.long)
    for m in range(28):  # 28 real atoms, 4 padded ghost atoms
        a2t[0, m, m % n_tok] = 1
    atom_pad_mask = torch.zeros((1, n_atoms), dtype=torch.float32)
    atom_pad_mask[0, :28] = 1.0
    token_pad_mask = torch.ones((1, n_tok), dtype=torch.float32)
    token_pad_mask[0, -1] = 0.0

    n_kw = {
        "s_inputs": torch.randn(1, n_tok, 2 * token_s + 129),  # Wait: check SingleConditioning input dim!
    }
    in_dim = diff.score_model.single_conditioner.norm_single.normalized_shape[0] - token_s
    n_kw = {
        "s_inputs": torch.randn(1, n_tok, in_dim),
        "s_trunk": torch.randn(1, n_tok, token_s),
        "feats": {
            "ref_pos": torch.randn(1, n_atoms, 3),
            "atom_pad_mask": atom_pad_mask,
            "token_pad_mask": token_pad_mask,
            "atom_to_token": a2t,
        },
        "diffusion_conditioning": {
            "q": torch.randn(1, n_atoms, atom_s),
            "c": torch.randn(1, n_atoms, atom_s),
            "to_keys": _to_keys,
            "atom_enc_bias": torch.randn(1, 1, 32, 128, 2 * 2),
            "atom_dec_bias": torch.randn(1, 1, 32, 128, 2 * 2),
            "token_trans_bias": torch.randn(1, n_tok, n_tok, 2 * 2),
        },
    }
    del atom_z

    b_mult = 4
    coords = torch.randn(b_mult, n_atoms, 3)
    sigma_t = torch.full((b_mult,), 4.2, dtype=torch.float32)

    with torch.no_grad():
        ref_out = diff.preconditioned_network_forward(
            coords,
            sigma_t,
            network_condition_kwargs={"multiplicity": b_mult, **n_kw},
        )
        accel_kw = prepare_accelerated_forward_kwargs(diff.score_model, n_kw)
        exact_wrap = AcceleratedPreconditionedDenoiser(diff, use_sdpa=False).eval()
        sdpa_wrap = AcceleratedPreconditionedDenoiser(diff, use_sdpa=True).eval()

        out_exact = exact_wrap(
            coords,
            sigma_t,
            network_condition_kwargs={"multiplicity": b_mult, **accel_kw},
            uniform_sigma=True,
        )
        out_sdpa = sdpa_wrap(
            coords,
            sigma_t,
            network_condition_kwargs={"multiplicity": b_mult, **accel_kw},
            uniform_sigma=True,
        )

    assert float((out_exact - ref_out).abs().max()) < 5e-6
    assert float((out_sdpa - ref_out).abs().max()) < 2e-5


def test_clash_count_batch_streamed_npz_and_sample_table_fallback(tmp_path: Path) -> None:
    torch.manual_seed(808)
    coords = torch.randn(7, 15, 3) * 1.8
    mask = torch.tensor([[1] * 12 + [0] * 3], dtype=torch.bool)
    batch_res = clash_count_batch(coords, atom_mask=mask, chunk_size=3)
    for b in range(7):
        shim = type("_S", (), {"coordinates": coords[b].numpy()})()
        expected = float(clash_count(shim, atom_mask=mask[0]).item())
        assert batch_res[b] == expected

    # Verify streamed NPZ writer produces byte-identical arrays under np.load.
    n_f = 1100
    terms = [torch.randn(1, 5, 3, dtype=torch.float32) for _ in range(n_f)]
    weights = np.linspace(0.1, 1.0, n_f, dtype=np.float64)
    weights /= weights.sum()
    sample_cvs = np.random.default_rng(1).standard_normal((n_f, 2)).astype(np.float32)
    times = np.arange(1, n_f + 1, dtype=np.float64)

    p_std = tmp_path / "std.npz"
    p_str = tmp_path / "stream.npz"
    stacked = torch.cat(terms, dim=0).numpy()
    _save_terminal_ensemble_npz(
        p_std, coords=stacked, weights=weights, sample_cvs=sample_cvs, cv_names=("a", "b"),
        reweight_method="snis", sample_times=times, partial=False, compress=False, n_eff=500.0,
    )
    _save_terminal_ensemble_npz_streamed(
        p_str, terminals=terms, weights=weights, sample_cvs=sample_cvs, cv_names=("a", "b"),
        reweight_method="snis", sample_times=times, partial=False, n_eff=500.0, chunk_frames=256,
    )
    with np.load(p_std) as z1, np.load(p_str) as z2:
        assert set(z1.files) == set(z2.files)
        for key in z1.files:
            assert np.array_equal(z1[key], z2[key]), key

    # Verify read_sample_table seamlessly reads samples.parquet when samples.csv is requested.
    samples = [
        Replica0Sample(mc_step=1, cv=(0.25, -0.5), explore_bias_kbt=1.0, walker_idx=0),
        Replica0Sample(mc_step=2, cv=(0.75, 0.5), explore_bias_kbt=2.0, walker_idx=1),
    ]
    pq_path = tmp_path / "samples.parquet"
    write_samples_parquet(pq_path, samples, ("cv_a", "cv_b"))
    got = read_sample_table(tmp_path / "samples.csv", ("mc_step", "cv_a", "cv_b"))
    assert np.allclose(got["cv_a"], [0.25, 0.75])
    assert np.allclose(got["cv_b"], [-0.5, 0.5])


def test_paper_sucos_collect_only_skips_passive_cvs_during_candidate_eval() -> None:
    calls: list[tuple[str, ...]] = []

    class _FakePaperEvaluator:
        def cached(self, coords: torch.Tensor, names: tuple[str, ...]) -> dict[str, torch.Tensor]:
            calls.append(tuple(names))
            b = 1 if coords.dim() == 2 else int(coords.shape[0])
            return {n: torch.full((b,), 0.42, dtype=torch.float64, device=coords.device) for n in names}

    from tps_cofolding.cvs.sucos.rdkit_exact.session import make_paper_sucos_cv_functions

    fns = make_paper_sucos_cv_functions(
        _FakePaperEvaluator(),  # type: ignore[arg-type]
        ["sucos_protein_pocket_qcov", "sucos_shape_pocket_qcov", "sucos_shape"],
        collect_only_names=["sucos_shape_pocket_qcov", "sucos_shape"],
    )
    x = torch.zeros(3, 10, 3)
    # Candidate shooting phase (outside collecting_samples()): passive returns NaN, active requests ONLY active CV!
    v_passive = fns["sucos_shape"](x)
    assert torch.isnan(v_passive).all()
    assert len(calls) == 0
    v_active = fns["sucos_protein_pocket_qcov"](x)
    assert torch.allclose(v_active, torch.full((3,), 0.42, dtype=torch.float64))
    assert calls == [("sucos_protein_pocket_qcov",)]

    # Collection phase: evaluates full requested tuple once.
    calls.clear()
    with collecting_samples():
        v_p2 = fns["sucos_shape"](x)
        assert torch.allclose(v_p2, torch.full((3,), 0.42, dtype=torch.float64))
    assert calls == [("sucos_shape_pocket_qcov", "sucos_protein_pocket_qcov", "sucos_shape")]


def test_unified_shooting_stationary_boltzmann_ks() -> None:
    """Detailed-balance check: unified pCN (x0 + SE(3) + independent k) samples exact tilted pi_0 * exp(-beta V)."""
    from tps_cofolding.enhanced.opes.bias import TorchOPESBias

    torch.manual_seed(2026)
    n_steps = 5
    n_atoms = 4
    kernel = _build_mock_kernel(n_steps=n_steps, n_atoms=n_atoms)
    kbt = 1.0

    def _dist_cv(terminals: torch.Tensor) -> torch.Tensor:
        if terminals.dim() == 2:
            return torch.linalg.vector_norm(terminals[0] - terminals[1]).double().unsqueeze(0)
        return torch.linalg.vector_norm(terminals[:, 0] - terminals[:, 1], dim=-1).double()

    # Exact i.i.d. reference draws from pi_0.
    ref_cvs_list = []
    for _ in range(8):
        p_ref = kernel.generate_path(batch_size=1024)
        ref_cvs_list.append(_dist_cv(p_ref.terminal))
    ref_s = torch.cat(ref_cvs_list, dim=0)
    unbiased_mean = float(ref_s.mean().item())
    unbiased_std = float(ref_s.std().item())

    # Build a static (frozen) TorchOPESBias repulsive barrier (~2 kBT, explore=False) centered near
    # unbiased_mean - 0.4*std so importance-weighted reference ESS > 8,000 and target shifts cleanly.
    static_opes = TorchOPESBias(
        ndim=1,
        kbt=kbt,
        barrier=2.2,
        biasfactor=3.0,
        fixed_sigma=torch.tensor([0.6 * unbiased_std], dtype=torch.float64),
        explore=False,
        pace=1,
        device="cpu",
    )
    center_repel = unbiased_mean - 0.4 * unbiased_std
    for step_i, offset in enumerate((-0.25, 0.0, 0.25), start=1):
        static_opes.update(torch.tensor([center_repel + offset * unbiased_std], dtype=torch.float64), mc_step=step_i)
    static_opes.update_until = 0  # Freeze strictly so V(s) is time-independent during MCMC!

    ref_v = static_opes.evaluate_batch(ref_s.unsqueeze(-1)).reshape(-1)
    ref_w = torch.exp(-(ref_v - ref_v.min()) / kbt)
    ref_w = ref_w / ref_w.sum()
    ref_ess = float(1.0 / (ref_w * ref_w).sum().item())
    assert ref_ess > 2000.0
    order_ref = torch.argsort(ref_s)
    ref_s_sorted = ref_s[order_ref]
    ref_cdf_sorted = torch.cumsum(ref_w[order_ref], dim=0)
    tilted_mean = float((ref_s * ref_w).sum().item())
    assert abs(tilted_mean - unbiased_mean) > 0.12 * unbiased_std

    # Run unified-shooting MCMC chain (zero reshuffles, p_zero=0.25, independent_shoot_index=True, augmentation='pcn').
    n_walkers = 16
    init_path = kernel.generate_path(batch_size=n_walkers)
    shoot_cfg = ShootIndexConfig(mode="edm", p_zero=0.25, independent_shoot_index=True)
    pcn_cfg = PCNConfig(rho=0.55, augmentation=AUGMENTATION_PCN, refresh_initial_at_zero=True)
    rng = random.Random(777)
    cur_path, _, _ = run_tps_walkers(
        kernel,
        n_walkers=n_walkers,
        init_path=init_path,
        n_rounds=80,
        opes_bias=static_opes,
        cv_fn=_dist_cv,
        reshuffle_prob=0.0,
        pcn_prob=1.0,
        pcn_config=pcn_cfg,
        shoot_index_config=shoot_cfg,
        mc_step_start=10,
        rng=rng,
    )
    mcmc_samples = []
    x0_initial_norm = float(cur_path.trajectory[0].norm().item())
    x0_changed = False
    n_kernels_before = static_opes.n_kernels
    for r in range(200):
        cur_path, _, _ = run_tps_walkers(
            kernel,
            n_walkers=n_walkers,
            init_path=cur_path,
            n_rounds=2,
            opes_bias=static_opes,
            cv_fn=_dist_cv,
            reshuffle_prob=0.0,
            pcn_prob=1.0,
            pcn_config=pcn_cfg,
            shoot_index_config=shoot_cfg,
            mc_step_start=100 + 2 * r,
            rng=rng,
        )
        mcmc_samples.append(_dist_cv(cur_path.terminal))
        if abs(float(cur_path.trajectory[0].norm().item()) - x0_initial_norm) > 1e-4:
            x0_changed = True

    assert static_opes.n_kernels == n_kernels_before
    assert x0_changed, "Expected k=0 p_zero=0.25 moves to refresh x_0"
    emp_s = torch.cat(mcmc_samples, dim=0).sort().values
    idx = torch.searchsorted(ref_s_sorted, emp_s).clamp(max=len(ref_s_sorted) - 1)
    target_cdf_at_emp = ref_cdf_sorted[idx]
    emp_cdf = torch.arange(1, len(emp_s) + 1, dtype=torch.float64) / float(len(emp_s))
    ks_dist = float((emp_cdf - target_cdf_at_emp).abs().max().item())
    assert ks_dist < 0.045, (
        f"KS discrepancy {ks_dist:.4f} exceeds stationary Boltzmann tolerance "
        f"(emp_mean={emp_s.mean():.3f}, target_mean={tilted_mean:.3f})"
    )


def test_async_checkpoint_save_resume_invariance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Async checkpointing (TPS_ASYNC_CHECKPOINT=1) matches sync run and preserves exact mid-run resume."""
    import copy
    import shutil
    import yaml

    from tests.golden import harness
    from tps_cofolding.campaign.driver import run_study

    def _campaign_dict() -> dict:
        c = harness.campaign("composite_metad")
        c["study"].update(
            shoot_p_zero=0.2,
            independent_shoot_index=True,
            pcn={"rho": 0.7, "full_seed": False, "augmentation": "pcn"},
            checkpoint={
                "enabled": True,
                "interval_rounds": 3,
                "keep_last": 3,
                "resume": "never",
                "terminal_export": True,
                "exact": True,
            },
        )
        return c

    def _exec(c: dict, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        ypath = out_dir.parent / f"{out_dir.name}.campaign.yaml"
        ypath.write_text(yaml.safe_dump(c, sort_keys=True), encoding="utf-8")
        run_study(
            copy.deepcopy(c),
            kernel=harness.build_kernel(c),
            cv_fn=harness.cv_fn,
            n_rounds=6,
            output_dir=out_dir,
            device="cpu",
            yaml_path=ypath,
            n_sde_steps=harness.N_STEPS,
            integrator="af3",
            n_walkers=1,
            seed=harness.SEED,
        )

    # 1. Synchronous 6-round reference run.
    monkeypatch.setenv("TPS_ASYNC_CHECKPOINT", "0")
    out_sync = tmp_path / "sync_6"
    _exec(_campaign_dict(), out_sync)

    # 2. Asynchronous 6-round uninterrupted run (saves round 3 on background thread while rounds 4-6 run).
    monkeypatch.setenv("TPS_ASYNC_CHECKPOINT", "1")
    out_async = tmp_path / "async_6"
    _exec(_campaign_dict(), out_async)

    with np.load(out_sync / "tps_terminal_ensemble.npz") as zs, np.load(out_async / "tps_terminal_ensemble.npz") as za:
        np.testing.assert_allclose(zs["coords"], za["coords"], atol=0.0, rtol=0.0)
        np.testing.assert_allclose(zs["sample_cvs"], za["sample_cvs"], atol=0.0, rtol=0.0)
        np.testing.assert_allclose(zs["weights"], za["weights"], atol=1e-12, rtol=1e-12)

    # 3. Resume from the async round-3 checkpoint generation into a separate copy and run to round 6.
    out_resumed = tmp_path / "resumed_6"
    out_resumed.mkdir(parents=True)
    ck_resumed = out_resumed / "checkpoints"
    ck_resumed.mkdir()
    round3_gens = sorted((out_async / "checkpoints").glob("step_000000000003-*"))
    assert len(round3_gens) == 1
    shutil.copytree(round3_gens[0], ck_resumed / round3_gens[0].name)
    (ck_resumed / "LATEST").write_text(round3_gens[0].name, encoding="utf-8")
    if (round3_gens[0] / "occupancy.json").is_file():
        shutil.copy2(round3_gens[0] / "occupancy.json", out_resumed / "occupancy.json")

    cfg_resume = _campaign_dict()
    cfg_resume["study"]["checkpoint"]["resume"] = "auto"
    _exec(cfg_resume, out_resumed)

    with np.load(out_sync / "tps_terminal_ensemble.npz") as zs, np.load(out_resumed / "tps_terminal_ensemble.npz") as zr:
        np.testing.assert_allclose(zs["coords"], zr["coords"], atol=0.0, rtol=0.0)
        np.testing.assert_allclose(zs["sample_cvs"], zr["sample_cvs"], atol=0.0, rtol=0.0)
        np.testing.assert_allclose(zs["weights"], zr["weights"], atol=1e-12, rtol=1e-12)


def test_passive_collect_only_nan_dump_cvs_do_not_reject_shooting_moves(tmp_path: Path) -> None:
    """Passive collect_only dump CVs return NaN outside collecting_samples() and must not force 0% acceptance."""
    import copy
    import json
    import yaml

    from tests.golden import harness
    from tps_cofolding.campaign.driver import run_study
    from tps_cofolding.cvs.batch import collecting
    from tps_cofolding.enhanced.base import SliceCVBias
    from tps_cofolding.enhanced.opes.bias import TorchOPESBias
    from tps_cofolding.enhanced.restraints import CompositeBias, OneSidedWallBias
    from tps_cofolding.enhanced.unwrap import active_cv_column_indices, active_cv_finite_mask

    base = TorchOPESBias(
        ndim=2,
        kbt=2.5,
        barrier=10.0,
        biasfactor=5.0,
        fixed_sigma=torch.tensor([0.1, 0.2], dtype=torch.float64),
        explore=False,
        pace=1,
    )
    comp_wall = CompositeBias(
        main=base,
        walls=[OneSidedWallBias(cv_index=4, at=2.0, kappa=10.0, kind="upper", kbt=2.5)],
        cv_names=("a", "b", "c", "d", "e", "f"),
        main_ndim=2,
    )
    aux_slice = SliceCVBias(
        inner=TorchOPESBias(ndim=1, kbt=2.5, barrier=5.0, biasfactor=3.0, fixed_sigma=0.1, pace=1),
        cv_index=3,
    )
    assert active_cv_column_indices(6, leading_ndim=2, biases=[comp_wall], auxiliary_biases=[aux_slice]) == [0, 1, 3, 4]

    row_ok = torch.tensor(
        [[0.5, 1.2, float("nan"), 0.3, 1.5, float("nan")]],
        dtype=torch.float64,
    )
    assert bool(active_cv_finite_mask(row_ok, leading_ndim=2, biases=[comp_wall], auxiliary_biases=[aux_slice]).item())

    row_bad_wall = row_ok.clone()
    row_bad_wall[0, 4] = float("nan")
    assert not bool(
        active_cv_finite_mask(row_bad_wall, leading_ndim=2, biases=[comp_wall], auxiliary_biases=[aux_slice]).item()
    )

    row_bad_lead = row_ok.clone()
    row_bad_lead[0, 1] = float("inf")
    assert not bool(
        active_cv_finite_mask(row_bad_lead, leading_ndim=2, biases=[comp_wall], auxiliary_biases=[aux_slice]).item()
    )

    # End-to-end campaign check: append a collect_only dump column returning NaN during shooting and 42.0 at collection.
    c = harness.campaign("composite_metad")
    c["study"]["fes"]["dump_cvs"] = list(c["study"]["fes"].get("dump_cvs", ["d01", "d02"])) + ["amaro_energy"]
    c["study"]["fes"]["dump_grid_min"] = [-2.5, -3.0, 0.0]
    c["study"]["fes"]["dump_grid_max"] = [2.5, 3.0, 100.0]
    c["study"]["fes"]["dump_n_bins"] = [32, 24, 10]
    c["study"]["fes"]["dump_sigma"] = [0.1, 0.15, 1.0]
    c["study"].update(
        shoot_p_zero=0.2,
        independent_shoot_index=True,
        pcn={"rho": 0.7, "full_seed": False, "augmentation": "pcn"},
    )

    def _cv_with_passive_nan(coords: torch.Tensor) -> torch.Tensor:
        base_cv = harness.cv_fn(coords)
        if base_cv.ndim == 1:
            extra = torch.tensor([42.0 if collecting() else float("nan")], dtype=base_cv.dtype, device=base_cv.device)
            return torch.cat([base_cv, extra], dim=0)
        val = 42.0 if collecting() else float("nan")
        extra = torch.full((base_cv.shape[0], 1), val, dtype=base_cv.dtype, device=base_cv.device)
        return torch.cat([base_cv, extra], dim=1)

    out_dir = tmp_path / "rnp_like_passive_nan"
    out_dir.mkdir(parents=True, exist_ok=True)
    ypath = tmp_path / "rnp_like.campaign.yaml"
    ypath.write_text(yaml.safe_dump(c, sort_keys=True), encoding="utf-8")
    run_study(
        copy.deepcopy(c),
        kernel=harness.build_kernel(c),
        cv_fn=_cv_with_passive_nan,
        n_rounds=5,
        output_dir=out_dir,
        device="cpu",
        yaml_path=ypath,
        n_sde_steps=harness.N_STEPS,
        integrator="af3",
        n_walkers=1,
        seed=harness.SEED,
    )
    summary = json.loads((out_dir / "oneopes_summary.json").read_text(encoding="utf-8"))
    assert int(summary["progress"]["n_shoot_accepted"]) > 0
    with np.load(out_dir / "tps_terminal_ensemble.npz") as z:
        assert np.allclose(z["sample_cvs"][:, 2], 42.0)



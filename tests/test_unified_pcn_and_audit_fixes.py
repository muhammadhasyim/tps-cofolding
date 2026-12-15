"""Tests for the unified Gaussian pCN shooting move and public-repo audit fixes."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.mock_boltz_diffusion import GaussianPosteriorMockDiffusion, ShrinkingMockDiffusion
from tests.test_pcn_mu0_invariance import _ks_standard_normal
from tps_cofolding.api import System, Topology, TorchOPESPotential, TPSIntegrator
from tps_cofolding.api.reporters import StateDataReporter
from tps_cofolding.api.simulation import Simulation
from tps_cofolding.backends.base import CofoldBackendCapability
from tps_cofolding.backends.boltz2.kernel import BoltzHeunKernel
from tps_cofolding.backends.boltz2.sampler_core import BoltzSamplerCore
from tps_cofolding.backends.toy import build_double_well
from tps_cofolding.campaign.compatibility import _build_compatibility_spec
from tps_cofolding.campaign.replicas import ReplicaConfig, ReplicaExchangeConfig
from tps_cofolding.cvs.contacts import coordination_number_from_coords
from tps_cofolding.diffusion.augmentation import (
    haar_rotations,
    matrix_to_quaternion,
    quaternion_gaussian_to_matrix,
    sample_quat_gaussian_from_rotation,
    sample_se3_augmentation,
    sample_se3_augmentation_with_quat,
)
from tps_cofolding.diffusion.row_rng import fill_standard_normal, row_rng_chunk_context, row_rng_context
from tps_cofolding.diffusion.segment import af3_prefix_velocity, af3_segment_ragged
from tps_cofolding.enhanced.opes.bias import TorchOPESBias
from tps_cofolding.enhanced.opes.deposit_records import DepositRecord, append_deposit_records
from tps_cofolding.enhanced.opes.live_heights import compute_deposit_height_scales
from tps_cofolding.enhanced.opes.scaled_explore import ScaledExploreBias
from tps_cofolding.enhanced.replica_exchange.acceptance import attempt_replica_swap
from tps_cofolding.enhanced.restraints import CompositeBias, HarmonicUmbrellaBias, OneSidedWallBias
from tps_cofolding.enhanced.unwrap import evaluate_bias_kbt, evaluate_bias_kbt_batch
from tps_cofolding.io.checkpoint.compatibility import CheckpointError, CompatibilitySpec
from tps_cofolding.io.checkpoint.payload import _path_from_payload, _path_payload_from_replica_path
from tps_cofolding.io.terminals import (
    TERMINAL_ENSEMBLE_FILENAME,
    export_terminals,
    export_terminals_from_state,
)
from tps_cofolding.tps.local_moves import (
    _live_pcn_config,
    _pcn_replicas_cross_batched,
    _shoot_replicas_cross_batched,
)
from tps_cofolding.tps.replay import af3_replay_for_path
from tps_cofolding.tps.samples import Replica0Sample
from tps_cofolding.tps.shoot_index import _sample_shoot_index, parse_shoot_index_config
from tps_cofolding.tps.shooting import (
    AUGMENTATION_PCN,
    PCNConfig,
    PCNRhoController,
    pcn_config_from_dict,
    pcn_refresh_se3_step,
    pcn_refresh_step_with_rotation,
)
from tps_cofolding.tps.single_walker import run_tps_walkers, tps_step
from tps_cofolding.tps.splicing import batched_suffix_for_replica
from tps_cofolding.tps.state import OneOPESProgress, OneOPESRunState, ReplicaState


def _af3_kernel(diffusion=None, *, n_steps: int = 5, n_atoms: int = 4, alignment: bool = False) -> BoltzHeunKernel:
    diffusion = diffusion or ShrinkingMockDiffusion()
    diffusion.alignment_reverse_diff = alignment
    mask = torch.ones(1, n_atoms)
    core = BoltzSamplerCore(diffusion, mask, {}, multiplicity=1, sampling_solver="af3", record_tilt_direction=True)
    core.build_schedule(n_steps)
    return BoltzHeunKernel(core, n_steps=n_steps, schedule_power=0.0)


def test_matrix_to_quaternion_roundtrip_haar_and_pi_rotations() -> None:
    torch.manual_seed(7)
    r_haar = haar_rotations(256, dtype=torch.float64)
    r_edge = torch.stack(
        [
            torch.eye(3, dtype=torch.float64),
            torch.diag(torch.tensor([1.0, -1.0, -1.0], dtype=torch.float64)),
            torch.diag(torch.tensor([-1.0, 1.0, -1.0], dtype=torch.float64)),
            torch.diag(torch.tensor([-1.0, -1.0, 1.0], dtype=torch.float64)),
        ],
        dim=0,
    )
    rot = torch.cat([r_haar, r_edge], dim=0)
    quat = matrix_to_quaternion(rot)
    assert torch.allclose(
        torch.linalg.vector_norm(quat, dim=-1),
        torch.ones(rot.shape[0], dtype=torch.float64),
        atol=1e-12,
    )
    rot_rec = quaternion_gaussian_to_matrix(quat)
    torch.testing.assert_close(rot_rec, rot, rtol=1e-10, atol=1e-10)


def test_sample_se3_augmentation_with_quat_matches_rng_stream() -> None:
    torch.manual_seed(17)
    r_a, t_a = sample_se3_augmentation(8, device=torch.device("cpu"), dtype=torch.float32)
    next_a = torch.randn(4)

    torch.manual_seed(17)
    r_b, t_b, q_b = sample_se3_augmentation_with_quat(8, device=torch.device("cpu"), dtype=torch.float32)
    next_b = torch.randn(4)

    assert torch.equal(r_a, r_b)
    assert torch.equal(t_a, t_b)
    assert torch.equal(next_a, next_b)
    torch.testing.assert_close(quaternion_gaussian_to_matrix(q_b), r_b, atol=1e-6, rtol=1e-6)


def test_sample_quat_gaussian_from_rotation_is_exact_conditional_standard_normal() -> None:
    torch.manual_seed(19)
    rot = haar_rotations(3000, dtype=torch.float64)
    g = sample_quat_gaussian_from_rotation(rot, rng=random.Random(23))
    rot_rec = quaternion_gaussian_to_matrix(g)
    torch.testing.assert_close(rot_rec, rot, rtol=1e-10, atol=1e-10)
    assert _ks_standard_normal(g) < 0.03


def test_pcn_refresh_se3_step_endpoints_and_stationarity() -> None:
    torch.manual_seed(31)
    rng = random.Random(37)
    g = torch.randn(1, 4, dtype=torch.float64)
    rot = quaternion_gaussian_to_matrix(g)
    trans = torch.randn(1, 1, 3, dtype=torch.float64)

    r1, t1, g1 = pcn_refresh_se3_step(rot, trans, rho=1.0, quat=g, rng=rng)
    assert torch.equal(r1, rot)
    assert torch.equal(t1, trans)
    assert torch.equal(g1, g)

    r0, t0, g0 = pcn_refresh_se3_step(rot, trans, rho=0.0, quat=g, rng=rng)
    assert not torch.allclose(r0, rot)
    assert not torch.allclose(t0, trans)
    assert not torch.allclose(g0, g)

    gs, ts, traces = [], [], []
    r_cur, t_cur, g_cur = rot, trans, g
    for _ in range(1200):
        r_cur, t_cur, g_cur = pcn_refresh_se3_step(r_cur, t_cur, rho=0.7, quat=g_cur, rng=rng)
        gs.append(g_cur)
        ts.append(t_cur)
        traces.append(float(torch.diagonal(r_cur[0]).sum()))
    assert _ks_standard_normal(torch.cat(gs, dim=0)) < 0.04
    assert _ks_standard_normal(torch.cat(ts, dim=0)) < 0.04
    assert abs(sum(traces) / len(traces)) < 0.15


def test_corotated_noise_stays_aligned_in_body_frame_and_preserves_gaussian_law() -> None:
    torch.manual_seed(41)
    rng = random.Random(43)
    q = 0.5
    rho = 0.98
    g = torch.randn(1, 4, dtype=torch.float64)
    rot = quaternion_gaussian_to_matrix(g)
    trans = torch.randn(1, 1, 3, dtype=torch.float64)
    eps = math.sqrt(q) * torch.randn(1, 64, 3, dtype=torch.float64)

    r_new, _t_new, _g_new = pcn_refresh_se3_step(rot, trans, rho=rho, quat=g, rng=rng)
    eps_corot = pcn_refresh_step_with_rotation(eps, rho=rho, q=q, rot_old=rot, rot_new=r_new, rng=rng)

    body_old = torch.matmul(eps, rot.transpose(-1, -2))
    body_new = torch.matmul(eps_corot, r_new.transpose(-1, -2))
    rel_diff = float(torch.linalg.vector_norm(body_new - body_old) / torch.linalg.vector_norm(body_old))
    assert rel_diff < 0.35

    samples = []
    r_c, t_c, g_c, eps_c = rot, trans, g, eps
    for _ in range(300):
        r_n, t_n, g_n = pcn_refresh_se3_step(r_c, t_c, rho=0.6, quat=g_c, rng=rng)
        eps_n = pcn_refresh_step_with_rotation(eps_c, rho=0.6, q=q, rot_old=r_c, rot_new=r_n, rng=rng)
        samples.append(eps_n / math.sqrt(q))
        r_c, t_c, g_c, eps_c = r_n, t_n, g_n, eps_n
    assert _ks_standard_normal(torch.cat(samples, dim=0)) < 0.03


def test_unified_pcn_move_refreshes_x0_se3_and_noise_together_and_is_identity_at_rho1() -> None:
    torch.manual_seed(53)
    kernel = _af3_kernel(n_steps=5)
    path = kernel.generate_path(batch_size=1)
    assert path.step_quat is not None
    assert path.step_quat.shape == (5, 1, 4)

    # Option B default PCNConfig uses augmentation == "pcn".
    assert PCNConfig().augmentation == AUGMENTATION_PCN
    assert PCNConfig().should_refresh_initial_at_zero is True

    same, acc1, _, _ = tps_step(
        kernel,
        path,
        None,
        None,
        shoot_index=0,
        pcn=True,
        pcn_config=PCNConfig(rho=1.0),
        rng=random.Random(1),
    )
    assert acc1 is True
    assert torch.equal(same.trajectory, path.trajectory)
    assert torch.equal(same.step_rot, path.step_rot)
    assert torch.equal(same.step_trans, path.step_trans)
    assert same.step_quat is not None and torch.equal(same.step_quat, path.step_quat)
    assert torch.equal(same.step_eps, path.step_eps)

    moved, acc2, _, _ = tps_step(
        kernel,
        path,
        None,
        None,
        shoot_index=0,
        pcn=True,
        pcn_config=PCNConfig(rho=0.7),
        rng=random.Random(2),
    )
    assert acc2 is True
    assert not torch.allclose(moved.trajectory[0], path.trajectory[0])
    assert not torch.allclose(moved.step_rot, path.step_rot)
    assert not torch.allclose(moved.step_trans, path.step_trans)
    assert moved.step_quat is not None and not torch.allclose(moved.step_quat, path.step_quat)
    assert not torch.allclose(moved.step_eps, path.step_eps)

    suff, acc3, _, _ = tps_step(
        kernel,
        path,
        None,
        None,
        shoot_index=2,
        pcn=True,
        pcn_config=PCNConfig(rho=0.7),
        rng=random.Random(3),
    )
    assert acc3 is True
    assert torch.equal(suff.trajectory[:3], path.trajectory[:3])
    assert torch.equal(suff.step_rot[:2], path.step_rot[:2])
    assert torch.equal(suff.step_trans[:2], path.step_trans[:2])
    assert suff.step_quat is not None and torch.equal(suff.step_quat[:2], path.step_quat[:2])
    assert not torch.allclose(suff.step_rot[2:], path.step_rot[2:])
    assert not torch.allclose(suff.step_trans[2:], path.step_trans[2:])
    assert not torch.allclose(suff.step_quat[2:], path.step_quat[2:])


def test_unified_pcn_samples_unconditional_biased_target_for_non_equivariant_denoiser() -> None:
    class _TranslationSensitiveDenoiser(GaussianPosteriorMockDiffusion):
        def __call__(self, x: torch.Tensor, sigma: torch.Tensor, **_kw) -> torch.Tensor:
            base = super().__call__(x, sigma)
            shift = 0.25 * x.mean(dim=1, keepdim=True)
            return base + shift

    class _LinearBias:
        def __init__(self, alpha: float) -> None:
            self.alpha = alpha

        def compute_acceptance_factor(self, cv_old, cv_new) -> torch.Tensor:
            v_old = self.alpha * cv_old.reshape(-1)[0]
            v_new = self.alpha * cv_new.reshape(-1)[0]
            return torch.exp(-(v_new - v_old))

        def update(self, *_args, **_kwargs) -> None:
            pass

    def _cv(terminal: torch.Tensor) -> torch.Tensor:
        return terminal[:, 0, 0].reshape(1).double()

    kernel = _af3_kernel(_TranslationSensitiveDenoiser(mode_variance=25.0), n_steps=4, n_atoms=3)
    alpha = 0.08
    bias = _LinearBias(alpha)

    torch.manual_seed(101)
    iid = kernel.generate_path(batch_size=4000)
    s_iid = iid.terminal[:, 0, 0].double()
    w = torch.exp(-alpha * s_iid)
    exact_mean = float((w * s_iid).sum() / w.sum())

    torch.manual_seed(102)
    rng = random.Random(103)
    path = kernel.generate_path(batch_size=1)
    cfg = PCNConfig(rho=0.5, augmentation=AUGMENTATION_PCN, refresh_initial_at_zero=True)
    draws = []
    for step in range(450):
        path, _, _, _ = tps_step(
            kernel,
            path,
            bias,
            _cv,
            shoot_index=0,
            pcn=True,
            pcn_config=cfg,
            rng=rng,
            deposit_bias=False,
        )
        if step >= 100:
            draws.append(float(_cv(path.terminal).item()))
    chain_mean = sum(draws) / len(draws)
    assert chain_mean == pytest.approx(exact_mean, abs=1.5)
    assert not torch.allclose(path.trajectory[0], iid.trajectory[0, :1])


def test_pcn_config_yaml_parsing_and_live_controller_preserve_fields() -> None:
    # Option B default in pcn_config_from_dict is augmentation="pcn".
    default_cfg = pcn_config_from_dict({"rho": 0.8})
    assert default_cfg is not None
    assert default_cfg.augmentation == AUGMENTATION_PCN

    cfg = pcn_config_from_dict(
        {"rho": 0.75, "augmentation": "pcn", "noise_frame": "stored", "refresh_initial_at_zero": False},
    )
    assert cfg is not None
    assert cfg.augmentation == AUGMENTATION_PCN
    assert cfg.noise_frame == "stored"
    assert cfg.refresh_initial_at_zero is False

    kernel = _af3_kernel(n_steps=4)
    path = kernel.generate_path(batch_size=1)
    rep = ReplicaState(config=ReplicaConfig(kbt=2.5), path=path, group_idx=0, walker_idx=0)
    ctrl = PCNRhoController(rho=0.65, enabled=True)
    state = OneOPESRunState(
        replicas=[rep],
        completed_round=0,
        exchange_round=0,
        replica0_terminals=[],
        replica0_samples=[],
        all_replica_samples=[],
        progress=OneOPESProgress(0, 0, 0, 0, per_replica=[{"n_shoot": 0, "n_shoot_accepted": 0}]),
        pcn_rho_controller=ctrl,
    )
    live = _live_pcn_config(state, cfg)
    assert live.rho == pytest.approx(0.65)
    assert live.augmentation == AUGMENTATION_PCN
    assert live.refresh_initial_at_zero is False
    assert live.noise_frame == "stored"

    # Bug B9c: PCNRhoController.load_state_dict without 'theta' derives _theta from loaded rho.
    restored_ctrl = PCNRhoController(rho=0.8, enabled=True)
    restored_ctrl.load_state_dict({"rho": 0.5, "step": 10, "enabled": True})
    assert restored_ctrl.delta == pytest.approx(1.0 - 0.5**2, rel=1e-7)


def test_checkpoint_roundtrip_step_quat_and_legacy_checkpoint_lift() -> None:
    torch.manual_seed(61)
    kernel = _af3_kernel(n_steps=4)
    path = kernel.generate_path(batch_size=1)
    assert path.step_quat is not None

    payload = _path_payload_from_replica_path(path)
    assert "step_quat" in payload
    restored = _path_from_payload(payload)
    assert restored.step_quat is not None
    assert torch.equal(restored.step_quat, path.step_quat)

    del payload["step_quat"]
    legacy = _path_from_payload(payload)
    assert legacy.step_quat is None
    moved, acc, _, _ = tps_step(
        kernel,
        legacy,
        None,
        None,
        shoot_index=0,
        pcn=True,
        pcn_config=PCNConfig(rho=0.7, augmentation=AUGMENTATION_PCN),
        rng=random.Random(7),
    )
    assert acc is True
    assert moved.step_quat is not None
    assert moved.step_quat.shape == (4, 1, 4)

    from tests.test_af3_checkpoint_fingerprint import _af3_spec

    spec_pcn = _af3_spec(pcn_augmentation="pcn")
    assert spec_pcn.canonical_dict()["pcn_augmentation"] == "pcn"
    spec_keep = _af3_spec(pcn_augmentation="keep")
    with pytest.raises(CheckpointError, match="study.pcn.augmentation"):
        spec_pcn.validate_against(spec_keep)


@pytest.mark.parametrize("shoot_k", [0, 1])
def test_direct_detailed_balance_flux_antisymmetry_under_biased_non_equivariant_af3(shoot_k: int) -> None:
    class _NonEquivariantDenoiser(GaussianPosteriorMockDiffusion):
        def __call__(self, x: torch.Tensor, sigma: torch.Tensor, **_kw) -> torch.Tensor:
            base = super().__call__(x, sigma)
            aniso = torch.tensor([0.3, -0.15, 0.2], device=x.device, dtype=x.dtype)
            return base + 0.15 * x.mean(dim=1, keepdim=True) + aniso * x

    class _QuadraticBias:
        def compute_acceptance_factor(self, cv_old, cv_new) -> torch.Tensor:
            v_old = 0.04 * (cv_old.reshape(-1)[0] - 2.0) ** 2
            v_new = 0.04 * (cv_new.reshape(-1)[0] - 2.0) ** 2
            return torch.exp(-(v_new - v_old))

        def update(self, *_args, **_kwargs) -> None:
            pass

    def _cv(terminal: torch.Tensor) -> torch.Tensor:
        return terminal[:, 0, 0].reshape(1).double()

    def _observables(p) -> tuple[float, float, float, float]:
        x0_s = float(p.trajectory[0, 0, 0, 0])
        r0_tr = float(torch.diagonal(p.step_rot[0, 0]).sum())
        t0_x = float(p.step_trans[0, 0, 0, 0])
        xL_s = float(p.terminal[0, 0, 0])
        return x0_s, r0_tr, t0_x, xL_s

    kernel = _af3_kernel(_NonEquivariantDenoiser(mode_variance=16.0), n_steps=3, n_atoms=3)
    bias = _QuadraticBias()
    cfg = PCNConfig(rho=0.65, augmentation=AUGMENTATION_PCN, refresh_initial_at_zero=True)

    torch.manual_seed(301)
    n_pool = 6000
    pool = kernel.generate_path(batch_size=n_pool)
    s_pool = pool.terminal[:, 0, 0].double()
    log_w = -0.04 * (s_pool - 2.0) ** 2
    probs = torch.softmax(log_w, dim=0)
    chosen = torch.multinomial(probs, 1500, replacement=True)

    rng = random.Random(307)
    flux_x0_xL: list[float] = []
    flux_r0_xL: list[float] = []
    flux_t0_xL: list[float] = []
    diff_xL: list[float] = []
    for idx in chosen.tolist():
        p0 = batched_suffix_for_replica(pool, idx)
        p1, _, _, _ = tps_step(
            kernel, p0, bias, _cv, shoot_index=shoot_k, pcn=True, pcn_config=cfg, rng=rng, deposit_bias=False,
        )
        x0_a, r0_a, t0_a, xL_a = _observables(p0)
        x0_b, r0_b, t0_b, xL_b = _observables(p1)
        flux_x0_xL.append(x0_a * xL_b - x0_b * xL_a)
        flux_r0_xL.append(r0_a * xL_b - r0_b * xL_a)
        flux_t0_xL.append(t0_a * xL_b - t0_b * xL_a)
        diff_xL.append(xL_b - xL_a)

    for name, vals in (
        ("flux_x0_xL", flux_x0_xL),
        ("flux_r0_xL", flux_r0_xL),
        ("flux_t0_xL", flux_t0_xL),
        ("diff_xL", diff_xL),
    ):
        t_vals = torch.tensor(vals, dtype=torch.float64)
        mean = float(t_vals.mean())
        se = float(t_vals.std(unbiased=True) / math.sqrt(len(vals)))
        assert abs(mean) <= max(3.5 * se, 1e-9), f"shoot_k={shoot_k} {name}: mean={mean:.4f}, se={se:.4f}"


@pytest.mark.parametrize("direction", ["prefix_velocity", "pre_noise_score"])
@pytest.mark.parametrize("holder", [(0.8, 1.0), (1.0 / (1.15**2), 1.15)])
def test_swapped_path_on_tempered_rung_preserves_detailed_balance_under_augmentation_pcn(
    direction: str, holder: tuple[float, float],
) -> None:
    diffusion = GaussianPosteriorMockDiffusion(mode_variance=36.0)
    diffusion.gamma_0 = 0.8
    kernel = _af3_kernel(diffusion, n_steps=4, n_atoms=3)
    kernel.core.tempering_direction = direction
    gamma_h, c_h = holder

    torch.manual_seed(401)
    ref = kernel.generate_path(batch_size=3000, score_scale=gamma_h, noise_scale=c_h)
    ref_m2 = float(ref.terminal.double().pow(2).mean())

    torch.manual_seed(402)
    n_pool = 4000
    base_pool = kernel.generate_path(batch_size=n_pool, score_scale=1.0, noise_scale=1.0)
    log_ratios = torch.tensor(
        [
            -batched_suffix_for_replica(base_pool, i).joint_tempering_log_weight(
                score_scale=gamma_h, noise_scale=c_h,
            )
            for i in range(n_pool)
        ],
        dtype=torch.float64,
    )
    probs = torch.softmax(log_ratios, dim=0)
    chosen = torch.multinomial(probs, 400, replacement=True)

    rng = random.Random(409)
    cfg = PCNConfig(rho=0.7, augmentation=AUGMENTATION_PCN)
    finals = []
    for idx in chosen.tolist():
        p = batched_suffix_for_replica(base_pool, idx)
        for k_step in (1, 0, 2):
            p, acc, _, _ = tps_step(
                kernel,
                p,
                None,
                None,
                shoot_index=k_step,
                pcn=True,
                pcn_config=cfg,
                rng=rng,
                score_scale=gamma_h,
                noise_scale=c_h,
            )
            assert acc is True
        finals.append(p.terminal.double())
    chain_m2 = float(torch.cat(finals, dim=0).pow(2).mean())
    assert chain_m2 == pytest.approx(ref_m2, rel=0.10)


def test_bfloat16_corotated_se3_pcn_preserves_orthogonality_and_variance() -> None:
    torch.manual_seed(501)
    rng = random.Random(503)
    g = torch.randn(4, 4, dtype=torch.bfloat16)
    rot = quaternion_gaussian_to_matrix(g.float()).to(torch.bfloat16)
    trans = torch.randn(4, 1, 3, dtype=torch.bfloat16)
    q = 0.5
    eps = (math.sqrt(q) * torch.randn(4, 32, 3)).to(torch.bfloat16)

    for _ in range(400):
        r_new, t_new, g_new = pcn_refresh_se3_step(rot, trans, rho=0.85, quat=g, rng=rng)
        eps = pcn_refresh_step_with_rotation(eps, rho=0.85, q=q, rot_old=rot, rot_new=r_new, rng=rng)
        rot, trans, g = r_new, t_new, g_new

    eye = torch.eye(3, dtype=torch.float32).unsqueeze(0).expand(4, 3, 3)
    orth_err = float((torch.matmul(rot.float().transpose(-1, -2), rot.float()) - eye).abs().max())
    assert orth_err < 2e-2
    var_est = float(eps.float().var(unbiased=True))
    assert var_est == pytest.approx(q, rel=0.25)


def test_shoot_p_zero_defaults_and_plain_shoot_rho0_consistency() -> None:
    # Option B campaign defaults: shoot_p_zero=0.02 under edm, independent_shoot_index=True.
    default_edm = parse_shoot_index_config({"shoot_index_mode": "edm"})
    assert default_edm.p_zero == pytest.approx(0.02)
    assert default_edm.independent_shoot_index is True

    default_uniform = parse_shoot_index_config({"shoot_index_mode": "uniform"})
    assert default_uniform.p_zero == 0.0
    assert default_uniform.independent_shoot_index is True

    cfg = parse_shoot_index_config({"shoot_index_mode": "edm", "shoot_p_zero": 0.1})
    assert cfg.p_zero == pytest.approx(0.1)
    sigmas = torch.tensor([2560.0, 1500.0, 500.0, 50.0, 5.0, 0.5, 0.0])
    rng = random.Random(601)
    draws = [_sample_shoot_index(6, rng, sigmas=sigmas, config=cfg) for _ in range(2000)]
    p0_obs = sum(k == 0 for k in draws) / len(draws)
    assert p0_obs == pytest.approx(0.1, abs=0.025)

    torch.manual_seed(607)
    kernel = _af3_kernel(n_steps=4)
    path = kernel.generate_path(batch_size=1)
    cand, acc, _, _ = tps_step(
        kernel,
        path,
        None,
        None,
        shoot_index=0,
        pcn=False,
        pcn_config=PCNConfig(rho=0.8, augmentation=AUGMENTATION_PCN),
        rng=random.Random(613),
    )
    assert acc is True
    assert not torch.allclose(cand.trajectory[0], path.trajectory[0])
    assert not torch.allclose(cand.step_rot, path.step_rot)
    assert cand.step_quat is not None and not torch.allclose(cand.step_quat, path.step_quat)


def test_af3_segment_ragged_matches_individual_suffixes_exact_nfe_and_inference_mode() -> None:
    diffusion = GaussianPosteriorMockDiffusion(mode_variance=25.0)
    diffusion.gamma_0 = 0.8
    kernel = _af3_kernel(diffusion, n_steps=6, n_atoms=4)
    kernel.core.tempering_direction = "prefix_velocity"
    torch.manual_seed(701)
    score_scales = torch.tensor([1.0, 0.9, 0.8, 0.85], dtype=torch.float32)
    noise_scales = torch.tensor([1.0, 1.0, 1.0, 1.1], dtype=torch.float32)
    paths = [
        batched_suffix_for_replica(
            kernel.generate_path(
                batch_size=1,
                score_scale=float(score_scales[i]),
                noise_scale=float(noise_scales[i]),
            ),
            0,
        )
        for i in range(4)
    ]
    start_steps = [0, 2, 4, 1]
    x_starts = [paths[i].trajectory[k] for i, k in enumerate(start_steps)]
    eps_overrides = [
        [paths[i].step_eps[m] for m in range(k, 6)] for i, k in enumerate(start_steps)
    ]
    aug_overrides = [
        [(paths[i].step_rot[m], paths[i].step_trans[m], paths[i].step_quat[m]) for m in range(k, 6)]
        for i, k in enumerate(start_steps)
    ]
    prefix_vels = [
        None
        if k == 0
        else af3_replay_for_path(
            kernel,
            paths[i],
            k,
            score_scale=float(score_scales[i]),
            noise_scale=float(noise_scales[i]),
            keep_augmentation=False,
        ).get("prefix_velocity")
        for i, k in enumerate(start_steps)
    ]

    core = kernel.core
    orig_call = core._call_denoiser
    walker_steps = [0]
    seen_inference: list[bool] = []

    def _counting_denoiser(x: torch.Tensor, sigma: float, *, batch_size: int) -> torch.Tensor:
        walker_steps[0] += int(batch_size)
        seen_inference.append(bool(torch.is_inference_mode_enabled()) and not bool(torch.is_grad_enabled()))
        return orig_call(x, sigma, batch_size=batch_size)

    core._call_denoiser = _counting_denoiser  # type: ignore[method-assign]
    try:
        ragged = af3_segment_ragged(
            core,
            x_starts,
            start_steps,
            end_step=6,
            noise_scale=noise_scales,
            score_scale=score_scales,
            eps_overrides=eps_overrides,
            aug_overrides=aug_overrides,
            prefix_velocities=prefix_vels,
            batch_cap=2,
        )
        # Bug B9b: af3_prefix_velocity also runs under inference_mode.
        _ = af3_prefix_velocity(core, paths[0], 2)
    finally:
        core._call_denoiser = orig_call  # type: ignore[method-assign]

    assert walker_steps[0] >= sum(6 - k for k in start_steps)
    assert seen_inference and all(seen_inference)

    for i, k in enumerate(start_steps):
        scale = float(paths[i].trajectory.abs().max())
        torch.testing.assert_close(ragged[i].trajectory, paths[i].trajectory[k:], atol=2e-5 * scale, rtol=1e-5)
        assert torch.equal(ragged[i].step_rot, paths[i].step_rot[k:])
        assert ragged[i].step_quat is not None and torch.equal(ragged[i].step_quat, paths[i].step_quat[k:])


def test_independent_shoot_index_in_replica_exchange_preserves_every_rung_law() -> None:
    s_cfg = parse_shoot_index_config(
        {"shoot_index_mode": "edm", "shoot_p_zero": 0.1, "independent_shoot_index": True},
    )
    diffusion = GaussianPosteriorMockDiffusion(mode_variance=36.0)
    diffusion.gamma_0 = 0.8
    kernel = _af3_kernel(diffusion, n_steps=6, n_atoms=3)
    kernel.core.tempering_direction = "prefix_velocity"

    rungs = [ReplicaConfig(kbt=2.5, score_scale=1.0), ReplicaConfig(kbt=2.5, score_scale=0.85)]
    n_w = 120
    torch.manual_seed(801)
    ref_m2 = [
        float(kernel.generate_path(batch_size=3000, score_scale=rc.score_scale).terminal.double().pow(2).mean())
        for rc in rungs
    ]
    torch.manual_seed(802)
    replicas: list[ReplicaState] = []
    init_x0s: list[torch.Tensor] = []
    for g_idx, rc in enumerate(rungs):
        batch = kernel.generate_path(batch_size=n_w, score_scale=rc.score_scale)
        for w in range(n_w):
            p = batched_suffix_for_replica(batch, w)
            replicas.append(ReplicaState(config=rc, path=p, group_idx=g_idx, walker_idx=w))
            init_x0s.append(p.trajectory[0].clone())
    state = OneOPESRunState(
        replicas=replicas,
        completed_round=0,
        exchange_round=0,
        replica0_terminals=[],
        replica0_samples=[],
        all_replica_samples=[],
        progress=OneOPESProgress(0, 0, 0, 0, per_replica=[{"n_shoot": 0, "n_shoot_accepted": 0} for _ in replicas]),
    )
    rng = random.Random(809)
    cfg = PCNConfig(rho=0.7, augmentation=AUGMENTATION_PCN)

    def _cv(x: torch.Tensor) -> torch.Tensor:
        return x.reshape(x.shape[0], -1)[:, :2].double()

    sums = [0.0, 0.0]
    for sweep in range(18):
        _pcn_replicas_cross_batched(
            state,
            mc_step=sweep + 1,
            kernel=kernel,
            cv_fn=_cv,
            rng=rng,
            leading_ndim=2,
            shoot_index_config=s_cfg,
            pcn_config=cfg,
            deposit_bias=False,
        )
        for w in range(n_w):
            attempt_replica_swap(
                replicas[w], replicas[n_w + w], explore_bias=None, cv_fn=_cv, rng=rng,
            )
        if sweep >= 6:
            for g_idx in range(2):
                term = torch.cat([replicas[g_idx * n_w + w].path.terminal.double() for w in range(n_w)], dim=0)
                sums[g_idx] += float(term.pow(2).mean())

    x0_changed = sum(
        not torch.allclose(replicas[i].path.trajectory[0], init_x0s[i]) for i in range(len(replicas))
    )
    assert x0_changed > 0.5 * len(replicas)

    for g_idx in range(2):
        ratio = (sums[g_idx] / 12.0) / ref_m2[g_idx]
        assert ratio == pytest.approx(1.0, abs=0.10)

    # Plain shoot (_shoot_replicas_cross_batched) also supports independent_shoot_index=True.
    _shoot_replicas_cross_batched(
        state,
        mc_step=19,
        kernel=kernel,
        cv_fn=_cv,
        rng=rng,
        leading_ndim=2,
        shoot_index_config=s_cfg,
        pcn_config=cfg,
        deposit_bias=False,
    )


def test_compatibility_spec_independent_shoot_index_p_zero_and_multithermal_temp_max() -> None:
    from tests.test_af3_checkpoint_fingerprint import LEGACY_FINGERPRINT, _af3_spec, _legacy_spec

    assert _legacy_spec().fingerprint() == LEGACY_FINGERPRINT
    assert _legacy_spec(shoot_p_zero=0.0, independent_shoot_index=False).fingerprint() == LEGACY_FINGERPRINT

    spec_indep = _af3_spec(pcn_augmentation="pcn", shoot_p_zero=0.02, independent_shoot_index=True)
    canon = spec_indep.canonical_dict()
    assert canon["shoot_p_zero"] == pytest.approx(0.02)
    assert canon["independent_shoot_index"] is True
    restored = CompatibilitySpec.from_canonical_dict(canon)
    restored.validate_against(spec_indep)

    with pytest.raises(CheckpointError, match="study.independent_shoot_index"):
        spec_indep.validate_against(
            _af3_spec(pcn_augmentation="pcn", shoot_p_zero=0.02, independent_shoot_index=False),
        )

    # Bug B8a: _build_compatibility_spec preserves multithermal_temp_max on hot replicas.
    rc = ReplicaExchangeConfig(
        mode="mw",
        preset="score",
        bias_sharing="per_group",
        exchange_interval=1,
        replicas=(
            ReplicaConfig(kbt=2.5, score_scale=1.0),
            ReplicaConfig(kbt=2.5, score_scale=0.9, multithermal_temp_max=375.0),
        ),
    )
    built = _build_compatibility_spec(
        explore_mode="oneopes",
        replica_cfg=rc,
        bias_engine="torch",
        leading_pace=1,
        exchange_interval=1,
        n_walkers=1,
        master_seed=42,
        world_size=1,
        collect_replica0_interval=1,
        shared_explore=False,
        leading_ndim=1,
        aux_names=(),
        deterministic=True,
        shoot_p_zero=0.02,
        independent_shoot_index=True,
        pcn_augmentation="pcn",
    )
    assert built.canonical_dict()["replica_configs"][1]["multithermal_temp_max"] == pytest.approx(375.0)


def test_audit_b2_nonfinite_cv_and_terminal_rejected_unconditionally() -> None:
    opes = TorchOPESBias(ndim=1, kbt=1.0, biasfactor=10.0, device="cpu")
    # Even before any kernel is deposited, NaN/Inf cv_new returns factor 0.0.
    assert float(opes.compute_acceptance_factor(0.0, float("nan")).item()) == 0.0
    assert float(opes.compute_acceptance_factor(0.0, float("inf")).item()) == 0.0
    batch_pre = opes.compute_acceptance_factor_batch(
        torch.tensor([[0.0], [0.0]], dtype=torch.float64),
        torch.tensor([[0.5], [float("nan")]], dtype=torch.float64),
    )
    assert batch_pre.tolist() == [1.0, 0.0]

    # After depositing kernels, NaN/Inf cv_new still returns factor 0.0.
    opes.update(torch.tensor([0.0]), mc_step=1)
    opes.update(torch.tensor([0.2]), mc_step=2)
    assert opes.n_kernels >= 1
    assert float(opes.compute_acceptance_factor(0.0, float("nan")).item()) == 0.0
    batch_post = opes.compute_acceptance_factor_batch(
        torch.tensor([[0.0], [0.0]], dtype=torch.float64),
        torch.tensor([[0.1], [float("inf")]], dtype=torch.float64),
    )
    assert batch_post[0] > 0.0
    assert float(batch_post[1].item()) == 0.0

    # tps_step rejects a proposal whose cv_fn produces NaN and preserves the prior path.
    kernel = _af3_kernel(n_steps=4)
    init = kernel.generate_path(batch_size=1)
    calls = [0]

    def _poison_cv(x: torch.Tensor) -> torch.Tensor:
        calls[0] += 1
        if calls[0] == 1:
            return torch.tensor([0.0], dtype=torch.float64)
        return torch.tensor([float("nan")], dtype=torch.float64)

    res_path, accepted, log_ratio, committed = tps_step(
        kernel, init, opes, _poison_cv, shoot_index=1, pcn=True, rng=random.Random(0),
    )
    assert accepted is False
    assert log_ratio == float("-inf")
    assert torch.equal(res_path.trajectory, init.trajectory)
    assert torch.isfinite(torch.as_tensor(committed)).all()


def test_audit_b3_deterministic_row_rng_decorrelates_steps_and_is_chunk_invariant(monkeypatch) -> None:
    monkeypatch.setenv("TPS_DETERMINISTIC_ROW_RNG", "1")
    with row_rng_context(12345, 7, 0):
        z1 = torch.empty((4, 3, 3), dtype=torch.float64)
        z2 = torch.empty((4, 3, 3), dtype=torch.float64)
        fill_standard_normal(z1)
        fill_standard_normal(z2)
    assert not torch.allclose(z1, z2)

    # Chunked 2+2 rows inside one outer row_rng_context reproduces the 4-row draw bit-for-bit.
    c1a = torch.empty((2, 3, 3), dtype=torch.float64)
    c1b = torch.empty((2, 3, 3), dtype=torch.float64)
    c2a = torch.empty((2, 3, 3), dtype=torch.float64)
    c2b = torch.empty((2, 3, 3), dtype=torch.float64)
    with row_rng_context(12345, 7, 0):
        with row_rng_chunk_context(12345, 7, 0):
            fill_standard_normal(c1a)
        with row_rng_chunk_context(12345, 7, 2):
            fill_standard_normal(c1b)
        with row_rng_chunk_context(12345, 7, 0):
            fill_standard_normal(c2a)
        with row_rng_chunk_context(12345, 7, 2):
            fill_standard_normal(c2b)
    assert torch.equal(torch.cat([c1a, c1b], dim=0), z1)
    assert torch.equal(torch.cat([c2a, c2b], dim=0), z2)


def test_audit_b4_coordination_number_smooth_beyond_r0_and_batched() -> None:
    ga = torch.tensor([0])
    gb = torch.tensor([1])
    r0 = 3.5
    vals = []
    for dist in (0.5, 2.0, 3.5, 5.0, 10.0, 1000.0):
        coords = torch.tensor([[[0.0, 0.0, 0.0], [dist, 0.0, 0.0]]], dtype=torch.float32)
        c = coordination_number_from_coords(coords, ga, gb, r0=r0, nn=6, mm=12)
        assert c.shape == ()
        val = float(c.item())
        assert math.isfinite(val) and 0.0 < val <= 1.0
        vals.append(val)
    # Strictly decreasing with distance, and equals nn/mm = 0.5 at r == r0.
    assert vals == sorted(vals, reverse=True)
    assert vals[2] == pytest.approx(0.5, abs=1e-5)

    batch_coords = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [3.5, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [7.0, 0.0, 0.0]],
        ],
        dtype=torch.float32,
    )
    b_out = coordination_number_from_coords(batch_coords, ga, gb, r0=r0, nn=6, mm=12)
    assert b_out.shape == (3,)
    assert float(b_out[1].item()) == pytest.approx(0.5, abs=1e-5)
    assert float(b_out[2].item()) == pytest.approx((1.0 - 2.0**6) / (1.0 - 2.0**12), rel=1e-5)


def test_audit_b5_composite_bias_and_scaled_explore_include_unscaled_wall_energy() -> None:
    main = TorchOPESBias(ndim=1, kbt=2.0, barrier=10.0, explore=True, pace=1, device="cpu")
    main.update(torch.tensor([0.0], dtype=torch.float64), mc_step=1)
    main.update(torch.tensor([0.5], dtype=torch.float64), mc_step=2)
    wall = OneSidedWallBias(cv_index=1, at=1.0, kappa=20.0, kind="upper", kbt=2.0)
    comp = CompositeBias(main=main, walls=[wall], cv_names=("x", "w"), main_ndim=1)
    scaled = ScaledExploreBias(comp, bias_scale=3.0)

    cv = torch.tensor([0.2, 2.5], dtype=torch.float64)  # wall energy = 0.5 * 20 * 1.5^2 = 22.5
    v_main = float(main.evaluate(torch.tensor([0.2], dtype=torch.float64)).item())
    assert float(comp.evaluate(cv).item()) == pytest.approx(v_main + 22.5)
    assert float(scaled.evaluate(cv)) == pytest.approx(3.0 * v_main + 22.5)
    assert evaluate_bias_kbt(comp, cv) == pytest.approx((v_main + 22.5) / 2.0)
    assert evaluate_bias_kbt(scaled, cv) == pytest.approx((v_main + 22.5) / 2.0)
    batch_kbt = evaluate_bias_kbt_batch(comp, np.array([[0.2, 2.5], [0.2, 0.5]], dtype=np.float64))
    assert batch_kbt[0] == pytest.approx((v_main + 22.5) / 2.0)
    assert batch_kbt[1] == pytest.approx(v_main / 2.0)

    umb = HarmonicUmbrellaBias(center=0.0, kappa=10.0, kbt=2.0)
    comp_umb = CompositeBias(
        main=umb,
        walls=[OneSidedWallBias(cv_index=0, at=1.0, kappa=20.0, kind="upper", kbt=2.0)],
        cv_names=("x",),
        main_ndim=1,
    )
    assert evaluate_bias_kbt(comp_umb, torch.tensor([2.0], dtype=torch.float64)) == pytest.approx((20.0 + 10.0) / 2.0)


def test_audit_b6_openmm_api_uses_unified_pcn_and_logs_pre_deposit_reweighting(tmp_path: Path) -> None:
    toy = build_double_well(n_steps=16)
    system = System(
        kernel=toy.kernel,
        capability=CofoldBackendCapability(name="toy_double_well", n_atoms=toy.model.n_atoms, has_explicit_hydrogens=False),
        device="cpu",
    )
    system.cv_fn, system.cv_names = toy.cv_fn, ("well", "spectator")
    system.addPotential(TorchOPESPotential(cvs=("well", "spectator"), barrier=15.0, biasfactor=10.0, sigma_min=[0.05, 0.05]))
    integ = TPSIntegrator(temperature=300.0, seed=11)
    assert integ.pcn_augmentation == "pcn"
    assert integ.resolved_pcn_prob == pytest.approx(1.0)
    assert integ.shoot_index_mode == "edm"
    assert integ.shoot_p_zero == pytest.approx(0.02)

    sim = Simulation(Topology(boltz_yaml="double_well"), system, integ)
    log_file = tmp_path / "rounds.jsonl"
    sim.reporters.append(StateDataReporter(str(log_file), report_interval=1))
    sim.step(6)
    rows = [json.loads(line) for line in log_file.read_text().splitlines()]
    assert len(rows) == 6
    assert all(r["move"] == "pcn" for r in rows)
    assert all("cv" in r and len(r["cv"]) == 2 for r in rows)
    assert all("bias_kbt" in r and math.isfinite(r["bias_kbt"]) for r in rows)
    # Step 1 evaluates bias BEFORE any kernel is deposited: V_0 / kBT = -barrier / kBT.
    assert rows[0]["bias_kbt"] == pytest.approx(-15.0 / sim._kbt, rel=1e-5)


def test_audit_b7_terminal_export_patches_pre_deposit_bias_and_bias_method(tmp_path: Path) -> None:
    gen_name = "step_000000000002-abc"
    rank_dir = tmp_path / "checkpoints" / gen_name / "rank_000"
    rank_dir.mkdir(parents=True)
    (tmp_path / "checkpoints" / "LATEST").write_text(gen_name, encoding="utf-8")

    terminals = [torch.zeros(4, 3), torch.ones(4, 3)]
    # Post-deposit biases in samples are 1.5 and 2.5, while pre-deposit journal biases are 0.0 and 0.8.
    samples = [
        Replica0Sample(mc_step=1, cv=(0.5,), explore_bias_kbt=1.5, walker_idx=0),
        Replica0Sample(mc_step=2, cv=(1.2,), explore_bias_kbt=2.5, walker_idx=1),
    ]
    journal = [
        DepositRecord(
            cv=(0.5,), sigma=(0.1,), mc_step=1, replica_idx=0, walker_idx=0,
            path_eps_quadratic=None, path_score_linear=None, path_score_quadratic=None,
            path_noise_dof=None, explore_bias_kbt=0.0, bias_scale=1.0,
            score_scale=1.0, noise_scale=1.0, height_scale_live=1.0, log_path_weight=0.0,
        ),
        DepositRecord(
            cv=(1.2,), sigma=(0.1,), mc_step=2, replica_idx=0, walker_idx=1,
            path_eps_quadratic=None, path_score_linear=None, path_score_quadratic=None,
            path_noise_dof=None, explore_bias_kbt=0.8, bias_scale=1.0,
            score_scale=1.0, noise_scale=1.0, height_scale_live=1.0, log_path_weight=0.0,
        ),
    ]
    explore_bias = TorchOPESBias(ndim=1, kbt=2.5, barrier=10.0, explore=True, pace=1, device="cpu")
    kernel = _af3_kernel(n_steps=3)
    rep = ReplicaState(
        config=ReplicaConfig(kbt=2.5),
        path=kernel.generate_path(batch_size=1),
        explore_bias=explore_bias,
    )
    state = OneOPESRunState(
        replicas=[rep],
        completed_round=2,
        exchange_round=0,
        replica0_terminals=terminals,
        replica0_samples=samples,
        all_replica_samples=[],
        progress=OneOPESProgress(0, 0, 0, 0, per_replica=[{"n_shoot": 0, "n_shoot_accepted": 0}]),
        deposit_journal=journal,
    )

    out_state = tmp_path / "from_state"
    export_terminals_from_state(
        state,
        checkpoint_dir=tmp_path / "checkpoints",
        generation=gen_name,
        output_dir=out_state,
        kbt0=2.5,
        partial=False,
        compress=False,
    )
    npz_s = np.load(out_state / TERMINAL_ENSEMBLE_FILENAME)
    assert str(npz_s["bias_method"]) == "opes_explore"
    # Pre-deposit log weights are [0.0, 0.8] -> weights proportional to [1.0, exp(0.8)].
    w_expected = np.array([1.0, math.exp(0.8)], dtype=np.float32)
    w_expected /= w_expected.sum()
    np.testing.assert_allclose(npz_s["weights"], w_expected, rtol=1e-5)

    # Disk export matches state export when state.pt carries the same payload.
    from tps_cofolding.io.checkpoint.payload import pack_run_state_payload

    torch.save(pack_run_state_payload(state), rank_dir / "state.pt")
    out_disk = tmp_path / "from_disk"
    export_terminals(
        tmp_path / "checkpoints",
        output_dir=out_disk,
        kbt0=2.5,
        partial=False,
        compress=False,
    )
    npz_d = np.load(out_disk / TERMINAL_ENSEMBLE_FILENAME)
    assert str(npz_d["bias_method"]) == "opes_explore"
    np.testing.assert_allclose(npz_d["weights"], w_expected, rtol=1e-5)


def test_audit_b8b_noise_preset_tempering_params_in_live_heights_and_deposit_records() -> None:
    diffusion = GaussianPosteriorMockDiffusion(mode_variance=25.0)
    diffusion.gamma_0 = 0.8
    kernel = _af3_kernel(diffusion, n_steps=4, n_atoms=3)
    # Under preset="noise", raw score_scale stays 1.0 while tempering_params resolves gamma = 1 / c^2.
    c_hot = 1.2
    cfg0 = ReplicaConfig(kbt=2.5, score_scale=1.0, noise_scale=1.0, tempering_mode="noise")
    cfg1 = ReplicaConfig(kbt=2.5, score_scale=1.0, noise_scale=c_hot, tempering_mode="noise")
    assert cfg1.tempering_params == pytest.approx((1.0 / (c_hot**2), c_hot))

    torch.manual_seed(901)
    p0 = kernel.generate_path(batch_size=1, score_scale=1.0, noise_scale=1.0)
    p1 = kernel.generate_path(batch_size=1, score_scale=1.0 / (c_hot**2), noise_scale=c_hot)
    opes = TorchOPESBias(ndim=1, kbt=2.5, barrier=10.0, explore=True, pace=1, device="cpu")
    r0 = ReplicaState(config=cfg0, path=p0, explore_bias=opes, cv_committed=torch.tensor([0.1], dtype=torch.float64))
    r1 = ReplicaState(config=cfg1, path=p1, explore_bias=opes, cv_committed=torch.tensor([0.2], dtype=torch.float64))

    scales, branch = compute_deposit_height_scales(
        [r0, r1], deposit_weight_mode="path_weight", ladder=None, mbar_live=None, leading_ndim=1,
    )
    assert branch == "path_weight" and scales is not None
    expected_log_w1 = p1.joint_tempering_log_weight(score_scale=1.0 / (c_hot**2), noise_scale=c_hot)
    journal: list[DepositRecord] = []
    append_deposit_records(
        journal, kept=[r0, r1], slots=[0, 1], mc_step=1, height_scales=scales, leading_ndim=1, inner=opes,
    )
    assert journal[1].score_scale == pytest.approx(1.0 / (c_hot**2))
    assert journal[1].noise_scale == pytest.approx(c_hot)
    assert journal[1].log_path_weight == pytest.approx(expected_log_w1)


def test_audit_b9a_run_tps_walkers_preserves_se3_and_partial_batch_quat_lift() -> None:
    torch.manual_seed(951)
    kernel = _af3_kernel(n_steps=4, n_atoms=3)
    init = kernel.generate_path(batch_size=2)
    # Simulate a legacy path with step_rot present and step_quat=None.
    from dataclasses import replace

    legacy_init = replace(init, step_quat=None)
    opes = TorchOPESBias(ndim=1, kbt=1.0, barrier=10.0, explore=False, pace=1, device="cpu")
    opes.update(torch.tensor([0.0], dtype=torch.float64), mc_step=1)
    opes.update(torch.tensor([0.1], dtype=torch.float64), mc_step=2)

    def _cv_batch_fn(terminals: torch.Tensor) -> torch.Tensor:
        return terminals[:, 0, :1].double()

    final_path, _, stats = run_tps_walkers(
        kernel,
        n_walkers=2,
        init_path=legacy_init,
        n_rounds=4,
        opes_bias=opes,
        cv_fn=_cv_batch_fn,
        reshuffle_prob=0.0,
        pcn_prob=1.0,
        pcn_config=PCNConfig(rho=0.7, augmentation=AUGMENTATION_PCN),
        seed=953,
    )
    assert len(stats) == 4
    assert final_path.step_rot is not None
    assert final_path.step_quat is not None
    assert final_path.step_quat.shape == (4, 2, 4)
    # Every walker's stored rotation matches quaternion_gaussian_to_matrix(step_quat).
    torch.testing.assert_close(
        quaternion_gaussian_to_matrix(final_path.step_quat),
        final_path.step_rot,
        atol=1e-5,
        rtol=1e-5,
    )

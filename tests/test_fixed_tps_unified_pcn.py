"""Tests for the unified Gaussian pCN shooting move (x_0, SE(3) frames, body-frame noise)."""

from __future__ import annotations

import math
import random

import pytest
import torch

from tests.mock_boltz_diffusion import GaussianPosteriorMockDiffusion, ShrinkingMockDiffusion
from tests.test_pcn_mu0_invariance import _ks_standard_normal
from tps_cofolding.backends.af3.augmentation import (
    haar_rotations,
    matrix_to_quaternion,
    quaternion_gaussian_to_matrix,
    sample_quat_gaussian_from_rotation,
)
from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore
from tps_cofolding.evaluation.tps.boltz_heun_kernel import BoltzHeunKernel
from tps_cofolding.evaluation.tps.loop import tps_step
from tps_cofolding.evaluation.tps.oneopes_checkpoint import (
    CheckpointError,
    CompatibilitySpec,
    _path_from_payload,
    _path_payload_from_replica_path,
)
from tps_cofolding.evaluation.tps.pcn import (
    AUGMENTATION_PCN,
    PCNConfig,
    PCNRhoController,
    pcn_config_from_dict,
    pcn_refresh_se3_step,
    pcn_refresh_step_with_rotation,
)
from tps_cofolding.evaluation.tps.replica_exchange import (
    OneOPESProgress,
    OneOPESRunState,
    ReplicaState,
    _live_pcn_config,
)


def _af3_kernel(diffusion=None, *, n_steps: int = 5, n_atoms: int = 4, alignment: bool = False):
    diffusion = diffusion or ShrinkingMockDiffusion()
    diffusion.alignment_reverse_diff = alignment
    mask = torch.ones(1, n_atoms)
    core = BoltzSamplerCore(diffusion, mask, {}, multiplicity=1, sampling_solver="af3", record_tilt_direction=True)
    core.build_schedule(n_steps)
    return BoltzHeunKernel(core, n_steps=n_steps, schedule_power=0.0)


def test_matrix_to_quaternion_roundtrip_haar_and_pi_rotations() -> None:
    torch.manual_seed(7)
    R_haar = haar_rotations(256, dtype=torch.float64)
    # Include exact identity and 180-degree rotations about x, y, z axes.
    R_edge = torch.stack(
        [
            torch.eye(3, dtype=torch.float64),
            torch.diag(torch.tensor([1.0, -1.0, -1.0], dtype=torch.float64)),
            torch.diag(torch.tensor([-1.0, 1.0, -1.0], dtype=torch.float64)),
            torch.diag(torch.tensor([-1.0, -1.0, 1.0], dtype=torch.float64)),
        ],
        dim=0,
    )
    R = torch.cat([R_haar, R_edge], dim=0)
    q = matrix_to_quaternion(R)
    assert torch.allclose(torch.linalg.vector_norm(q, dim=-1), torch.ones(R.shape[0], dtype=torch.float64), atol=1e-12)
    R_rec = quaternion_gaussian_to_matrix(q)
    torch.testing.assert_close(R_rec, R, rtol=1e-10, atol=1e-10)


def test_sample_quat_gaussian_from_rotation_is_exact_conditional_standard_normal() -> None:
    torch.manual_seed(19)
    R = haar_rotations(3000, dtype=torch.float64)
    g = sample_quat_gaussian_from_rotation(R, rng=random.Random(23))
    R_rec = quaternion_gaussian_to_matrix(g)
    torch.testing.assert_close(R_rec, R, rtol=1e-10, atol=1e-10)
    assert _ks_standard_normal(g) < 0.03


def test_pcn_refresh_se3_step_endpoints_and_stationarity() -> None:
    torch.manual_seed(31)
    rng = random.Random(37)
    g = torch.randn(1, 4, dtype=torch.float64)
    R = quaternion_gaussian_to_matrix(g)
    t = torch.randn(1, 1, 3, dtype=torch.float64)

    R1, t1, g1 = pcn_refresh_se3_step(R, t, rho=1.0, quat=g, rng=rng)
    assert torch.equal(R1, R)
    assert torch.equal(t1, t)
    assert torch.equal(g1, g)

    R0, t0, g0 = pcn_refresh_se3_step(R, t, rho=0.0, quat=g, rng=rng)
    assert not torch.allclose(R0, R)
    assert not torch.allclose(t0, t)
    assert not torch.allclose(g0, g)

    # Stationary Markov chain at rho = 0.7 preserves N(0, I_4) x N(0, I_3) and Haar SO(3).
    gs, ts, traces = [], [], []
    R_cur, t_cur, g_cur = R, t, g
    for _ in range(1200):
        R_cur, t_cur, g_cur = pcn_refresh_se3_step(R_cur, t_cur, rho=0.7, quat=g_cur, rng=rng)
        gs.append(g_cur)
        ts.append(t_cur)
        traces.append(float(torch.diagonal(R_cur[0]).sum()))
    assert _ks_standard_normal(torch.cat(gs, dim=0)) < 0.04
    assert _ks_standard_normal(torch.cat(ts, dim=0)) < 0.04
    assert abs(sum(traces) / len(traces)) < 0.15


def test_corotated_noise_stays_aligned_in_body_frame_and_preserves_gaussian_law() -> None:
    torch.manual_seed(41)
    rng = random.Random(43)
    q = 0.5
    rho = 0.98
    g = torch.randn(1, 4, dtype=torch.float64)
    R = quaternion_gaussian_to_matrix(g)
    t = torch.randn(1, 1, 3, dtype=torch.float64)
    eps = math.sqrt(q) * torch.randn(1, 64, 3, dtype=torch.float64)

    R_new, _t_new, _g_new = pcn_refresh_se3_step(R, t, rho=rho, quat=g, rng=rng)
    eps_corot = pcn_refresh_step_with_rotation(eps, rho=rho, q=q, rot_old=R, rot_new=R_new, rng=rng)

    # Body-frame noise difference must stay O(sqrt(1 - rho^2)).
    body_old = torch.matmul(eps, R.transpose(-1, -2))
    body_new = torch.matmul(eps_corot, R_new.transpose(-1, -2))
    rel_diff = float(torch.linalg.vector_norm(body_new - body_old) / torch.linalg.vector_norm(body_old))
    assert rel_diff < 0.35

    # Joint chain preserves exact N(0, q I) marginal on eps.
    samples = []
    R_c, t_c, g_c, eps_c = R, t, g, eps
    for _ in range(300):
        R_n, t_n, g_n = pcn_refresh_se3_step(R_c, t_c, rho=0.6, quat=g_c, rng=rng)
        eps_n = pcn_refresh_step_with_rotation(eps_c, rho=0.6, q=q, rot_old=R_c, rot_new=R_n, rng=rng)
        samples.append(eps_n / math.sqrt(q))
        R_c, t_c, g_c, eps_c = R_n, t_n, g_n, eps_n
    assert _ks_standard_normal(torch.cat(samples, dim=0)) < 0.03


def test_unified_pcn_move_refreshes_x0_se3_and_noise_together_and_is_identity_at_rho1() -> None:
    torch.manual_seed(53)
    kernel = _af3_kernel(n_steps=5)
    path = kernel.generate_path(batch_size=1)
    assert path.step_quat is not None
    assert path.step_quat.shape == (5, 1, 4)

    # At rho = 1.0, k = 0 reproduces the entire path and all Gaussian latents identically.
    same, acc1, _, _ = tps_step(
        kernel,
        path,
        None,
        None,
        shoot_index=0,
        pcn=True,
        pcn_config=PCNConfig(rho=1.0, augmentation=AUGMENTATION_PCN),
        rng=random.Random(1),
    )
    assert acc1 is True
    assert torch.equal(same.trajectory, path.trajectory)
    assert torch.equal(same.step_rot, path.step_rot)
    assert torch.equal(same.step_trans, path.step_trans)
    assert same.step_quat is not None and torch.equal(same.step_quat, path.step_quat)
    assert torch.equal(same.step_eps, path.step_eps)

    # At rho = 0.7, k = 0 refreshes x_0, every step's (R, t, g), and every noisy step's eps.
    moved, acc2, _, _ = tps_step(
        kernel,
        path,
        None,
        None,
        shoot_index=0,
        pcn=True,
        pcn_config=PCNConfig(rho=0.7, augmentation=AUGMENTATION_PCN),
        rng=random.Random(2),
    )
    assert acc2 is True
    assert not torch.allclose(moved.trajectory[0], path.trajectory[0])
    assert not torch.allclose(moved.step_rot, path.step_rot)
    assert not torch.allclose(moved.step_trans, path.step_trans)
    assert moved.step_quat is not None and not torch.allclose(moved.step_quat, path.step_quat)
    assert not torch.allclose(moved.step_eps, path.step_eps)

    # At k = 2, prefix [0, 1] and x_0 stay untouched while suffix [2:] refreshes (R, t, g, eps).
    suff, acc3, _, _ = tps_step(
        kernel,
        path,
        None,
        None,
        shoot_index=2,
        pcn=True,
        pcn_config=PCNConfig(rho=0.7, augmentation=AUGMENTATION_PCN),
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
    """With a denoiser sensitive to rigid translations t_j, augmentation='pcn' + k=0
    samples the exact unconditional tilted distribution over (x_0, R, t, eps),
    whereas augmentation='keep' stays trapped on its initial frozen frames."""

    class _TranslationSensitiveDenoiser(GaussianPosteriorMockDiffusion):
        def __call__(self, x: torch.Tensor, sigma: torch.Tensor, **_kw) -> torch.Tensor:
            # Shifts denoised output along the x-centroid of the frame translation.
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

    # Ground truth by importance sampling independent unconditional draws.
    torch.manual_seed(101)
    iid = kernel.generate_path(batch_size=4000)
    s_iid = iid.terminal[:, 0, 0].double()
    w = torch.exp(-alpha * s_iid)
    exact_mean = float((w * s_iid).sum() / w.sum())

    # Unified pCN chain starting from an atypical shifted state mixes to exact_mean.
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
    # Confirm x_0 also mixed far away from its initial draw.
    assert not torch.allclose(path.trajectory[0], iid.trajectory[0, :1])


def test_pcn_config_yaml_parsing_and_live_controller_preserve_augmentation_pcn() -> None:
    cfg = pcn_config_from_dict({"rho": 0.75, "augmentation": "pcn", "refresh_initial_at_zero": False})
    assert cfg is not None
    assert cfg.augmentation == AUGMENTATION_PCN
    assert cfg.refresh_initial_at_zero is False

    kernel = _af3_kernel(n_steps=4)
    path = kernel.generate_path(batch_size=1)
    from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig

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
    assert live.noise_frame == cfg.noise_frame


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

    # Legacy checkpoint without step_quat loads cleanly and lifts via conditional Gaussian.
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

    # CompatibilitySpec recognizes pcn_augmentation="pcn" and rejects mismatch against "keep".
    from tests.test_af3_checkpoint_fingerprint import _af3_spec

    spec_pcn = _af3_spec(pcn_augmentation="pcn")
    assert spec_pcn.canonical_dict()["pcn_augmentation"] == "pcn"
    spec_keep = _af3_spec(pcn_augmentation="keep")
    with pytest.raises(CheckpointError, match="study.pcn.augmentation"):
        spec_pcn.validate_against(spec_keep)


@pytest.mark.parametrize("shoot_k", [0, 1])
def test_direct_detailed_balance_flux_antisymmetry_under_biased_non_equivariant_af3(shoot_k: int) -> None:
    """Directly verify detailed balance E[g(X) h(X') - h(X) g(X')] = 0 on the full
    joint state (x_0, R, t, g, eps, x_L) for a biased, non-equivariant AF3 model."""

    class _NonEquivariantDenoiser(GaussianPosteriorMockDiffusion):
        def __call__(self, x: torch.Tensor, sigma: torch.Tensor, **_kw) -> torch.Tensor:
            base = super().__call__(x, sigma)
            # Breaks both rotational and translational equivariance.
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

    # Importance-resample independent paths from exact Pi_V(Omega) \propto exp(-V(s)) mu_0(Omega).
    torch.manual_seed(301)
    n_pool = 6000
    pool = kernel.generate_path(batch_size=n_pool)
    s_pool = pool.terminal[:, 0, 0].double()
    log_w = -0.04 * (s_pool - 2.0) ** 2
    probs = torch.softmax(log_w, dim=0)
    n_trials = 1500
    chosen = torch.multinomial(probs, n_trials, replacement=True)

    from tps_cofolding.evaluation.tps.loop import batched_suffix_for_replica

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
        # Every antisymmetric flux must be consistent with zero within 3.5 standard errors.
        assert abs(mean) <= max(3.5 * se, 1e-9), f"shoot_k={shoot_k} {name}: mean={mean:.4f}, se={se:.4f}"


@pytest.mark.parametrize("direction", ["prefix_velocity", "pre_noise_score"])
@pytest.mark.parametrize("holder", [(0.8, 1.0), (1.0 / (1.15**2), 1.15)])
def test_swapped_path_on_tempered_rung_preserves_detailed_balance_under_augmentation_pcn(
    direction: str, holder: tuple[float, float],
) -> None:
    """A path born on rung (1.0, 1.0) and reweighted/swapped onto a tempered holder rung
    must stay at the holder rung's exact stationary law under augmentation='pcn'."""
    diffusion = GaussianPosteriorMockDiffusion(mode_variance=36.0)
    diffusion.gamma_0 = 0.8
    kernel = _af3_kernel(diffusion, n_steps=4, n_atoms=3)
    kernel.core.tempering_direction = direction
    gamma_h, c_h = holder

    # Reference second moment of independent draws at holder rung.
    torch.manual_seed(401)
    ref = kernel.generate_path(batch_size=3000, score_scale=gamma_h, noise_scale=c_h)
    ref_m2 = float(ref.terminal.double().pow(2).mean())

    # Draw from base rung (1.0, 1.0) and importance-resample onto holder rung via exact RN weight.
    torch.manual_seed(402)
    n_pool = 4000
    base_pool = kernel.generate_path(batch_size=n_pool, score_scale=1.0, noise_scale=1.0)
    from tps_cofolding.evaluation.tps.loop import batched_suffix_for_replica

    # TPSPath.joint_tempering_log_weight returns log(P_base / P_holder), so P_holder / P_base = exp(-logW).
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
    n_walkers = 400
    chosen = torch.multinomial(probs, n_walkers, replacement=True)

    # Apply 3 unified pCN steps at holder rung (mixing k=0 and k=1) to every swapped path.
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
    """Float32 upcasting prevents bf16 orthogonality and variance drift over 400 steps."""
    torch.manual_seed(501)
    rng = random.Random(503)
    g = torch.randn(4, 4, dtype=torch.bfloat16)
    R = quaternion_gaussian_to_matrix(g.float()).to(torch.bfloat16)
    t = torch.randn(4, 1, 3, dtype=torch.bfloat16)
    q = 0.5
    eps = (math.sqrt(q) * torch.randn(4, 32, 3)).to(torch.bfloat16)

    for _ in range(400):
        R_new, t_new, g_new = pcn_refresh_se3_step(R, t, rho=0.85, quat=g, rng=rng)
        eps = pcn_refresh_step_with_rotation(eps, rho=0.85, q=q, rot_old=R, rot_new=R_new, rng=rng)
        R, t, g = R_new, t_new, g_new

    eye = torch.eye(3, dtype=torch.float32).unsqueeze(0).expand(4, 3, 3)
    orth_err = float((torch.matmul(R.float().transpose(-1, -2), R.float()) - eye).abs().max())
    assert orth_err < 2e-2
    var_est = float(eps.float().var(unbiased=True))
    assert var_est == pytest.approx(q, rel=0.25)


def test_shoot_p_zero_and_plain_shoot_rho0_consistency() -> None:
    from tps_cofolding.evaluation.tps.loop import (
        ShootIndexConfig,
        _sample_shoot_index,
        parse_shoot_index_config,
    )

    cfg = parse_shoot_index_config({"shoot_index_mode": "edm", "shoot_p_zero": 0.1})
    assert cfg.p_zero == pytest.approx(0.1)
    sigmas = torch.tensor([2560.0, 1500.0, 500.0, 50.0, 5.0, 0.5, 0.0])
    rng = random.Random(601)
    draws = [_sample_shoot_index(6, rng, sigmas=sigmas, config=cfg) for _ in range(2000)]
    p0_obs = sum(k == 0 for k in draws) / len(draws)
    assert p0_obs == pytest.approx(0.1, abs=0.025)

    # Plain shoot (pcn=False) with augmentation='pcn' behaves as the exact rho=0 limit:
    # redraws x_0 when k=0 and redraws SE(3) frames independently.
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


def test_af3_segment_ragged_matches_individual_suffixes_and_exact_nfe() -> None:
    """Active-walker ragged batching produces bitwise-identical suffixes to per-walker
    ``generate_suffix`` calls while executing exactly ``sum(L - k_r)`` denoiser calls."""
    from tps_cofolding.backends.af3.segment import af3_segment_ragged
    from tps_cofolding.evaluation.nfe_accounting import get_nfe_counter, reset_nfe_counter
    from tps_cofolding.evaluation.tps.af3_replay import af3_replay_for_path
    from tps_cofolding.evaluation.tps.loop import batched_suffix_for_replica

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

    reset_nfe_counter()
    ragged = af3_segment_ragged(
        kernel.core,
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
    assert get_nfe_counter() == sum(6 - k for k in start_steps)

    for i, k in enumerate(start_steps):
        scale = float(paths[i].trajectory.abs().max())
        torch.testing.assert_close(ragged[i].trajectory, paths[i].trajectory[k:], atol=2e-5 * scale, rtol=1e-5)
        assert torch.equal(ragged[i].step_rot, paths[i].step_rot[k:])
        assert ragged[i].step_quat is not None and torch.equal(ragged[i].step_quat, paths[i].step_quat[k:])


def test_independent_shoot_index_in_replica_exchange_preserves_every_rung_law() -> None:
    """Multi-rung score-tempered ladder with independent per-walker ``k_r``,
    ``shoot_p_zero=0.1``, ``augmentation='pcn'``, and DEO swaps preserves each rung's law."""
    from tps_cofolding.evaluation.tps.loop import (
        ShootIndexConfig,
        batched_suffix_for_replica,
        parse_shoot_index_config,
    )
    from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig
    from tps_cofolding.evaluation.tps.replica_exchange import (
        _pcn_replicas_cross_batched,
        attempt_replica_swap,
    )

    s_cfg = parse_shoot_index_config(
        {"shoot_index_mode": "edm", "shoot_p_zero": 0.1, "independent_shoot_index": True},
    )
    assert s_cfg.independent_shoot_index is True
    assert s_cfg.p_zero == pytest.approx(0.1)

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

    # Confirm x_0 refreshed for a substantial fraction of walkers (p_zero=0.1 over 18 rounds -> ~85%).
    x0_changed = sum(
        not torch.allclose(replicas[i].path.trajectory[0], init_x0s[i]) for i in range(len(replicas))
    )
    assert x0_changed > 0.5 * len(replicas)

    for g_idx in range(2):
        ratio = (sums[g_idx] / 12.0) / ref_m2[g_idx]
        assert ratio == pytest.approx(1.0, abs=0.10)


def test_compatibility_spec_independent_shoot_index_and_p_zero() -> None:
    from tests.test_af3_checkpoint_fingerprint import LEGACY_FINGERPRINT, _af3_spec, _legacy_spec

    # Legacy fingerprint stays byte-identical when new fields are None/default.
    assert _legacy_spec().fingerprint() == LEGACY_FINGERPRINT
    assert _legacy_spec(shoot_p_zero=0.0, independent_shoot_index=False).fingerprint() == LEGACY_FINGERPRINT

    spec_indep = _af3_spec(pcn_augmentation="pcn", shoot_p_zero=0.02, independent_shoot_index=True)
    canon = spec_indep.canonical_dict()
    assert canon["shoot_p_zero"] == pytest.approx(0.02)
    assert canon["independent_shoot_index"] is True
    restored = CompatibilitySpec.from_canonical_dict(canon)
    restored.validate_against(spec_indep)

    with pytest.raises(CheckpointError, match="study.independent_shoot_index"):
        spec_indep.validate_against(_af3_spec(pcn_augmentation="pcn", shoot_p_zero=0.02, independent_shoot_index=False))


def test_af3_segment_ragged_runs_in_inference_mode() -> None:
    from tps_cofolding.backends.af3.segment import af3_segment_ragged

    diffusion = GaussianPosteriorMockDiffusion(mode_variance=25.0)
    diffusion.gamma_0 = 0.8
    kernel = _af3_kernel(diffusion, n_steps=4, n_atoms=3)
    core = kernel.core
    seen_inference: list[bool] = []
    seen_grad: list[bool] = []
    orig = core._call_denoiser

    def _recording_denoiser(x: torch.Tensor, sigma: float, *, batch_size: int) -> torch.Tensor:
        seen_inference.append(bool(torch.is_inference_mode_enabled()))
        seen_grad.append(bool(torch.is_grad_enabled()))
        return orig(x, sigma, batch_size=batch_size)

    core._call_denoiser = _recording_denoiser  # type: ignore[method-assign]
    x_starts = [core.sample_initial_noise(1) for _ in range(3)]
    af3_segment_ragged(
        core,
        x_starts,
        [0, 1, 2],
        4,
        noise_scale=torch.ones(3),
        score_scale=torch.ones(3),
    )
    assert seen_inference and all(seen_inference)
    assert seen_grad and not any(seen_grad)


def test_vectorized_expanded_acceptance_and_path_stat_sums_batch_parity() -> None:
    from tps_cofolding.evaluation.tps.loop import _path_stat_sums, batched_suffix_for_replica
    from tps_cofolding.evaluation.tps.replica_exchange import _path_stat_sums_batch
    from tps_cofolding.physics.bias.composite_kernel_expanded import CompositeOpesBias
    from tps_cofolding.physics.bias.opes_expanded_gpu import TorchOPESExpanded
    from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias

    bias = TorchOPESExpanded(
        kbt=2.49434,
        temp_min=300.0,
        temp_max=400.0,
        pace=1,
        observation_steps=3,
        device="cpu",
    )
    for step, u in enumerate([1.0, 2.5, -0.5, 4.0, 0.2]):
        bias.update(u, step + 1)
    assert bias.initialized
    u_old = torch.tensor([0.5, -1.2, 3.3, 0.0], dtype=torch.float64)
    u_new = torch.tensor([1.1, 0.4, 2.0, -0.8], dtype=torch.float64)
    batched = bias.compute_acceptance_factor_batch(u_old, u_new)
    serial = torch.stack(
        [bias.compute_acceptance_factor(float(a), float(b)) for a, b in zip(u_old, u_new, strict=True)],
    )
    assert torch.allclose(batched, serial, atol=1e-12, rtol=1e-12)

    diffusion = GaussianPosteriorMockDiffusion(mode_variance=25.0)
    diffusion.gamma_0 = 0.8
    kernel = _af3_kernel(diffusion, n_steps=4, n_atoms=3)
    torch.manual_seed(99)
    paths_old = [
        batched_suffix_for_replica(
            kernel.generate_path(batch_size=1, score_scale=0.9, noise_scale=1.0), 0,
        )
        for _ in range(5)
    ]
    paths_new = [
        batched_suffix_for_replica(
            kernel.generate_path(batch_size=1, score_scale=0.9, noise_scale=1.0), 0,
        )
        for _ in range(5)
    ]
    sums_old = _path_stat_sums_batch(paths_old)
    sums_new = _path_stat_sums_batch(paths_new)
    assert sums_old == [_path_stat_sums(p) for p in paths_old]
    assert sums_new == [_path_stat_sums(p) for p in paths_new]

    kernel_bias = TorchOPESBias(
        ndim=2,
        kbt=2.49434,
        barrier=10.0,
        fixed_sigma=torch.tensor([0.5, 0.5], dtype=torch.float64),
        pace=1,
        device="cpu",
    )
    for step in range(4):
        kernel_bias.update(torch.tensor([0.1 * step, -0.2 * step], dtype=torch.float64), step + 1)
    composite = CompositeOpesBias(
        kernel=kernel_bias,
        multithermal=bias,
        cv_names=("cv0", "cv1"),
        score_scale=0.9,
        noise_scale=1.0,
    )
    cv_old = torch.randn(5, 2, dtype=torch.float64)
    cv_new = torch.randn(5, 2, dtype=torch.float64)
    comp_batched = composite.compute_acceptance_factor_from_path_sums_batch(
        cv_old, cv_new, sums_old, sums_new,
    )
    comp_serial = torch.stack(
        [
            composite.compute_acceptance_factor(
                cv_old[i], cv_new[i], sums_old=sums_old[i], sums_new=sums_new[i],
            )
            for i in range(5)
        ],
    )
    assert torch.allclose(comp_batched, comp_serial, atol=1e-12, rtol=1e-12)

    from tps_cofolding.evaluation.tps.replica_exchange import (
        _bias_swap_log_accepts,
        _path_stat_sum_vectors_from_paths,
        _replica_accept_factors,
    )
    from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig

    e_old, l_old, q_old, d_old = _path_stat_sum_vectors_from_paths(paths_old)
    e_new, l_new, q_new, d_new = _path_stat_sum_vectors_from_paths(paths_new)
    comp_tensor = composite.compute_acceptance_factor_from_sum_tensors(
        cv_old, cv_new, e_old, l_old, q_old, d_old, e_new, l_new, q_new, d_new,
    )
    assert torch.allclose(comp_tensor, comp_serial, atol=1e-12, rtol=1e-12)

    ev_batched = composite.evaluate_batch_from_sum_tensors(cv_old, e_old, l_old, q_old, d_old)
    ev_serial = torch.tensor(
        [composite.evaluate(cv_old[i], sums=sums_old[i]) for i in range(5)],
        dtype=torch.float64,
    )
    assert torch.allclose(ev_batched, ev_serial, atol=1e-12, rtol=1e-12)

    # Multi-group per-group parity for _replica_accept_factors and _bias_swap_log_accepts.
    kernel_bias_2 = TorchOPESBias(
        ndim=2,
        kbt=2.49434,
        barrier=10.0,
        fixed_sigma=torch.tensor([0.6, 0.4], dtype=torch.float64),
        pace=1,
        device="cpu",
    )
    for step in range(4):
        kernel_bias_2.update(torch.tensor([-0.3 * step, 0.15 * step], dtype=torch.float64), step + 1)
    bias_list = [kernel_bias, kernel_bias, kernel_bias_2, kernel_bias_2]
    f_multi = _replica_accept_factors(bias_list, cv_old[:4], cv_new[:4], leading_ndim=2)
    f_ref = torch.stack(
        [bias_list[i].compute_acceptance_factor(cv_old[i], cv_new[i]) for i in range(4)],
    )
    assert torch.allclose(f_multi, f_ref, atol=1e-12, rtol=1e-12)

    comp_2 = CompositeOpesBias(
        kernel=kernel_bias_2,
        multithermal=None,
        cv_names=("cv0", "cv1"),
        score_scale=1.0,
        noise_scale=1.0,
    )
    reps = [
        ReplicaState(config=ReplicaConfig(kbt=2.49434, score_scale=1.0), path=paths_old[0], explore_bias=comp_2, group_idx=0, walker_idx=0),
        ReplicaState(config=ReplicaConfig(kbt=2.49434, score_scale=1.0), path=paths_old[1], explore_bias=comp_2, group_idx=0, walker_idx=1),
        ReplicaState(config=ReplicaConfig(kbt=2.49434, score_scale=0.9), path=paths_old[2], explore_bias=composite, group_idx=1, walker_idx=0),
        ReplicaState(config=ReplicaConfig(kbt=2.49434, score_scale=0.9), path=paths_old[3], explore_bias=composite, group_idx=1, walker_idx=1),
    ]
    def _cv2(x: torch.Tensor) -> torch.Tensor:
        return x.reshape(x.shape[0], -1)[:, :2].double()

    pairs = [(0, 2), (1, 3)]
    batched_la = _bias_swap_log_accepts(reps, pairs, explore_bias=None, cv_fn=_cv2, leading_ndim=2)
    # Compare against exact scalar formula using CompositeOpesBias.evaluate
    cvs = _cv2(torch.cat([rep.path.terminal for rep in reps], dim=0))
    ref_la = []
    for a, b in pairs:
        u_ll = reps[a].explore_bias.evaluate(cvs[a], sums=sums_old[a])  # type: ignore[union-attr]
        u_lr = reps[a].explore_bias.evaluate(cvs[b], sums=sums_old[b])  # type: ignore[union-attr]
        u_rl = reps[b].explore_bias.evaluate(cvs[a], sums=sums_old[a])  # type: ignore[union-attr]
        u_rr = reps[b].explore_bias.evaluate(cvs[b], sums=sums_old[b])  # type: ignore[union-attr]
        ref_la.append((-u_lr + u_ll - u_rl + u_rr) / 2.49434)
    assert torch.allclose(batched_la, torch.tensor(ref_la, dtype=torch.float64), atol=1e-12, rtol=1e-12)


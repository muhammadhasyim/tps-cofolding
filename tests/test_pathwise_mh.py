"""Exact pathwise MH: churn+translation K_rev, Haar cancel, hard-fail, splice."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.loop import _splice_path
from tps_cofolding.evaluation.tps.pathwise_mh import (
    BOLTZ_HEUN_INVENTORY,
    PathDensityComponents,
    assemble_pathwise_log_mh_ratio,
    churn_log_density,
    delta_log_churn_from_paths,
    delta_log_k_rev_exact,
    delta_log_translation_from_paths,
    isotropic_gaussian_log_density,
    make_exact_pathwise_log_ratio_fn,
    pathwise_mh_factor,
    require_exact_path_latents,
    toy_diffusion_log_k_rev,
    toy_diffusion_log_q_fwd,
    translation_log_density,
)


def _eye_rot(n_steps: int, batch: int = 1) -> torch.Tensor:
    eye = torch.eye(3).view(1, 1, 3, 3).expand(n_steps, batch, 3, 3).contiguous()
    return eye


def _path_with_latents(
    *,
    n_steps: int = 2,
    n_atoms: int = 2,
    eps: torch.Tensor | None = None,
    trans: torch.Tensor | None = None,
    rot: torch.Tensor | None = None,
    noise_var: float = 1.0,
) -> TPSPath:
    traj = torch.zeros(n_steps + 1, 1, n_atoms, 3)
    sig = torch.linspace(1.0, 0.1, n_steps + 1)
    if eps is None:
        eps = torch.zeros(n_steps, 1, n_atoms, 3)
    if trans is None:
        trans = torch.zeros(n_steps, 1, 1, 3)
    if rot is None:
        rot = _eye_rot(n_steps)
    var = torch.full((n_steps,), float(noise_var))
    return TPSPath(
        trajectory=traj,
        sigmas=sig,
        step_eps=eps,
        step_noise_var=var,
        step_rot=rot,
        step_trans=trans,
    )


def test_inventory_closed_for_exact_terms() -> None:
    by_term = {row["term"]: row["status"] for row in BOLTZ_HEUN_INVENTORY}
    assert by_term["churn_noise"] == "closed"
    assert by_term["se3_translation"] == "closed"
    assert by_term["se3_haar_rotation"] == "cancels"
    assert by_term["alignment_reverse_diff"] == "deterministic_F"
    assert by_term["forward_noising_R"] == "closed"


def test_assemble_matches_latex_formula() -> None:
    comp = PathDensityComponents(
        delta_u=2.0,
        delta_v=1.0,
        kbt=2.0,
        delta_log_q_fwd=0.5,
        delta_log_k_rev=-0.25,
    )
    log_r = assemble_pathwise_log_mh_ratio(comp)
    assert log_r == pytest.approx(-(2.0 + 1.0) / 2.0 + 0.5 - 0.25)
    assert pathwise_mh_factor(comp) == pytest.approx(math.exp(log_r))


def test_translation_log_density_peaks_at_zero() -> None:
    z = torch.zeros(1, 1, 3)
    n = torch.ones(1, 1, 3)
    assert translation_log_density(z) > translation_log_density(n)


def test_delta_log_translation_orientation() -> None:
    t_old = torch.zeros(1, 1, 1, 3)
    t_new = torch.ones(1, 1, 1, 3)
    old = _path_with_latents(n_steps=1, trans=t_old)
    new = _path_with_latents(n_steps=1, trans=t_new)
    dlog = delta_log_translation_from_paths(old, new, shoot_index=0)
    assert dlog > 0.0


def test_haar_cancel_rot_only_change() -> None:
    """Changing only R (Haar) must not change Δlog K_rev."""
    rot_a = _eye_rot(1)
    # A different rotation matrix (still orthonormal)
    angle = math.pi / 4
    c, s = math.cos(angle), math.sin(angle)
    rot_b = torch.tensor(
        [[[[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]]],
        dtype=torch.float32,
    )
    old = _path_with_latents(n_steps=1, rot=rot_a)
    new = _path_with_latents(n_steps=1, rot=rot_b)
    d_k = delta_log_k_rev_exact(old, new, shoot_index=0)
    # Same eps and t ⇒ only Haar differs ⇒ ratio 0
    assert d_k == pytest.approx(0.0, abs=1e-9)


def test_exact_k_rev_includes_churn_and_translation() -> None:
    eps_old = torch.zeros(1, 1, 2, 3)
    eps_new = torch.ones(1, 1, 2, 3)
    t_old = torch.zeros(1, 1, 1, 3)
    t_new = torch.ones(1, 1, 1, 3)
    old = _path_with_latents(n_steps=1, eps=eps_old, trans=t_old)
    new = _path_with_latents(n_steps=1, eps=eps_new, trans=t_new)
    d_k = delta_log_k_rev_exact(old, new, shoot_index=0)
    d_churn = delta_log_churn_from_paths(old, new, 0)
    d_trans = delta_log_translation_from_paths(old, new, 0)
    assert d_k == pytest.approx(d_churn + d_trans)
    assert d_k > 0.0


def test_require_exact_path_latents_hard_fail() -> None:
    traj = torch.zeros(2, 1, 2, 3)
    sig = torch.tensor([1.0, 0.1])
    incomplete = TPSPath(
        trajectory=traj,
        sigmas=sig,
        step_eps=torch.zeros(1, 1, 2, 3),
        step_noise_var=torch.tensor([1.0]),
    )
    with pytest.raises(ValueError, match="missing exact pathwise MH latents"):
        require_exact_path_latents(incomplete)
    fn = make_exact_pathwise_log_ratio_fn()
    with pytest.raises(ValueError, match="missing exact pathwise MH latents"):
        fn(incomplete, incomplete, 0)


def test_splice_preserves_latent_lengths() -> None:
    prefix = _path_with_latents(n_steps=3)
    # Suffix from shoot index 1: 2 steps remaining → trajectory length 3 frames
    suffix = _path_with_latents(n_steps=2)
    # Mutate suffix latents so we can detect splice
    suffix = TPSPath(
        trajectory=suffix.trajectory,
        sigmas=suffix.sigmas,
        step_eps=torch.ones_like(suffix.step_eps),
        step_noise_var=suffix.step_noise_var,
        step_rot=suffix.step_rot,
        step_trans=torch.full_like(suffix.step_trans, 2.0),
    )
    spliced = _splice_path(prefix, suffix, shoot_index=1)
    assert spliced.n_steps == 3
    assert spliced.step_eps is not None and spliced.step_eps.shape[0] == 3
    assert spliced.step_trans is not None and spliced.step_trans.shape[0] == 3
    assert spliced.step_rot is not None and spliced.step_rot.shape[0] == 3
    # First step from prefix (zeros); remaining from suffix (ones / twos)
    assert float(spliced.step_eps[0].abs().sum()) == pytest.approx(0.0)
    assert float(spliced.step_eps[1].mean()) == pytest.approx(1.0)
    assert float(spliced.step_trans[1].mean()) == pytest.approx(2.0)
    assert spliced.has_exact_path_latents


def test_churn_log_density_peaks_at_zero() -> None:
    z = torch.zeros(1, 2, 3)
    n = torch.ones(1, 2, 3)
    assert churn_log_density(z, 1.0) > churn_log_density(n, 1.0)


def test_isotropic_gaussian_normalization() -> None:
    x = torch.zeros(2, 3)
    mean = torch.zeros(2, 3)
    log_p = isotropic_gaussian_log_density(x, mean, 1.0)
    assert log_p == pytest.approx(-0.5 * 6 * math.log(2.0 * math.pi))


def test_toy_path_mh_detailed_balance_identity() -> None:
    step_var = 1.0
    x0, x1 = 0.3, -0.7
    x0_p = 0.5 * x1 + 0.2

    def log_q(x0_: float, x1_: float) -> float:
        return toy_diffusion_log_q_fwd([x0_, x1_], step_var=step_var)

    def log_k(x0_: float, x1_: float) -> float:
        return toy_diffusion_log_k_rev([x0_, x1_], [0.5 * x1_], step_var=step_var)

    d_q = log_q(x0_p, x1) - log_q(x0, x1)
    d_k = log_k(x0, x1) - log_k(x0_p, x1)
    log_r = assemble_pathwise_log_mh_ratio(
        PathDensityComponents(
            delta_u=0.0,
            delta_v=0.0,
            kbt=1.0,
            delta_log_q_fwd=d_q,
            delta_log_k_rev=d_k,
        ),
    )
    log_r_rev = assemble_pathwise_log_mh_ratio(
        PathDensityComponents(
            delta_u=0.0,
            delta_v=0.0,
            kbt=1.0,
            delta_log_q_fwd=-d_q,
            delta_log_k_rev=-d_k,
        ),
    )
    assert log_r + log_r_rev == pytest.approx(0.0)

    u = lambda z0, z1: -log_k(z0, z1) + log_q(z0, z1)
    d_u = u(x0_p, x1) - u(x0, x1)
    log_r_exact = assemble_pathwise_log_mh_ratio(
        PathDensityComponents(
            delta_u=d_u,
            delta_v=0.0,
            kbt=1.0,
            delta_log_q_fwd=d_q,
            delta_log_k_rev=d_k,
        ),
    )
    assert log_r_exact == pytest.approx(0.0, abs=1e-9)


def test_toy_path_mh_histogram_near_standard_normal() -> None:
    rng = np.random.default_rng(0)
    samples: list[float] = []
    x0 = 0.0
    for _ in range(8000):
        x0_p = float(rng.normal())
        log_r = assemble_pathwise_log_mh_ratio(
            PathDensityComponents(
                delta_u=0.5 * (x0_p * x0_p - x0 * x0),
                delta_v=0.0,
                kbt=1.0,
                delta_log_q_fwd=0.0,
                delta_log_k_rev=0.5 * (x0_p * x0_p - x0 * x0),
            ),
        )
        assert log_r == pytest.approx(0.0, abs=1e-9)
        x0 = x0_p
        samples.append(x0)
    arr = np.asarray(samples[1000:], dtype=np.float64)
    assert abs(float(arr.mean())) < 0.1
    assert 0.85 < float(arr.var()) < 1.15

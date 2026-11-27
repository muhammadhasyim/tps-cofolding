"""Parity, rescorability, and swap antisymmetry for joint ``(gamma, c)`` tempering.

The joint family subsumes the two ladders that existed before it, so the first
requirement on it is that it changes nothing for those ladders:

* ``score_tempering`` (``c = 1``) must inject the same ``(gamma - 1) d_k`` mean
  shift, bit for bit;
* ``noise_tempering_edm`` resolves to ``gamma = 1/c^2``, whose drift shift
  ``s = c^2 gamma - 1`` vanishes, so it must inject the same pure variance
  scaling ``c eta``, bit for bit.

Both are checked against reference expressions written the way the sampler used
to write them, with an explicit ``eps`` so the two sides share a noise draw.

The remaining tests cover what the joint family adds: rescoring a stored path at
an arbitrary ``(gamma, c)`` from its frozen statistics, and the antisymmetry of
the resulting cross-rung swap weight.
"""

from __future__ import annotations

import math

import pytest
import torch

from tests.mock_boltz_diffusion import ShrinkingMockDiffusion
from tps_cofolding.backends.boltz2.sampler_core import BoltzSamplerCore
from tps_cofolding.enhanced.tempering.gate import tempering_schedule_c
from tps_cofolding.backends.boltz2.kernel import BoltzHeunKernel
from tps_cofolding.tps.path import TPSPath
from tps_cofolding.campaign.replicas import ReplicaConfig
from tps_cofolding.tps.state import ReplicaState
from tps_cofolding.tps.generation import _sampler_tempering_kwargs
from tps_cofolding.enhanced.replica_exchange.acceptance import _tempering_swap_log_path
from tps_cofolding.enhanced.tempering.distribution import drift_shift_scale

_SEED = 20260812
_N_STEPS = 5
# Step 0 sits at sigma_max, where the tempering gate c(sigma) is exactly zero.
# Step 2 has both churn and a live gate, so the mean shift is observable there.
_STEP = 2


def _core(n_atoms: int = 4) -> BoltzSamplerCore:
    mock = ShrinkingMockDiffusion(device=torch.device("cpu"))
    atom_mask = torch.ones(1, n_atoms, dtype=torch.float32)
    core = BoltzSamplerCore(mock, atom_mask, {}, multiplicity=1)
    core.build_schedule(_N_STEPS)
    return core


def _fixed_eps(core: BoltzSamplerCore, x0: torch.Tensor) -> torch.Tensor:
    """A churn draw of the right variance, independent of the global RNG."""
    generator = torch.Generator(device="cpu").manual_seed(_SEED)
    noise_var = float(core.schedule[_STEP].noise_var)
    assert noise_var > 0.0, "the parity tests need a step that actually churns"
    return math.sqrt(noise_var) * torch.randn(
        x0.shape, generator=generator, dtype=x0.dtype,
    )


def _pre_noise_state(core: BoltzSamplerCore, x0: torch.Tensor) -> torch.Tensor:
    """``x`` as the sampler sees it, recovered by stepping with zero churn.

    Every tempered branch adds to this same ``x``, so recovering it exactly
    (rather than reimplementing the centering and the identity augmentation) is
    what lets the parity assertions be bitwise.
    """
    zero = torch.zeros_like(x0)
    _, _, _, _, _, _, x_noisy = core.single_forward_step_deterministic_identity(
        x0, _STEP, eps=zero,
    )
    return x_noisy


def _reference_drift_direction(core: BoltzSamplerCore, x: torch.Tensor) -> torch.Tensor:
    """``d_k = c(sigma) h_k score_k``, written out independently of the sampler."""
    sch = core.schedule[_STEP]
    sigma_tm = float(sch.sigma_tm)
    mask_3 = core.atom_mask.to(dtype=x.dtype).unsqueeze(-1)
    denoised = core._call_denoiser(x, sch.sigma_tm, batch_size=x.shape[0])
    score = ((denoised - x) / max(sigma_tm * sigma_tm, 1e-12)) * mask_3
    gate = tempering_schedule_c(
        sigma_tm,
        sigma_max=float(core.schedule[0].sigma_tm),
        sigma_min=float(core.schedule[-1].sigma_t),
        power=2.0,
    )
    return float(gate) * float(sch.noise_var) * score


# --- the two reductions, at the arithmetic level ------------------------


@pytest.mark.parametrize("gamma", [0.5, 0.8, 0.999, 1.0, 1.2, 2.0])
def test_unit_noise_scale_shift_is_exactly_the_legacy_delta(gamma: float) -> None:
    """``s = c^2 gamma - 1`` must round to ``gamma - 1`` at ``c = 1``."""
    assert drift_shift_scale(score_scale=gamma, noise_scale=1.0) == gamma - 1.0


@pytest.mark.parametrize("c", [0.8, 0.95, 1.0, 1.01, 1.05, 1.4])
def test_resolved_noise_ladder_shift_is_below_the_sampler_tolerance(c: float) -> None:
    """``gamma = 1/c^2`` must leave a shift the sampler treats as exactly zero.

    ``1/c^2`` is not exact in binary, so the guard is that the residual stays
    under the ``1e-15`` threshold at which the sampler skips the branch.
    """
    cfg = ReplicaConfig(kbt=2.5, noise_scale=c, tempering_mode="noise_tempering_edm")
    gamma, resolved_c = cfg.tempering_params
    assert resolved_c == c
    assert abs(drift_shift_scale(score_scale=gamma, noise_scale=resolved_c)) <= 1e-15


def test_noise_ladder_passes_both_knobs_to_the_sampler() -> None:
    """The sampler's ``score_scale`` default is 1.0, which would mean ``s = c^2 - 1``.

    A noise rung therefore has to state its resolved ``gamma`` explicitly; if it
    only passed ``noise_scale`` the sampler would silently shift the drift.
    """
    cfg = ReplicaConfig(kbt=2.5, noise_scale=1.05, tempering_mode="noise_tempering_edm")
    kwargs = _sampler_tempering_kwargs(cfg)
    assert kwargs["noise_scale"] == 1.05
    assert kwargs["score_scale"] == pytest.approx(1.0 / 1.05**2, rel=1e-15)


def test_untempered_rung_passes_no_tempering_knobs() -> None:
    cfg = ReplicaConfig(kbt=2.5, tempering_mode="score_tempering")
    assert _sampler_tempering_kwargs(cfg) == {}


def test_score_rung_passes_score_scale_only() -> None:
    cfg = ReplicaConfig(kbt=2.5, score_scale=0.9, tempering_mode="score_tempering")
    assert _sampler_tempering_kwargs(cfg) == {"score_scale": 0.9}


# --- sampler parity -----------------------------------------------------


def test_score_tempering_injection_is_bitwise_the_legacy_mean_shift() -> None:
    core = _core()
    x0 = core.sample_initial_noise()
    eps = _fixed_eps(core, x0)
    x = _pre_noise_state(core, x0)
    gamma = 0.8

    _, _, _, _, _, _, x_noisy = core.single_forward_step_deterministic_identity(
        x0, _STEP, eps=eps, score_scale=gamma, noise_scale=1.0,
    )
    d_k = _reference_drift_direction(core, x)
    legacy = x + (eps + (gamma - 1.0) * d_k)
    assert not torch.equal(legacy, x + eps), "the mean shift must actually move x_noisy"
    assert torch.equal(x_noisy, legacy)


def test_noise_tempering_injection_is_bitwise_the_legacy_variance_scaling() -> None:
    core = _core()
    x0 = core.sample_initial_noise()
    eps = _fixed_eps(core, x0)
    x = _pre_noise_state(core, x0)
    c = 1.05
    cfg = ReplicaConfig(kbt=2.5, noise_scale=c, tempering_mode="noise_tempering_edm")

    _, _, _, _, _, _, x_noisy = core.single_forward_step_deterministic_identity(
        x0, _STEP, eps=eps, **_sampler_tempering_kwargs(cfg),
    )
    mask_3 = core.atom_mask.to(dtype=eps.dtype).unsqueeze(-1)
    legacy = x + (eps + (c - 1.0) * mask_3 * eps)
    assert torch.equal(x_noisy, legacy)


def test_untempered_segment_is_bitwise_unchanged_by_the_explicit_knobs() -> None:
    """Passing the unit knobs must be the same run as passing nothing at all."""
    core = _core()
    x0 = core.sample_initial_noise()

    torch.manual_seed(_SEED)
    frames_default, *_ = core.generate_segment(x0.clone(), 0, _N_STEPS)
    torch.manual_seed(_SEED)
    frames_explicit, *_ = core.generate_segment(
        x0.clone(), 0, _N_STEPS, score_scale=1.0, noise_scale=1.0,
    )
    for a, b in zip(frames_default, frames_explicit, strict=True):
        assert torch.equal(a, b)


# --- rescorability ------------------------------------------------------


def _path_at(core: BoltzSamplerCore, cfg: ReplicaConfig, *, seed: int) -> TPSPath:
    kernel = BoltzHeunKernel(core, n_steps=_N_STEPS)
    torch.manual_seed(seed)
    return kernel.generate_path(batch_size=1, **_sampler_tempering_kwargs(cfg))


def _recomputed_eps_quadratic(path: TPSPath, mask: torch.Tensor, c: float) -> torch.Tensor:
    """``E_k`` rebuilt from the stored base draw rather than from the meta scalar.

    ``TPSPath.step_eps`` holds the *base* draw ``sqrt(h_k) Z_k``; on a rung whose
    drift shift vanishes the realised noise is exactly ``c`` times it, so this is
    an independent route to ``E_k = ||eta_k||^2 / h_k``.
    """
    eps_real = path.step_eps * mask.unsqueeze(-1)
    sq = (eps_real * eps_real).sum(dim=(-2, -1)).reshape(-1).to(torch.float64)
    h = path.step_noise_var.to(torch.float64)
    return torch.where(h > 0.0, c * c * sq / torch.clamp(h, min=1e-12), torch.zeros_like(sq))


def _closed_form_weight(
    path: TPSPath,
    eps_quadratic: torch.Tensor,
    *,
    score_scale: float,
    noise_scale: float,
) -> float:
    s = drift_shift_scale(score_scale=score_scale, noise_scale=noise_scale)
    inv_c2 = 1.0 / (noise_scale * noise_scale)
    terms = (
        path.step_noise_dof * math.log(noise_scale)
        + 0.5 * (inv_c2 - 1.0) * eps_quadratic
        - s * inv_c2 * path.step_score_linear
        + 0.5 * s * s * inv_c2 * path.step_score_quadratic
    )
    return float(terms.sum().item())


def test_stored_statistics_match_a_recomputation_from_the_raw_draw() -> None:
    core = _core()
    c = 1.07
    cfg = ReplicaConfig(kbt=2.5, noise_scale=c, tempering_mode="noise_tempering_edm")
    path = _path_at(core, cfg, seed=_SEED)

    assert path.has_joint_tempering_stats
    recomputed = _recomputed_eps_quadratic(path, core.atom_mask, c)
    assert float(recomputed.sum().item()) > 0.0
    torch.testing.assert_close(
        path.step_eps_quadratic, recomputed, rtol=1e-4, atol=1e-6,
    )
    assert torch.all(path.step_noise_dof[path.step_noise_var > 0.0] == 3.0 * 4)


@pytest.mark.parametrize(
    ("target_gamma", "target_c"),
    [(1.0, 1.0), (0.85, 1.0), (1.0 / 1.03**2, 1.03), (0.9, 1.12), (1.3, 0.94)],
)
def test_one_path_rescores_at_any_target_rung(target_gamma: float, target_c: float) -> None:
    """A frozen path must score at rungs it was never sampled at."""
    core = _core()
    c = 1.07
    cfg = ReplicaConfig(kbt=2.5, noise_scale=c, tempering_mode="noise_tempering_edm")
    path = _path_at(core, cfg, seed=_SEED)

    expected = _closed_form_weight(
        path,
        _recomputed_eps_quadratic(path, core.atom_mask, c),
        score_scale=target_gamma,
        noise_scale=target_c,
    )
    got = path.joint_tempering_log_weight(
        score_scale=target_gamma, noise_scale=target_c,
    )
    assert got == pytest.approx(expected, rel=1e-4, abs=1e-6)


def test_own_rung_rescoring_matches_the_sampler_variance_channel() -> None:
    """On a zero-shift rung the rescored weight is what ``step_logw`` accumulated."""
    core = _core()
    c = 1.07
    cfg = ReplicaConfig(kbt=2.5, noise_scale=c, tempering_mode="noise_tempering_edm")
    path = _path_at(core, cfg, seed=_SEED)
    gamma, resolved_c = cfg.tempering_params

    rescored = path.joint_tempering_log_weight(
        score_scale=gamma, noise_scale=resolved_c,
    )
    assert abs(rescored) > 1e-6
    # The sampler accumulates its channel in the float32 of the coordinates,
    # so the two routes agree only to single precision.
    assert rescored == pytest.approx(path.log_path_weight, rel=1e-6)


# --- swap antisymmetry --------------------------------------------------


def _state(core: BoltzSamplerCore, cfg: ReplicaConfig, *, seed: int) -> ReplicaState:
    return ReplicaState(config=cfg, path=_path_at(core, cfg, seed=seed))


def _synthetic_path(n_steps: int = 3, *, with_score_stats: bool) -> TPSPath:
    score = {}
    if with_score_stats:
        score = {
            "step_score_linear": torch.tensor([0.4, -0.7, 0.2], dtype=torch.float64),
            "step_score_quadratic": torch.tensor([1.5, 0.9, 2.1], dtype=torch.float64),
        }
    return TPSPath(
        trajectory=torch.zeros(n_steps + 1, 1, 4, 3),
        sigmas=torch.linspace(1.0, 0.0, n_steps + 1),
        step_eps_quadratic=torch.tensor([11.0, 13.5, 9.25], dtype=torch.float64),
        step_noise_dof=torch.full((n_steps,), 12.0, dtype=torch.float64),
        **score,
    )


def test_swap_log_weight_is_antisymmetric_across_mixed_rungs() -> None:
    """Proposing the reverse exchange must cost exactly the negative.

    The reverse move starts from the already-swapped configuration, i.e. the two
    rungs hold each other's paths, so its log acceptance has to be ``-Delta``.
    Detailed balance across a mixed ``(gamma, c)`` pair rests on this.
    """
    core = _core()
    cfg_left = ReplicaConfig(kbt=2.5, score_scale=0.9, tempering_mode="score_tempering")
    cfg_right = ReplicaConfig(
        kbt=2.5, score_scale=0.8, noise_scale=1.06, tempering_mode="joint_tempering",
    )
    left = _state(core, cfg_left, seed=_SEED)
    right = _state(core, cfg_right, seed=_SEED + 1)

    forward = _tempering_swap_log_path(left, right)
    assert abs(forward) > 1e-6, "mixed rungs must carry a non-trivial swap cost"

    reverse = _tempering_swap_log_path(
        ReplicaState(config=cfg_left, path=right.path),
        ReplicaState(config=cfg_right, path=left.path),
    )
    assert forward == pytest.approx(-reverse, abs=1e-9)


def test_swap_log_weight_does_not_depend_on_the_pair_ordering() -> None:
    """Which replica is named first is bookkeeping, not physics."""
    core = _core()
    left = _state(
        core,
        ReplicaConfig(kbt=2.5, score_scale=0.9, tempering_mode="score_tempering"),
        seed=_SEED,
    )
    right = _state(
        core,
        ReplicaConfig(
            kbt=2.5, score_scale=0.8, noise_scale=1.06, tempering_mode="joint_tempering",
        ),
        seed=_SEED + 1,
    )
    assert _tempering_swap_log_path(left, right) == pytest.approx(
        _tempering_swap_log_path(right, left), abs=1e-12,
    )


def test_swap_log_weight_matches_the_four_term_expression() -> None:
    core = _core()
    left = _state(
        core,
        ReplicaConfig(kbt=2.5, noise_scale=1.0, tempering_mode="noise_tempering_edm"),
        seed=_SEED,
    )
    right = _state(
        core,
        ReplicaConfig(kbt=2.5, noise_scale=1.06, tempering_mode="noise_tempering_edm"),
        seed=_SEED + 1,
    )
    gi, ci = left.config.tempering_params
    gj, cj = right.config.tempering_params

    def w(state: ReplicaState, gamma: float, c: float) -> float:
        return state.path.joint_tempering_log_weight(score_scale=gamma, noise_scale=c)

    expected = (
        w(left, gi, ci) + w(right, gj, cj) - w(right, gi, ci) - w(left, gj, cj)
    )
    assert _tempering_swap_log_path(left, right) == pytest.approx(expected, abs=1e-12)


def test_swap_between_identical_rungs_is_exactly_zero() -> None:
    core = _core()
    cfg = ReplicaConfig(kbt=2.5, noise_scale=1.06, tempering_mode="noise_tempering_edm")
    left = _state(core, cfg, seed=_SEED)
    right = _state(core, cfg, seed=_SEED + 1)
    assert _tempering_swap_log_path(left, right) == 0.0


def test_zero_shift_ladder_swaps_without_score_statistics() -> None:
    """A noise ladder never needs ``(L, Q)``: every rung's drift shift is zero."""
    left = ReplicaState(
        config=ReplicaConfig(kbt=2.5, noise_scale=1.0, tempering_mode="noise"),
        path=_synthetic_path(with_score_stats=False),
    )
    right = ReplicaState(
        config=ReplicaConfig(kbt=2.5, noise_scale=math.sqrt(1.02), tempering_mode="noise"),
        path=_synthetic_path(with_score_stats=False),
    )
    assert not left.path.has_score_tempering_stats
    value = _tempering_swap_log_path(left, right)
    # Identical statistics on both sides make the four terms cancel exactly.
    assert value == pytest.approx(0.0, abs=1e-9)

    right.path = TPSPath(
        trajectory=right.path.trajectory,
        sigmas=right.path.sigmas,
        step_eps_quadratic=right.path.step_eps_quadratic * 1.3,
        step_noise_dof=right.path.step_noise_dof,
    )
    assert abs(_tempering_swap_log_path(left, right)) > 1e-6


def test_swap_across_c_requires_the_joint_statistics() -> None:
    left = ReplicaState(
        config=ReplicaConfig(kbt=2.5, noise_scale=1.0, tempering_mode="noise_tempering_edm"),
        path=TPSPath(
            trajectory=torch.zeros(4, 1, 4, 3),
            sigmas=torch.linspace(1.0, 0.0, 4),
            step_score_linear=torch.zeros(3, dtype=torch.float64),
            step_score_quadratic=torch.zeros(3, dtype=torch.float64),
        ),
    )
    right = ReplicaState(
        config=ReplicaConfig(kbt=2.5, noise_scale=1.06, tempering_mode="noise_tempering_edm"),
        path=_synthetic_path(with_score_stats=True),
    )
    with pytest.raises(RuntimeError, match="step_eps_quadratic"):
        _tempering_swap_log_path(left, right)

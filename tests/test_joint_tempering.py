"""Joint (gamma, c) FDT tempering: sampler recording and path rescoring.

Covers the fluctuation-dissipation-consistent family

    eta_k ~ N(s d_k, c^2 h_k I),    s = c^2 gamma - 1

as realised by :class:`BoltzSamplerCore`, and the per-step sufficient
statistics ``(E_k, L_k, Q_k, D_k)`` it records so that a stored path can be
rescored at any ``(gamma, c)``.
"""

from __future__ import annotations

import math

import pytest
import torch

from tests.mock_boltz_diffusion import MockDiffusion
from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore
from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.loop import _splice_path
from tps_cofolding.evaluation.tps.oneopes_checkpoint import (
    pack_run_state_payload,
    unpack_run_state_payload,
)
from tps_cofolding.evaluation.tps.replica_config import (
    ReplicaConfig,
    ReplicaExchangeConfig,
    resolve_tempering_params,
    validate_fdt_tempering_config,
    validate_joint_tempering_config,
    validate_noise_tempering_config,
)
from tps_cofolding.evaluation.tps.replica_exchange import (
    OneOPESProgress,
    OneOPESRunState,
    ReplicaState,
)
from tps_cofolding.physics.tilt import (
    drift_shift_scale,
    joint_tempering_log_weight_from_stats,
    log_rn_increment_joint,
)

_SEED = 20260811
# Step 0 of the mock schedule sits at sigma_max where the tempering gate c(sigma)
# is exactly 0, so d_k vanishes there. Step 2 has both churn (noise_var > 0) and
# a live gate, which is what makes the mean-shift branch observable.
_STEP = 2
_N_STEPS = 5


class _ShrinkingDenoiser(MockDiffusion):
    """Non-identity denoiser so the score, and hence ``d_k``, is non-zero.

    :class:`MockDiffusion` denoises to the input itself, which makes the score
    identically zero and the mean-shift branch unobservable.
    """

    def preconditioned_network_forward(
        self, noised_atom_coords, sigma, network_condition_kwargs=None,
    ):
        del sigma, network_condition_kwargs
        return 0.5 * noised_atom_coords


def _core(n_atoms: int = 4, n_real: int | None = None) -> BoltzSamplerCore:
    mock = _ShrinkingDenoiser(device=torch.device("cpu"))
    atom_mask = torch.ones(1, n_atoms, dtype=torch.float32)
    if n_real is not None:
        atom_mask[:, n_real:] = 0.0
    core = BoltzSamplerCore(mock, atom_mask, {}, multiplicity=1)
    core.build_schedule(_N_STEPS)
    return core


def _step(
    core: BoltzSamplerCore,
    x0: torch.Tensor,
    *,
    score_scale: float,
    noise_scale: float,
    eps: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Run one churn step; return ``(base_eps, actual_eps, meta)``.

    ``deterministic_identity`` pins the SE(3) augmentation to the identity so
    the injected noise is recoverable as ``x_noisy - centre(x0)``.
    """
    torch.manual_seed(_SEED)
    _, base_eps, _, _, meta, _, x_noisy = core.single_forward_step_deterministic_identity(
        x0,
        _STEP,
        eps=eps,
        noise_scale=noise_scale,
        score_scale=score_scale,
    )
    actual_eps = x_noisy - core._masked_center(x0)
    return base_eps, actual_eps, meta


def test_fdt_ladder_injects_pure_scaled_noise() -> None:
    """``gamma = 1/c^2`` leaves the drift alone: ``eta = c sqrt(h) Z``."""
    core = _core()
    x0 = core.sample_initial_noise()
    for c in (1.05, 1.4, 0.9):
        base_eps, actual_eps, meta = _step(
            core, x0, score_scale=1.0 / (c * c), noise_scale=c,
        )
        assert torch.allclose(actual_eps, c * base_eps, atol=1e-6)
        assert math.isclose(float(meta["score_scale"]), 1.0 / (c * c), rel_tol=1e-12)


def test_score_ladder_mean_shift_is_unchanged_at_unit_noise_scale() -> None:
    """At ``c = 1`` the shift is ``(gamma - 1) d_k``, as before this family."""
    core = _core()
    x0 = core.sample_initial_noise()
    gamma = 0.8
    base_eps, actual_eps, meta = _step(core, x0, score_scale=gamma, noise_scale=1.0)
    shift = actual_eps - base_eps
    assert not torch.allclose(shift, torch.zeros_like(shift), atol=1e-9)
    # d_k recovered from the shift reproduces the recorded (L_k, Q_k).
    d_k = shift / (gamma - 1.0)
    h = float(meta["noise_var"])
    assert math.isclose(
        float(meta["score_quadratic"]),
        float((d_k * d_k).sum().item()) / h,
        rel_tol=1e-5,
    )
    assert math.isclose(
        float(meta["score_linear"]),
        float((actual_eps * d_k).sum().item()) / h,
        rel_tol=1e-5,
    )
    # The variance channel stays empty so score paths keep an all-zero step_logw.
    assert float(meta["log_w_k"]) == 0.0


def test_recorded_stats_reproduce_the_joint_weight() -> None:
    """``(E, L, Q, D)`` from meta must reconstruct the exact Gaussian ratio."""
    core = _core()
    x0 = core.sample_initial_noise()
    gamma, c = 0.75, 1.15
    _, actual_eps, meta = _step(core, x0, score_scale=gamma, noise_scale=c)
    h = float(meta["noise_var"])
    shift = drift_shift_scale(score_scale=gamma, noise_scale=c)
    assert abs(shift) > 1e-9

    stats = {k: torch.tensor([float(meta[k])], dtype=torch.float64) for k in
             ("eps_quadratic", "score_linear", "score_quadratic", "noise_dof")}
    assert math.isclose(
        float(stats["eps_quadratic"].item()),
        float((actual_eps * actual_eps).sum().item()) / h,
        rel_tol=1e-5,
    )
    assert float(stats["noise_dof"].item()) == 3.0 * 4

    from_stats = joint_tempering_log_weight_from_stats(
        stats["eps_quadratic"],
        stats["score_linear"],
        stats["score_quadratic"],
        stats["noise_dof"],
        score_scale=gamma,
        noise_scale=c,
    )
    # Brute force from the realised noise and the drift direction it implies.
    # The FDT rung at the same c injects c*sqrt(h)*Z with no shift, so the
    # difference between the two runs isolates s*d_k.
    _, fdt_eps, _ = _step(core, x0, score_scale=1.0 / (c * c), noise_scale=c)
    d_k = ((actual_eps - fdt_eps) / shift).to(torch.float64)
    brute = log_rn_increment_joint(
        actual_eps.to(torch.float64),
        d_k,
        h,
        score_scale=gamma,
        noise_scale=c,
        dof=3.0 * 4,
    )
    assert abs(from_stats) > 0.1, "weight must be materially non-zero to be a real check"
    assert from_stats == pytest.approx(float(brute.sum().item()), rel=1e-4)


def test_noise_dof_counts_real_atoms_only() -> None:
    core = _core(n_atoms=6, n_real=2)
    x0 = core.sample_initial_noise()
    _, _, meta = _step(core, x0, score_scale=0.9, noise_scale=1.1)
    assert float(meta["noise_dof"]) == 3.0 * 2


def test_unit_scales_record_zero_tempering_cost() -> None:
    core = _core()
    x0 = core.sample_initial_noise()
    base_eps, actual_eps, meta = _step(core, x0, score_scale=1.0, noise_scale=1.0)
    assert torch.allclose(actual_eps, base_eps, atol=1e-7)
    assert float(meta["log_w_k"]) == 0.0
    # (L_k, Q_k) are still recorded so the path stays rescorable; only the
    # weight they imply at the base rung has to vanish.
    assert joint_tempering_log_weight_from_stats(
        torch.tensor([float(meta["eps_quadratic"])], dtype=torch.float64),
        torch.tensor([float(meta["score_linear"])], dtype=torch.float64),
        torch.tensor([float(meta["score_quadratic"])], dtype=torch.float64),
        torch.tensor([float(meta["noise_dof"])], dtype=torch.float64),
        score_scale=1.0,
        noise_scale=1.0,
    ) == 0.0


# --- configuration ------------------------------------------------------


def _ladder(mode: str, rungs: list[dict], *, exchange_interval: int = 1):
    return ReplicaExchangeConfig.from_dict(
        {"mode": mode, "exchange_interval": exchange_interval, "configs": rungs},
    )


def test_resolver_reproduces_each_mode_convention() -> None:
    kbt = 2.4943398
    score = ReplicaConfig.from_dict({"kbt": kbt, "score_scale": 0.8})
    assert resolve_tempering_params(score, mode="score_tempering") == (0.8, 1.0)

    noise = ReplicaConfig.from_dict({"kbt": kbt, "noise_scale": 1.05})
    gamma, c = resolve_tempering_params(noise, mode="noise_tempering_edm")
    assert c == 1.05
    # gamma = 1/c^2 is what makes the drift shift vanish for this mode.
    assert abs(drift_shift_scale(score_scale=gamma, noise_scale=c)) < 1e-15

    fdt = ReplicaConfig.from_dict({"kbt": kbt, "temperature_scale": 1.008})
    gamma, c = resolve_tempering_params(fdt, mode="fdt_tempering")
    assert c == pytest.approx(math.sqrt(1.008))
    assert gamma == pytest.approx(1.0 / 1.008)
    assert abs(drift_shift_scale(score_scale=gamma, noise_scale=c)) < 1e-15

    joint = ReplicaConfig.from_dict({"kbt": kbt, "score_scale": 0.9, "noise_scale": 1.1})
    assert resolve_tempering_params(joint, mode="joint_tempering") == (0.9, 1.1)


def test_ladder_stamps_mode_so_replicas_resolve_themselves() -> None:
    cfg = _ladder(
        "fdt_tempering",
        [
            {"kbt": 2.4943398, "temperature_scale": 1.0},
            {"kbt": 2.4943398, "temperature_scale": 1.008},
        ],
    )
    assert all(rep.tempering_mode == "fdt_tempering" for rep in cfg.replicas)
    assert cfg.replicas[0].tempering_params == (1.0, 1.0)
    gamma, c = cfg.replicas[1].tempering_params
    assert c == pytest.approx(math.sqrt(1.008))
    assert gamma == pytest.approx(1.0 / 1.008)


def test_validate_fdt_tempering_config() -> None:
    kbt = 2.4943398
    validate_fdt_tempering_config(
        _ladder(
            "fdt_tempering",
            [
                {"kbt": kbt, "temperature_scale": 1.0},
                {"kbt": kbt, "temperature_scale": 1.004},
                {"kbt": kbt, "temperature_scale": 1.008},
            ],
        ),
    )
    with pytest.raises(ValueError, match="requires temperature_scale"):
        validate_fdt_tempering_config(
            _ladder("fdt_tempering", [{"kbt": kbt}, {"kbt": kbt, "temperature_scale": 1.004}]),
        )
    with pytest.raises(ValueError, match="one replica at temperature_scale=1.0"):
        validate_fdt_tempering_config(
            _ladder(
                "fdt_tempering",
                [
                    {"kbt": kbt, "temperature_scale": 1.004},
                    {"kbt": kbt, "temperature_scale": 1.008},
                ],
            ),
        )
    with pytest.raises(ValueError, match="uniform kbt"):
        validate_fdt_tempering_config(
            _ladder(
                "fdt_tempering",
                [
                    {"kbt": kbt, "temperature_scale": 1.0},
                    {"kbt": kbt * 2, "temperature_scale": 1.004},
                ],
            ),
        )
    with pytest.raises(ValueError, match="set score_scale=1.0"):
        validate_fdt_tempering_config(
            _ladder(
                "fdt_tempering",
                [
                    {"kbt": kbt, "temperature_scale": 1.0},
                    {"kbt": kbt, "temperature_scale": 1.004, "score_scale": 0.9},
                ],
            ),
        )


def test_validate_joint_tempering_config() -> None:
    kbt = 2.4943398
    validate_joint_tempering_config(
        _ladder(
            "joint_tempering",
            [
                {"kbt": kbt, "score_scale": 1.0, "noise_scale": 1.0},
                {"kbt": kbt, "score_scale": 0.95, "noise_scale": 1.01},
            ],
        ),
    )
    with pytest.raises(ValueError, match="score_scale=noise_scale=1.0"):
        validate_joint_tempering_config(
            _ladder(
                "joint_tempering",
                [
                    {"kbt": kbt, "score_scale": 0.9, "noise_scale": 1.0},
                    {"kbt": kbt, "score_scale": 0.95, "noise_scale": 1.01},
                ],
            ),
        )
    with pytest.raises(ValueError, match="noise_scale must be finite"):
        validate_joint_tempering_config(
            _ladder(
                "joint_tempering",
                [
                    {"kbt": kbt},
                    {"kbt": kbt, "noise_scale": -1.0},
                ],
            ),
        )
    with pytest.raises(ValueError, match="temperature_scale belongs to"):
        validate_joint_tempering_config(
            _ladder(
                "joint_tempering",
                [
                    {"kbt": kbt},
                    {"kbt": kbt, "noise_scale": 1.01, "temperature_scale": 1.02},
                ],
            ),
        )


def test_noise_ladder_may_now_exchange() -> None:
    """The exchange_interval==0 block is gone: cross-c rescoring exists."""
    validate_noise_tempering_config(
        _ladder(
            "noise_tempering_edm",
            [{"kbt": 2.5, "noise_scale": 1.0}, {"kbt": 2.5, "noise_scale": 1.05}],
            exchange_interval=1,
        ),
    )


# --- path plumbing ------------------------------------------------------


def _stats_path(n_steps: int = 3, *, with_joint: bool = True) -> TPSPath:
    kwargs = {}
    if with_joint:
        kwargs = {
            "step_eps_quadratic": torch.arange(
                1.0, n_steps + 1.0, dtype=torch.float64,
            ),
            "step_noise_dof": torch.full((n_steps,), 12.0, dtype=torch.float64),
        }
    return TPSPath(
        trajectory=torch.zeros(n_steps + 1, 1, 4, 3),
        sigmas=torch.linspace(1.0, 0.0, n_steps + 1),
        step_score_linear=torch.full((n_steps,), 0.5, dtype=torch.float64),
        step_score_quadratic=torch.full((n_steps,), 0.25, dtype=torch.float64),
        **kwargs,
    )


def test_path_requires_both_joint_stats_or_neither() -> None:
    with pytest.raises(ValueError, match="both be set or both None"):
        TPSPath(
            trajectory=torch.zeros(3, 1, 2, 3),
            sigmas=torch.linspace(1.0, 0.0, 3),
            step_eps_quadratic=torch.zeros(2, dtype=torch.float64),
        )


def test_path_rejects_joint_stats_of_wrong_length() -> None:
    with pytest.raises(ValueError, match="step_eps_quadratic length"):
        TPSPath(
            trajectory=torch.zeros(3, 1, 2, 3),
            sigmas=torch.linspace(1.0, 0.0, 3),
            step_eps_quadratic=torch.zeros(5, dtype=torch.float64),
            step_noise_dof=torch.zeros(5, dtype=torch.float64),
        )


def test_path_joint_weight_reduces_to_score_weight_at_unit_noise_scale() -> None:
    path = _stats_path()
    for gamma in (1.0, 0.8, 1.2):
        assert path.joint_tempering_log_weight(
            score_scale=gamma, noise_scale=1.0,
        ) == path.score_tempering_log_weight(gamma)


def test_path_without_joint_stats_cannot_rescore_across_c() -> None:
    path = _stats_path(with_joint=False)
    assert not path.has_joint_tempering_stats
    assert path.joint_tempering_log_weight(score_scale=0.9, noise_scale=1.0) != 0.0
    with pytest.raises(RuntimeError, match="step_eps_quadratic"):
        path.joint_tempering_log_weight(score_scale=0.9, noise_scale=1.1)


def test_splice_preserves_joint_stats() -> None:
    prefix = _stats_path(n_steps=3)
    suffix = TPSPath(
        trajectory=torch.ones(3, 1, 4, 3),
        sigmas=torch.linspace(0.5, 0.0, 3),
        step_score_linear=torch.tensor([1.0, 2.0], dtype=torch.float64),
        step_score_quadratic=torch.tensor([3.0, 4.0], dtype=torch.float64),
        step_eps_quadratic=torch.tensor([9.0, 10.0], dtype=torch.float64),
        step_noise_dof=torch.tensor([12.0, 12.0], dtype=torch.float64),
    )
    merged = _splice_path(prefix, suffix, shoot_index=2)
    assert merged.has_joint_tempering_stats
    assert torch.allclose(
        merged.step_eps_quadratic,
        torch.tensor([1.0, 2.0, 9.0, 10.0], dtype=torch.float64),
    )
    assert torch.allclose(
        merged.step_noise_dof, torch.full((4,), 12.0, dtype=torch.float64),
    )


def test_splice_zero_fills_missing_joint_stats() -> None:
    prefix = _stats_path(n_steps=3)
    suffix = TPSPath(
        trajectory=torch.ones(3, 1, 4, 3),
        sigmas=torch.linspace(0.5, 0.0, 3),
    )
    merged = _splice_path(prefix, suffix, shoot_index=2)
    assert torch.allclose(
        merged.step_eps_quadratic,
        torch.tensor([1.0, 2.0, 0.0, 0.0], dtype=torch.float64),
    )


def test_checkpoint_roundtrip_preserves_joint_stats() -> None:
    path = _stats_path()
    rep = ReplicaState(config=ReplicaConfig(kbt=2.5, noise_scale=1.1), path=path)
    state = OneOPESRunState(
        replicas=[rep],
        completed_round=1,
        exchange_round=0,
        replica0_terminals=[path.trajectory[-1]],
        replica0_samples=[],
        all_replica_samples=[],
        progress=OneOPESProgress(0, 0, 0, 0, []),
    )
    restored, _ = unpack_run_state_payload(pack_run_state_payload(state))
    got = restored.replicas[0].path
    assert got.has_joint_tempering_stats
    assert torch.allclose(got.step_eps_quadratic, path.step_eps_quadratic)
    assert torch.allclose(got.step_noise_dof, path.step_noise_dof)
    assert got.joint_tempering_log_weight(
        score_scale=0.9, noise_scale=1.1,
    ) == path.joint_tempering_log_weight(score_scale=0.9, noise_scale=1.1)


def test_variance_channel_matches_legacy_noise_tempering_on_fdt_ladder() -> None:
    """``step_logw`` on an FDT rung equals the old pure-variance increment."""
    from tps_cofolding.backends.boltz.edm_sampler import noise_tempering_log_increment

    core = _core()
    x0 = core.sample_initial_noise()
    c = 1.08
    base_eps, _, meta = _step(core, x0, score_scale=1.0 / (c * c), noise_scale=c)
    h = float(meta["noise_var"])
    z = base_eps / math.sqrt(h)
    expected = float(noise_tempering_log_increment(z, c, n_real=4).sum().item())
    assert float(meta["log_w_k"]) == pytest.approx(expected, rel=1e-6)

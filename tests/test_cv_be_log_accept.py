"""Path-space MH for terminal backward-Euler + local-feedback suffix."""

from __future__ import annotations

import math

import torch

from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.terminal_mala import (
    terminal_be_doob_step,
    terminal_be_log_accept,
)
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.tilt import log_rn_increment


def test_log_accept_matches_catalog_formula() -> None:
    delta = torch.tensor([0.2, -0.1], dtype=torch.float64)
    log_q_fwd = torch.tensor([1.5, 0.3], dtype=torch.float64)
    log_q_rev = torch.tensor([0.4, 0.8], dtype=torch.float64)
    log_w_fwd = torch.tensor([0.05, -0.2], dtype=torch.float64)
    log_w_rev = torch.tensor([-0.01, 0.1], dtype=torch.float64)
    factor = torch.tensor([math.exp(-0.3), math.exp(0.4)], dtype=torch.float64)
    got = terminal_be_log_accept(
        delta_log_p_rev=delta,
        log_q_rev=log_q_rev,
        log_q_fwd=log_q_fwd,
        log_w_guide_rev=log_w_rev,
        log_w_guide_fwd=log_w_fwd,
        bias_accept_factor=factor,
    )
    expected = (
        delta
        + factor.log()
        + log_q_rev
        - log_q_fwd
        + log_w_rev
        - log_w_fwd
    )
    torch.testing.assert_close(got, expected)


def test_newton_failure_is_log_a_neg_inf() -> None:
    zeros = torch.zeros(3, dtype=torch.float64)
    ones = torch.ones(3, dtype=torch.float64)
    valid = torch.tensor([True, False, True])
    got = terminal_be_log_accept(
        delta_log_p_rev=zeros,
        log_q_rev=zeros,
        log_q_fwd=zeros,
        log_w_guide_rev=zeros,
        log_w_guide_fwd=zeros,
        bias_accept_factor=ones,
        valid=valid,
    )
    assert torch.isfinite(got[0])
    assert got[1] == float("-inf")
    assert torch.isfinite(got[2])


def test_batched_log_accept_matches_sequential() -> None:
    parts = {
        "delta_log_p_rev": torch.randn(4, dtype=torch.float64),
        "log_q_rev": torch.randn(4, dtype=torch.float64),
        "log_q_fwd": torch.randn(4, dtype=torch.float64),
        "log_w_guide_rev": torch.randn(4, dtype=torch.float64),
        "log_w_guide_fwd": torch.randn(4, dtype=torch.float64),
        "bias_accept_factor": torch.exp(torch.randn(4, dtype=torch.float64)),
        "valid": torch.tensor([True, True, False, True]),
    }
    batched = terminal_be_log_accept(**parts)
    sequential = torch.stack(
        [
            terminal_be_log_accept(
                **{key: value[i : i + 1] for key, value in parts.items()}
            )[0]
            for i in range(4)
        ]
    )
    torch.testing.assert_close(batched, sequential)


def _linear_cv(coords: torch.Tensor) -> torch.Tensor:
    return torch.stack([coords[:, 0, 0], coords[:, 0, 1]], dim=-1)


class _GuideKernel:
    """Applies ``guide_fn`` once and stores Mode-G RN on ``step_tilt_logw``."""

    n_steps = 3

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    def generate_suffix(
        self,
        x_k: torch.Tensor,
        start_step: int,
        *,
        guide_fn=None,
        **kwargs,
    ) -> TPSPath:
        del kwargs
        n_suffix = self.n_steps - int(start_step)
        x = x_k
        frames = [x_k]
        tilt_rows: list[torch.Tensor] = []
        sigmas = torch.linspace(1.0, 0.1, n_suffix + 1, dtype=torch.float64)
        for j in range(n_suffix):
            a = torch.zeros_like(x) if guide_fn is None else guide_fn(x, start_step + j)
            q = float(sigmas[j] ** 2 - sigmas[j + 1] ** 2)
            r = torch.zeros_like(x)
            tilt_rows.append(log_rn_increment(a, r, q))
            x = x + a
            frames.append(x)
        tilt = torch.stack(tilt_rows, dim=0)
        return TPSPath(
            trajectory=torch.stack(frames, dim=0),
            sigmas=sigmas,
            step_tilt_logw=tilt,
        )


def _empty_bias() -> TorchOPESBias:
    return TorchOPESBias(
        ndim=2,
        kbt=1.0,
        biasfactor=10.0,
        fixed_sigma=0.2,
        pace=1,
        explore=False,
        device="cpu",
        dtype=torch.float64,
    )


def test_doob_step_newton_failure_rejects() -> None:
    kernel = _GuideKernel()
    L = kernel.n_steps
    path = TPSPath(
        trajectory=torch.zeros(L + 1, 2, 2, 3, dtype=torch.float64),
        sigmas=torch.linspace(1.0, 0.1, L + 1, dtype=torch.float64),
    )
    committed, accepted, log_a, _cv = terminal_be_doob_step(
        kernel,
        path,
        cv_fn=_linear_cv,
        opes_bias=_empty_bias(),
        dt=0.05,
        rng=None,
        shoot_index=1,
        eta=torch.zeros(2, 2, dtype=torch.float64),
        reactivity_fn=lambda _sigmas: True,
        valid_override=torch.tensor([False, False]),
    )
    assert not bool(accepted.any())
    assert torch.equal(committed.trajectory, path.trajectory)
    assert torch.all(log_a == float("-inf"))


def test_doob_step_empty_bank_returns_finite_log_a() -> None:
    kernel = _GuideKernel()
    L = kernel.n_steps
    path = TPSPath(
        trajectory=torch.zeros(L + 1, 2, 2, 3, dtype=torch.float64),
        sigmas=torch.linspace(1.0, 0.1, L + 1, dtype=torch.float64),
    )
    _committed, accepted, log_a, s_actual = terminal_be_doob_step(
        kernel,
        path,
        cv_fn=_linear_cv,
        opes_bias=_empty_bias(),
        dt=0.05,
        rng=None,
        shoot_index=1,
        eta=torch.zeros(2, 2, dtype=torch.float64),
        reactivity_fn=lambda _sigmas: True,
        uniforms=torch.zeros(2, dtype=torch.float64),
    )
    assert s_actual.shape == (2, 2)
    assert torch.isfinite(log_a).all()
    assert accepted.shape == (2,)


def test_tps_step_cv_be_uses_existing_suffix_hook() -> None:
    from tps_cofolding.evaluation.tps.loop import tps_step
    from tests.test_tps_loop import LoopFakeKernel

    kernel = LoopFakeKernel()
    init = kernel.generate_path(batch_size=1)
    path, _accepted, log_a, cv = tps_step(
        kernel,
        init,
        _empty_bias(),
        _linear_cv,
        cv_be=True,
        cv_be_dt=0.05,
        shoot_index=2,
        reactivity_fn=lambda _sigmas: True,
    )
    assert path.trajectory.shape == init.trajectory.shape
    assert math.isfinite(log_a)
    assert cv is not None

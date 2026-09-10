"""Joint-state MH tests for terminal backward-Euler + latent-noise guidance."""

from __future__ import annotations

import math

import torch

from tps_cofolding.evaluation.tps.doob_bridge import local_feedback_log_rn
from tps_cofolding.evaluation.tps.terminal_mala import terminal_be_log_accept
from tps_cofolding.physics.tilt import log_rn_increment


def test_log_accept_matches_joint_latent_formula() -> None:
    log_q_fwd = torch.tensor([1.5, 0.3], dtype=torch.float64)
    log_q_rev = torch.tensor([0.4, 0.8], dtype=torch.float64)
    log_rn_fwd = torch.tensor([0.05, -0.2], dtype=torch.float64)
    log_rn_rev = torch.tensor([-0.01, 0.1], dtype=torch.float64)
    factor = torch.tensor([math.exp(-0.3), math.exp(0.4)], dtype=torch.float64)
    got = terminal_be_log_accept(
        log_q_rev=log_q_rev,
        log_q_fwd=log_q_fwd,
        log_rn_rev=log_rn_rev,
        log_rn_fwd=log_rn_fwd,
        bias_accept_factor=factor,
    )
    expected = factor.log() + log_q_rev - log_q_fwd + log_rn_fwd - log_rn_rev
    torch.testing.assert_close(got, expected)


def test_newton_or_reactivity_failure_is_log_a_neg_inf() -> None:
    zeros = torch.zeros(3, dtype=torch.float64)
    ones = torch.ones(3, dtype=torch.float64)
    valid = torch.tensor([True, False, True])
    got = terminal_be_log_accept(
        log_q_rev=zeros,
        log_q_fwd=zeros,
        log_rn_rev=zeros,
        log_rn_fwd=zeros,
        bias_accept_factor=ones,
        valid=valid,
    )
    assert torch.isfinite(got[0])
    assert got[1] == float("-inf")
    assert torch.isfinite(got[2])


def test_batched_log_accept_matches_sequential() -> None:
    parts = {
        "log_q_rev": torch.randn(4, dtype=torch.float64),
        "log_q_fwd": torch.randn(4, dtype=torch.float64),
        "log_rn_rev": torch.randn(4, dtype=torch.float64),
        "log_rn_fwd": torch.randn(4, dtype=torch.float64),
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


def test_latent_rn_matches_closed_form_gaussian_ratio() -> None:
    dtype = torch.float64
    u = torch.tensor(
        [[[0.2, -0.1, 0.3], [0.0, 0.4, -0.2]]],
        dtype=dtype,
    )
    dW = torch.tensor(
        [[[0.5, -0.3, 0.1], [0.2, 0.1, -0.4]]],
        dtype=dtype,
    )
    q = 0.7
    got = local_feedback_log_rn(u, dW, q)
    expected = -(u * dW).sum(dim=(-2, -1)) / q + 0.5 * (u * u).sum(
        dim=(-2, -1)
    ) / q
    torch.testing.assert_close(got, expected)
    torch.testing.assert_close(got, log_rn_increment(u, dW, q))


def test_joint_acceptance_is_antisymmetric_when_forward_reverse_swap() -> None:
    q_ab = torch.tensor([-1.2, -0.7], dtype=torch.float64)
    q_ba = torch.tensor([-0.9, -1.1], dtype=torch.float64)
    rn_b = torch.tensor([0.4, -0.2], dtype=torch.float64)
    rn_a = torch.tensor([-0.1, 0.3], dtype=torch.float64)
    delta_v = torch.tensor([0.25, -0.35], dtype=torch.float64)

    log_ab = terminal_be_log_accept(
        log_q_rev=q_ba,
        log_q_fwd=q_ab,
        log_rn_rev=rn_a,
        log_rn_fwd=rn_b,
        bias_accept_factor=torch.exp(-delta_v),
    )
    log_ba = terminal_be_log_accept(
        log_q_rev=q_ab,
        log_q_fwd=q_ba,
        log_rn_rev=rn_b,
        log_rn_fwd=rn_a,
        bias_accept_factor=torch.exp(delta_v),
    )
    torch.testing.assert_close(log_ab + log_ba, torch.zeros_like(log_ab))


def test_omitting_latent_rn_changes_acceptance() -> None:
    q0 = torch.zeros(1, dtype=torch.float64)
    rn_fwd = torch.tensor([0.8], dtype=torch.float64)
    rn_rev = torch.tensor([-0.3], dtype=torch.float64)
    with_rn = terminal_be_log_accept(
        log_q_rev=q0,
        log_q_fwd=q0,
        log_rn_rev=rn_rev,
        log_rn_fwd=rn_fwd,
        bias_accept_factor=torch.ones_like(q0),
    )
    without_rn = terminal_be_log_accept(
        log_q_rev=q0,
        log_q_fwd=q0,
        log_rn_rev=q0,
        log_rn_fwd=q0,
        bias_accept_factor=torch.ones_like(q0),
    )
    assert not torch.allclose(with_rn, without_rn)

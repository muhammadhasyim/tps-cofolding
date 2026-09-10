"""Wall acceptance / evaluate must batch over ``(R, D)`` without a per-row loop.

``ScaledExploreBias.compute_acceptance_factor_batch`` and ``evaluate_batch``
used to fall back to a Python ``for i in range(R)`` loop over rows whenever
the wrapped :class:`CompositeBias` had static walls, calling the scalar
``OneSidedWallBias.compute_acceptance_factor`` / (nonexistent) ``.evaluate``
once per row. These tests pin down the vectorized replacement:
``OneSidedWallBias.compute_acceptance_factor_batch`` / ``evaluate_batch``
match ``R`` stacked scalar calls and do not `.item()` per row.
"""

from __future__ import annotations

import pytest
import torch

from tps_cofolding.evaluation.tps.replica_exchange import ScaledExploreBias
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.bias.walls import CompositeBias, OneSidedWallBias


def _wall(kind: str, *, at: float, kappa: float, cv_index: int = 0, kbt: float = 1.0) -> OneSidedWallBias:
    return OneSidedWallBias(cv_index=cv_index, at=at, kappa=kappa, kind=kind, kbt=kbt)


@pytest.mark.parametrize("kind", ["upper", "lower"])
def test_wall_batch_acceptance_matches_scalar_stack(kind: str) -> None:
    wall = _wall(kind, at=2.0, kappa=50.0, kbt=1.3)
    cv_old = torch.tensor([[0.0], [1.5], [3.0], [2.0]], dtype=torch.float64)
    cv_new = torch.tensor([[3.0], [2.5], [0.0], [2.0]], dtype=torch.float64)

    batched = wall.compute_acceptance_factor_batch(cv_old, cv_new)
    assert batched.shape == (4,)
    for i in range(4):
        scalar = wall.compute_acceptance_factor(cv_old[i], cv_new[i])
        assert float(batched[i]) == pytest.approx(float(scalar), rel=1e-10)


@pytest.mark.parametrize("kind", ["upper", "lower"])
def test_wall_evaluate_batch_matches_scalar_wall_energy(kind: str) -> None:
    wall = _wall(kind, at=1.0, kappa=20.0, cv_index=1)
    cv = torch.tensor([[0.0, 0.0], [0.0, 2.5], [0.0, -1.0], [0.0, 1.0]], dtype=torch.float64)

    batched = wall.evaluate_batch(cv)
    assert batched.shape == (4,)
    for i in range(4):
        expected = wall.wall_energy(float(cv[i, 1]))
        assert float(batched[i]) == pytest.approx(expected, rel=1e-10)


def _make_opes(ndim: int = 1) -> TorchOPESBias:
    return TorchOPESBias(ndim=ndim, kbt=1.0, biasfactor=10.0, fixed_sigma=0.1, device="cpu")


def test_scaled_explore_bias_wall_acceptance_batch_matches_per_row_loop() -> None:
    """The vectorized wall path must match what the old per-row loop computed."""
    main = _make_opes()
    for i, c in enumerate([0.1, 0.4, 0.7]):
        main.update(torch.tensor([c], dtype=torch.float64), mc_step=i + 1)
    wall = _wall("upper", at=0.5, kappa=30.0, kbt=main.kbt)
    composite = CompositeBias(main=main, walls=[wall], cv_names=("x",), main_ndim=1)
    scaled = ScaledExploreBias(composite, bias_scale=2.0)

    cv_old = torch.tensor([[0.1], [0.6], [0.9]], dtype=torch.float64)
    cv_new = torch.tensor([[0.9], [0.2], [0.1]], dtype=torch.float64)

    batched = scaled.compute_acceptance_factor_batch(cv_old, cv_new)
    assert batched.shape == (3,)
    for i in range(3):
        expected = wall.compute_acceptance_factor(cv_old[i], cv_new[i]) * (
            main.compute_acceptance_factor_batch(cv_old[i : i + 1], cv_new[i : i + 1])[0] ** 2.0
        )
        assert float(batched[i]) == pytest.approx(float(expected), rel=1e-5)


def test_scaled_explore_bias_evaluate_batch_adds_wall_energy_without_row_loop() -> None:
    main = _make_opes()
    for i, c in enumerate([0.1, 0.4, 0.7]):
        main.update(torch.tensor([c], dtype=torch.float64), mc_step=i + 1)
    wall = _wall("upper", at=0.5, kappa=30.0, kbt=main.kbt)
    composite = CompositeBias(main=main, walls=[wall], cv_names=("x",), main_ndim=1)
    scaled = ScaledExploreBias(composite, bias_scale=2.0)

    cv = torch.tensor([[0.1], [0.6], [0.9]], dtype=torch.float64)
    val = scaled.evaluate_batch(cv)
    assert val.shape == (3,)
    for i in range(3):
        expected_main = float(main.evaluate_batch(cv[i : i + 1])[0]) * 2.0
        expected_wall = wall.wall_energy(float(cv[i, 0]))
        assert float(val[i]) == pytest.approx(expected_main + expected_wall, rel=1e-5)


def _count_item_calls(fn) -> tuple[object, int]:
    item_calls = 0
    original_item = torch.Tensor.item

    def counting_item(self: torch.Tensor) -> float:
        nonlocal item_calls
        item_calls += 1
        return original_item(self)

    torch.Tensor.item = counting_item  # type: ignore[method-assign]
    try:
        result = fn()
    finally:
        torch.Tensor.item = original_item  # type: ignore[method-assign]
    return result, item_calls


def test_wall_batch_acceptance_has_no_per_row_item_calls() -> None:
    wall = _wall("upper", at=2.0, kappa=50.0, kbt=1.0)
    cv_old = torch.rand(64, 1, dtype=torch.float64)
    cv_new = torch.rand(64, 1, dtype=torch.float64)

    _, item_calls = _count_item_calls(
        lambda: wall.compute_acceptance_factor_batch(cv_old, cv_new),
    )
    assert item_calls == 0

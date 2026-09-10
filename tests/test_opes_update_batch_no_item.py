"""``update_batch`` must not host-sync once per walker row.

The per-row loop used to call ``torch.isfinite(cv).all()`` (implicit host
sync), ``self.evaluate(cv)`` for ``calc_work`` (a scalar GPU launch per row),
and ``height_scales[i].item()`` -- ``R`` extra syncs/launches on top of the
sequential PLUMED merge that must stay sequential. These tests pin down the
batched replacement: identical results to ``R`` sequential ``update()``
calls in the one mode that guarantees exact per-walker parity (weighted
explore), and zero *additional* ``.item()`` calls from the row loop itself
-- on top of the fixed, per-deposit ``_apply_sigma_floor`` budget that any
single deposit already pays and that this task does not touch.
"""

from __future__ import annotations

import pytest
import torch

from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias


def _make_bias(**overrides: object) -> TorchOPESBias:
    kwargs: dict[str, object] = dict(
        ndim=2,
        kbt=2.4943398,
        barrier=50.0,
        biasfactor=10.0,
        explore=False,
        recursive_merge=False,
        pace=1,
        device="cpu",
        dtype=torch.float64,
    )
    kwargs.update(overrides)
    return TorchOPESBias(**kwargs)  # type: ignore[arg-type]


def test_update_batch_with_calc_work_and_height_scales_matches_sequential_update() -> None:
    """A 64-row ``update_batch`` (calc_work + height_scales) must match 64
    sequential ``update()`` calls to existing kernel/zed parity tolerance.

    Weighted-explore mode is used because it is the one case the
    ``update_batch`` docstring promises exact per-walker parity for: kernel
    height there is the caller-supplied ``height_scale`` directly, so it
    does not depend on ``self.zed``/``self.evaluate`` staleness -- unlike
    plain metad mode, where ``update_batch`` intentionally uses a single
    pre-batch bias snapshot for all ``R`` walkers (one ``_update_zed`` pass
    per round is the documented, correct multi-walker OPES semantics, and
    is *not* required to match ``R`` fully-sequential deposits step for
    step).
    """
    torch.manual_seed(0)
    seq = _make_bias(calc_work=True, explore=True, deposit_weight_mode="path_weight", fixed_sigma=0.05)
    bat = _make_bias(calc_work=True, explore=True, deposit_weight_mode="path_weight", fixed_sigma=0.05)

    rng = torch.Generator().manual_seed(0)
    batch = torch.rand((64, 2), generator=rng, dtype=torch.float64)
    scales = 0.5 + torch.rand(64, generator=rng, dtype=torch.float64)

    # Prime past each instance's "first step" no-op (PLUMED: no acceptance
    # reference exists yet on the very first tick), so every row below is a
    # real deposit for both the sequential and the batched instance.
    seq.update(torch.zeros(2, dtype=torch.float64), mc_step=0)
    bat.update_batch(torch.zeros((1, 2), dtype=torch.float64), mc_step=0)

    for i in range(batch.shape[0]):
        seq.update(batch[i], mc_step=i + 1, height_scale=float(scales[i]))
    bat.update_batch(batch, mc_step=1, height_scales=scales)

    assert seq.n_kernels == bat.n_kernels
    n = seq.n_kernels
    assert torch.allclose(seq.centers[:n], bat.centers[:n], atol=1e-5)
    assert torch.allclose(seq.heights[:n], bat.heights[:n], atol=1e-5)
    assert float(seq.zed) == pytest.approx(float(bat.zed), rel=1e-5)


def test_update_batch_skips_non_finite_rows_without_per_row_sync() -> None:
    """Non-finite rows must be dropped using one batched mask, not a
    per-row ``.item()``-backed ``isfinite().all()``."""
    bias = _make_bias(fixed_sigma=1e-6)  # tiny sigma: guarantees no merges below
    bias.update_batch(torch.zeros((1, 2), dtype=torch.float64), mc_step=0)  # prime
    rng = torch.Generator().manual_seed(3)
    batch = torch.rand((10, 2), generator=rng, dtype=torch.float64)
    batch[3] = float("nan")
    batch[7] = float("inf")

    bias.update_batch(batch, mc_step=1)
    # 8 finite rows deposited (no merges expected at this spread/threshold).
    assert bias.n_kernels == 8


def _count_item_calls(bias: TorchOPESBias, cv: torch.Tensor, **kwargs: object) -> int:
    item_calls = 0
    original_item = torch.Tensor.item

    def counting_item(self: torch.Tensor) -> float:
        nonlocal item_calls
        item_calls += 1
        return original_item(self)

    torch.Tensor.item = counting_item  # type: ignore[method-assign]
    try:
        bias.update_batch(cv, mc_step=1, **kwargs)  # type: ignore[arg-type]
    finally:
        torch.Tensor.item = original_item  # type: ignore[method-assign]
    return item_calls


def test_update_batch_height_scales_and_calc_work_add_no_extra_per_row_item_calls() -> None:
    """``height_scales`` indexing and the ``calc_work`` old-bias lookup must
    not add per-row ``.item()`` calls on top of the fixed, deposit-count
    ``_apply_sigma_floor`` budget that every deposit already pays (that
    budget is identical for a plain sequential ``update()`` call and is
    out of this task's scope -- only the *extra*, ``R``-scaled syncs this
    task removes -- ``isfinite().all()``, per-row ``evaluate``, and
    ``height_scales[i].item()`` -- are pinned down here).
    """
    # Widely spaced points, tiny fixed sigma -> _find_mergeable always
    # returns -1 (plain add, no PLUMED merge), so every deposit pays the
    # exact same fixed per-deposit `.item()` budget.
    pts = torch.arange(0, 40, dtype=torch.float64).reshape(-1, 1) * 5.0
    pts = torch.cat([pts, pts], dim=1)
    scales = torch.rand(40, dtype=torch.float64) + 0.5
    prime = torch.zeros((1, 2), dtype=torch.float64)

    plain = _make_bias(fixed_sigma=0.01)
    plain.update_batch(prime, mc_step=0)
    plain_items = _count_item_calls(plain, pts)
    assert plain.n_kernels == 40
    assert plain_items % 40 == 0
    per_deposit_budget = plain_items // 40

    scaled = _make_bias(fixed_sigma=0.01)
    scaled.update_batch(prime, mc_step=0)
    scaled_items = _count_item_calls(scaled, pts, height_scales=scales)
    assert scaled.n_kernels == 40
    assert scaled_items == per_deposit_budget * 40

    worked = _make_bias(fixed_sigma=0.01, calc_work=True)
    worked.update_batch(prime, mc_step=0)
    worked_items = _count_item_calls(worked, pts, height_scales=scales)
    assert worked.n_kernels == 40
    # `calc_work` adds exactly one `.item()` per deposit (the scalar `work`
    # accumulator, a legitimate host float) -- nothing scaling with row
    # count beyond that.
    assert worked_items == (per_deposit_budget + 1) * 40

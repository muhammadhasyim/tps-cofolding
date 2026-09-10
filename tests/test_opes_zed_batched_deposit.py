"""``_update_zed`` is a single full O(N^2) recompute; no incremental host-sync path.

An earlier incremental ``delta_kernels_``-style Zed update (ported from PLUMED)
was deleted outright rather than vectorized: it ran as a per-kernel Python
``.item()`` loop (the deposit-phase host-sync storm that stalled MW rounds at
6-10 minutes), and a brute-force cross-check showed it also silently drifts
from the true value whenever a deposit merges into an existing kernel. These
tests pin down the replacement: one batched recompute, correct for both
sequential single-walker deposits and multi-walker batched deposits, with
zero ``.item()`` calls inside ``_update_zed`` itself.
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
    )
    kwargs.update(overrides)
    return TorchOPESBias(**kwargs)  # type: ignore[arg-type]


def test_update_zed_matches_brute_force_after_sequential_deposits_with_merges() -> None:
    """Sequential ``update()`` calls (including merges) must match a
    from-scratch brute-force recompute of Z over the final kernel bank."""
    bias = _make_bias()
    rng = torch.Generator().manual_seed(0)
    seeds = torch.rand((80, 2), generator=rng, dtype=torch.float64)
    for i, cv in enumerate(seeds):
        bias.update(cv, mc_step=i + 2)

    zed_live = float(bias.zed.detach())

    n = bias.n_kernels
    c = bias._active_centers()
    s = bias._active_sigmas()
    h = bias._active_heights()
    delta = (c.unsqueeze(1) - c.unsqueeze(0)) / s.unsqueeze(0)
    norm2 = (delta * delta).sum(dim=2)
    mask = (norm2 < bias.cutoff2).to(bias.dtype)
    gauss = (torch.exp(-0.5 * norm2) - bias.cutoff_value) * mask
    sum_uprob = (gauss * h.unsqueeze(0)).sum(dim=1).sum()
    zed_brute = float((sum_uprob / bias.kde_norm / n).detach())

    assert zed_live == pytest.approx(zed_brute, rel=1.0e-9, abs=1.0e-12)


def test_update_zed_matches_forced_recompute_after_batched_deposit() -> None:
    """A batched multi-walker deposit's single ``_update_zed`` pass must
    equal an independent recompute call over the same final kernel bank."""
    bias = _make_bias()
    rng = torch.Generator().manual_seed(0)
    seeds = torch.rand((80, 2), generator=rng, dtype=torch.float64)
    for i, cv in enumerate(seeds):
        bias.update(cv, mc_step=i + 2)
    batch = torch.rand((40, 2), generator=rng, dtype=torch.float64)
    scales = torch.rand(40, generator=rng, dtype=torch.float64)
    bias.update_batch(batch, mc_step=100, height_scales=scales)

    zed_live = float(bias.zed.detach())
    bias._update_zed()
    zed_recomputed = float(bias.zed.detach())

    assert zed_live == pytest.approx(zed_recomputed, rel=1.0e-9, abs=1.0e-12)


def test_update_zed_has_no_item_calls() -> None:
    """The batched O(N^2) refresh must not sync per-kernel via ``.item()``."""
    bias = _make_bias()
    rng = torch.Generator().manual_seed(2)
    seeds = torch.rand((80, 2), generator=rng, dtype=torch.float64)
    for i, cv in enumerate(seeds[:-1]):
        bias.update(cv, mc_step=i + 2)

    # Deposit one more kernel without letting `update()` also call
    # `_update_zed()`, so we can isolate and count host syncs inside it.
    cv = bias._cv_tensor(seeds[-1])
    bias._deposit_kernel_at(cv, update_zed=False)
    assert bias.n_kernels > 1

    item_calls = 0
    original_item = torch.Tensor.item

    def counting_item(self: torch.Tensor) -> float:
        nonlocal item_calls
        item_calls += 1
        return original_item(self)

    torch.Tensor.item = counting_item  # type: ignore[method-assign]
    try:
        bias._update_zed()
    finally:
        torch.Tensor.item = original_item  # type: ignore[method-assign]

    assert item_calls == 0

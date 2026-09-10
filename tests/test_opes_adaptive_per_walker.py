"""Per-walker adaptive σ: Welford is a time series, not the MW ensemble diameter."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.bias.opes_postprocess.state_io import dump_plumed_state


def _mw_adaptive(*, n_walkers: int = 10, stride: int = 10) -> TorchOPESBias:
    return TorchOPESBias(
        ndim=2,
        kbt=2.4943398,
        barrier=250.0,
        biasfactor=50.0,
        explore=True,
        adaptive_sigma=True,
        adaptive_sigma_stride=stride,
        sigma_min=[0.01, 0.01],
        # High ceiling so a clamp cannot hide a shared-Welford blowup.
        sigma_max=[1.0, 1.0],
        recursive_merge=False,
        pace=1,
        num_walkers=n_walkers,
        device="cpu",
    )


def _parked_cvs(n_walkers: int) -> torch.Tensor:
    return torch.tensor(
        [[0.10 * float(i), 0.09] for i in range(n_walkers)],
        dtype=torch.float64,
    )


def test_cross_walker_spread_does_not_set_sigma() -> None:
    """10 walkers parked at different CVs, each constant in time → σ at floor."""
    n_walkers = 10
    bias = _mw_adaptive(n_walkers=n_walkers)
    parked = _parked_cvs(n_walkers)
    for step in range(1, 40):
        bias.update_batch(parked, mc_step=step)

    assert bias.n_kernels > 1
    assert float(bias.sigmas[: bias.n_kernels].max()) <= 0.01 + 1e-6
    for walker_idx in range(n_walkers):
        sigma = bias._deposition_sigma(walker_idx=walker_idx)
        assert float(sigma.max()) <= 0.01 + 1e-6


def test_per_walker_sigma_tracks_own_time_series() -> None:
    """Walker 0 oscillates; walker 1 is still → only walker 0 has large σ."""
    bias = _mw_adaptive(n_walkers=2, stride=8)
    still = torch.tensor([0.80, 0.09], dtype=torch.float64)
    for step in range(1, 40):
        osc = 0.04 * (1.0 if step % 2 == 0 else -1.0)
        cvs = torch.stack(
            [
                torch.tensor([0.20 + osc, 0.09], dtype=torch.float64),
                still,
            ],
            dim=0,
        )
        bias.update_batch(cvs, mc_step=step, walker_ids=[0, 1])

    sigma0 = bias._deposition_sigma(walker_idx=0)
    sigma1 = bias._deposition_sigma(walker_idx=1)
    assert float(sigma0[0]) > 2.0 * float(sigma1[0])
    assert float(sigma1.max()) <= 0.01 + 1e-6


def test_ten_walker_first_deposit_scales_each_av_m2_once() -> None:
    """biasfactor applied once per walker, not once globally across the batch."""
    n_walkers = 10
    bias = _mw_adaptive(n_walkers=n_walkers, stride=6)
    parked = _parked_cvs(n_walkers)
    # Tiny temporal jiggle so each walker's M2 is nonzero before the first deposit.
    step = 1
    while bias.n_kernels == 0:
        jiggle = 0.002 * ((-1.0) ** step)
        cvs = parked + torch.tensor([jiggle, 0.0], dtype=torch.float64)
        m2_before = bias.av_M2.detach().clone()
        bias.update_batch(cvs, mc_step=step)
        step += 1
        if step > 80:
            raise AssertionError("warmup never ended")
        if bias.n_kernels == 0:
            continue
        assert bias.av_M2.ndim == 2
        assert tuple(bias.av_M2.shape) == (n_walkers, 2)
        applied = bias._av_m2_biasfactor_applied
        assert len(applied) == n_walkers
        assert all(bool(flag) for flag in applied)
        ratio = (bias.av_M2 / m2_before.clamp(min=1e-30)).max().item()
        assert ratio < float(bias.biasfactor) * 4.0
        # A second deposit must not multiply av_M2 by biasfactor again.
        m2_after_first = bias.av_M2.detach().clone()
        cvs2 = parked + torch.tensor([0.002 * ((-1.0) ** step), 0.0], dtype=torch.float64)
        bias.update_batch(cvs2, mc_step=step)
        second_ratio = (bias.av_M2 / m2_after_first.clamp(min=1e-30)).max().item()
        assert second_ratio < 4.0
        return


def test_notify_discontinuity_does_not_inflate_m2() -> None:
    """An accepted path swap recenters walker 0; the 1 nm jump stays out of M2."""
    bias = _mw_adaptive(n_walkers=2, stride=6)
    still = torch.tensor([0.20, 0.09], dtype=torch.float64)
    for step in range(1, 20):
        jiggle = 0.002 * (1.0 if step % 2 == 0 else -1.0)
        cvs = torch.stack(
            [
                torch.tensor([0.20 + jiggle, 0.09], dtype=torch.float64),
                still,
            ],
            dim=0,
        )
        bias.update_batch(cvs, mc_step=step, walker_ids=[0, 1])

    m2_before = float(bias.av_M2[0, 0].item())
    jumped = torch.stack(
        [
            torch.tensor([1.20, 0.09], dtype=torch.float64),
            still,
        ],
        dim=0,
    )
    bias.notify_walker_discontinuity(0)
    bias.update_batch(jumped, mc_step=20, walker_ids=[0, 1])
    m2_after = float(bias.av_M2[0, 0].item())
    assert m2_after - m2_before < 0.05
    assert abs(float(bias.av_cv[0, 0].item()) - 1.20) < 0.05


def test_per_walker_adaptive_state_roundtrip() -> None:
    """Checkpoint keeps (W, D) Welford rows and per-walker counters."""
    bias = _mw_adaptive(n_walkers=3, stride=6)
    parked = _parked_cvs(3)
    for step in range(1, 16):
        jiggle = 0.002 * ((-1.0) ** step)
        bias.update_batch(parked + torch.tensor([jiggle, 0.0], dtype=torch.float64), mc_step=step)

    state = bias.state_dict()
    assert len(state["av_cv"]) == 3
    assert len(state["av_cv"][0]) == 2
    assert state["adaptive_counter"] == list(bias._adaptive_counter)
    restored = TorchOPESBias.from_state_dict(state)
    assert restored.num_walkers == 3
    assert restored.av_M2.shape == (3, 2)
    torch.testing.assert_close(restored.av_cv, bias.av_cv)
    torch.testing.assert_close(restored.av_M2, bias.av_M2)
    assert restored._adaptive_counter == list(bias._adaptive_counter)
    assert restored._av_m2_biasfactor_applied == list(bias._av_m2_biasfactor_applied)


def test_old_1d_adaptive_state_loads_into_walker_0() -> None:
    """Legacy scalar / 1-D Welford fields populate walker 0 only."""
    bias = _mw_adaptive(n_walkers=4, stride=6)
    state = bias.state_dict()
    state["av_cv"] = [0.55, 0.09]
    state["av_M2"] = [1.25, 0.04]
    state["adaptive_counter"] = 17
    state["av_m2_biasfactor_applied"] = True
    restored = TorchOPESBias.from_state_dict(state)
    assert restored.num_walkers == 4
    assert restored.av_cv[0].tolist() == pytest.approx([0.55, 0.09])
    assert restored.av_M2[0].tolist() == pytest.approx([1.25, 0.04])
    assert restored._adaptive_counter[0] == 17
    assert restored._adaptive_counter[1:] == [0, 0, 0]
    assert restored._av_m2_biasfactor_applied[0] is True
    assert restored._av_m2_biasfactor_applied[1:] == [False, False, False]
    assert torch.count_nonzero(restored.av_cv[1:]) == 0


def test_plumed_state_exports_walker_0(tmp_path: Path) -> None:
    """PLUMED STATE writes walker-0 av_cv / av_M2 / adaptive_counter."""
    bias = _mw_adaptive(n_walkers=2, stride=4)
    bias.av_cv[0] = torch.tensor([0.33, 0.11], dtype=torch.float64)
    bias.av_cv[1] = torch.tensor([9.0, 9.0], dtype=torch.float64)
    bias.av_M2[0] = torch.tensor([0.02, 0.01], dtype=torch.float64)
    bias._adaptive_counter[0] = 12
    bias._adaptive_counter[1] = 99
    path = tmp_path / "state"
    dump_plumed_state(bias, path, cv_names=["rmsd", "pocket"])
    text = path.read_text(encoding="utf-8")
    assert "#! SET adaptive_counter 12" in text
    assert "#! SET av_cv_rmsd 0.33" in text
    assert "#! SET av_M2_rmsd 0.02" in text
    assert "9" not in text.split("av_cv_rmsd")[1][:20]

"""Workstream B bugs 4, 7, 8, 10: TorchOPESBias periodic merge, cap, serialize."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias


def test_raw_kde_respects_cv_period_single_point() -> None:
    bias = TorchOPESBias(
        ndim=1,
        kbt=1.0,
        barrier=5.0,
        biasfactor=10.0,
        cv_period=2 * math.pi,
        device="cpu",
    )
    center = torch.tensor([0.1], dtype=torch.float64)
    sigma = torch.tensor([0.2], dtype=torch.float64)
    bias._add_kernel(center, sigma, 1.0)

    cv_near_wrap = torch.tensor([2 * math.pi - 0.05], dtype=torch.float64)
    raw_periodic = bias._raw_kde(cv_near_wrap)
    saved_period = bias.cv_period
    bias.cv_period = None
    raw_naive = bias._raw_kde(cv_near_wrap)
    bias.cv_period = saved_period
    assert float(raw_periodic) > float(raw_naive)
    assert float(raw_naive) == pytest.approx(0.0, abs=1e-12)
    assert float(raw_periodic) > 0.5


def test_find_mergeable_uses_min_image_with_cv_period() -> None:
    bias = TorchOPESBias(
        ndim=1,
        kbt=1.0,
        barrier=5.0,
        biasfactor=10.0,
        compression_threshold=2.0,
        cv_period=2 * math.pi,
        device="cpu",
    )
    c0 = torch.tensor([0.05], dtype=torch.float64)
    s0 = torch.tensor([0.5], dtype=torch.float64)
    bias._add_kernel(c0, s0, 1.0)

    c_wrap = torch.tensor([2 * math.pi - 0.05], dtype=torch.float64)
    s_wrap = torch.tensor([0.5], dtype=torch.float64)
    idx = bias._find_mergeable(c_wrap, s_wrap)
    assert idx == 0


def test_update_applies_max_bias_height_kbt_cap() -> None:
    bias = TorchOPESBias(
        ndim=1,
        kbt=2.0,
        barrier=5.0,
        biasfactor=10.0,
        max_bias_height_kbt=0.01,
        fixed_sigma=0.1,
        device="cpu",
    )
    cv = torch.tensor([0.0], dtype=torch.float64)
    bias.update(cv, 1)  # PLUMED skips first update
    bias.update(cv, 2)
    assert float(bias._active_heights()[0]) <= 0.01 * 2.0 + 1e-12


def test_save_load_state_includes_no_zed_cv_period_nlist(tmp_path: Path) -> None:
    bias = TorchOPESBias(
        ndim=2,
        kbt=1.5,
        barrier=4.0,
        biasfactor=9.0,
        no_zed=True,
        cv_period=[math.pi, math.pi],
        nlist_distance=2.5,
        device="cpu",
    )
    cv = torch.tensor([0.1, -0.2], dtype=torch.float64)
    bias.update(cv, 1)  # first-step skip
    bias.update(cv, 2)

    path = tmp_path / "state.json"
    bias.save_state(path)
    payload = json.loads(path.read_text())
    assert payload["no_zed"] is True
    assert payload["cv_period"] == pytest.approx([math.pi, math.pi])
    assert payload["nlist_distance"] == pytest.approx(2.5)

    restored = TorchOPESBias.load_state(path, device="cpu")
    assert restored.no_zed is True
    assert restored.cv_period is not None
    assert restored.cv_period.tolist() == pytest.approx([math.pi, math.pi])
    assert restored.nlist_distance == pytest.approx(2.5)


def test_last_accepted_cv_only_on_accepted_moves() -> None:
    bias = TorchOPESBias(ndim=1, kbt=1.0, device="cpu")
    cv_old = torch.tensor([0.0], dtype=torch.float64)
    cv_new = torch.tensor([1.0], dtype=torch.float64)

    bias.update(cv_old, 1, accepted=False)
    assert bias.last_accepted_cv is None

    bias.update(cv_new, 2, accepted=True)
    assert bias.last_accepted_cv is not None
    assert bias.last_accepted_cv.tolist() == pytest.approx([1.0])

    bias.update(cv_old, 3, accepted=False)
    assert bias.last_accepted_cv.tolist() == pytest.approx([1.0])

"""Zed / rct plateau freeze for OPES Explore."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tps_cofolding.evaluation.tps.fes_box_occupancy import current_update_until
from tps_cofolding.evaluation.tps.opes_convergence_freeze import (
    ConvergenceSample,
    OpesConvergenceFreezeConfig,
    OpesConvergenceFreezeHooks,
    apply_convergence_freeze_if_ready,
    parse_opes_convergence_freeze_config,
    series_is_plateau,
    snapshot_convergence_sample,
    sync_opes_convergence_freeze,
)
from tps_cofolding.evaluation.tps.replica_exchange import ScaledExploreBias
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias


def test_series_is_plateau_rejects_short_or_drifting_windows() -> None:
    assert not series_is_plateau([1.0, 1.0], min_points=4, tol=0.05, mode="relative")
    rising = [10.0 + 0.5 * i for i in range(8)]
    assert not series_is_plateau(rising, min_points=4, tol=0.05, mode="relative")
    flat = [2.0 + 1e-4 * i for i in range(8)]
    assert series_is_plateau(flat, min_points=4, tol=0.05, mode="relative")


def test_series_is_plateau_uses_log10_for_zed() -> None:
    # Factor-of-two drift is ~0.3 decades, above the default zed window.
    drifting = [1.0e-80 * (1.0 + 0.15 * i) for i in range(8)]
    assert not series_is_plateau(drifting, min_points=4, tol=0.05, mode="log10")
    flat_log = [3.2e-80 * (1.0 + 0.01 * i) for i in range(8)]
    assert series_is_plateau(flat_log, min_points=4, tol=0.05, mode="log10")


def test_parse_convergence_freeze_defaults_to_zed_and_rct() -> None:
    campaign = {
        "study": {
            "opes_convergence_freeze": {"enabled": True},
        }
    }
    cfg = parse_opes_convergence_freeze_config(campaign)
    assert cfg is not None
    assert cfg.observables == ("zed", "rct")
    assert cfg.combine == "all"
    assert cfg.window == 20
    assert cfg.min_rounds == 400
    assert cfg.min_kernels == 20
    assert parse_opes_convergence_freeze_config({"study": {}}) is None


def _shared_stack(*, update_until: int | None = None, n_kernels: int = 24) -> list[ScaledExploreBias]:
    inner = TorchOPESBias(
        ndim=1,
        kbt=2.5,
        barrier=50.0,
        biasfactor=10.0,
        explore=True,
        fixed_sigma=torch.tensor([0.05]),
        pace=1,
        update_until=update_until,
        compression_threshold=0.0,
        device="cpu",
        dtype=torch.float64,
    )
    # Force a kernel count without running deposits: tests only read n_kernels.
    inner.n_kernels = int(n_kernels)
    inner._has_kernels = n_kernels > 0
    inner.zed = torch.tensor(1.0e-8, dtype=torch.float64)
    inner.counter = 100
    inner.sum_weights = torch.tensor(50.0, dtype=torch.float64)
    return [ScaledExploreBias(inner, bias_scale=s) for s in (1.0, 1.3)]


def _flat_history(*, n: int = 20, start_round: int = 200) -> list[ConvergenceSample]:
    return [
        ConvergenceSample(round=start_round + 10 * i, zed=1.0e-8, rct=2.50, n_kernels=24)
        for i in range(n)
    ]


def test_snapshot_reads_shared_explore_zed_and_rct() -> None:
    biases = _shared_stack()
    sample = snapshot_convergence_sample(biases, completed_round=400)
    assert sample is not None
    assert sample.round == 400
    assert sample.n_kernels == 24
    assert sample.zed == pytest.approx(1.0e-8)
    assert sample.rct == pytest.approx(float(biases[0].inner.rct.item()))


def test_convergence_freeze_waits_for_window_and_min_rounds() -> None:
    biases = _shared_stack()
    cfg = OpesConvergenceFreezeConfig(enabled=True, window=8, min_rounds=400, min_kernels=10)
    short = _flat_history(n=4, start_round=200)
    assert not apply_convergence_freeze_if_ready(
        biases, completed_round=230, history=short, config=cfg
    )
    early = _flat_history(n=20, start_round=10)
    assert not apply_convergence_freeze_if_ready(
        biases, completed_round=200, history=early, config=cfg
    )
    assert current_update_until(biases) is None


def test_convergence_freeze_latches_when_zed_or_rct_plateaus() -> None:
    biases = _shared_stack()
    cfg = OpesConvergenceFreezeConfig(enabled=True, window=8, min_rounds=200, min_kernels=10)
    history = _flat_history(n=8, start_round=200)
    assert apply_convergence_freeze_if_ready(
        biases, completed_round=270, history=history, config=cfg
    )
    assert current_update_until(biases) == 270
    assert not apply_convergence_freeze_if_ready(
        biases, completed_round=280, history=history, config=cfg
    )


def test_convergence_freeze_ignores_zed_drift_if_only_rct_is_flat() -> None:
    biases = _shared_stack()
    cfg = OpesConvergenceFreezeConfig(
        enabled=True,
        window=8,
        min_rounds=200,
        min_kernels=10,
        combine="any",
    )
    history = [
        ConvergenceSample(
            round=200 + 10 * i,
            zed=1.0e-80 * (2.0**i),
            rct=2.50,
            n_kernels=24,
        )
        for i in range(8)
    ]
    assert apply_convergence_freeze_if_ready(
        biases, completed_round=270, history=history, config=cfg
    )


def test_convergence_all_requires_both_observables() -> None:
    biases = _shared_stack()
    cfg = OpesConvergenceFreezeConfig(
        enabled=True,
        window=8,
        min_rounds=200,
        min_kernels=10,
        combine="all",
    )
    history = [
        ConvergenceSample(
            round=200 + 10 * i,
            zed=1.0e-80 * (2.0**i),
            rct=2.50,
            n_kernels=24,
        )
        for i in range(8)
    ]
    assert not apply_convergence_freeze_if_ready(
        biases, completed_round=270, history=history, config=cfg
    )


def test_sync_and_hook_persist_history(tmp_path: Path) -> None:
    biases = _shared_stack()
    cfg = OpesConvergenceFreezeConfig(
        enabled=True,
        window=4,
        min_rounds=40,
        min_kernels=10,
        check_interval=10,
        combine="any",
    )
    history = _flat_history(n=3, start_round=10)
    report = sync_opes_convergence_freeze(
        explore_biases=biases,
        completed_round=40,
        config=cfg,
        history=history,
        output_dir=tmp_path,
        checkpoint_dir=tmp_path / "ckpt",
    )
    assert report.frozen is True
    payload = (tmp_path / "opes_convergence.json").read_text(encoding="utf-8")
    assert '"frozen": true' in payload
    assert (tmp_path / "ckpt" / "opes_convergence.json").is_file()

    class _State:
        completed_round = 10

    hooks = OpesConvergenceFreezeHooks(cfg, _shared_stack(), tmp_path / "hook")
    hooks.after_round(_State(), rng=None)
    assert (tmp_path / "hook" / "opes_convergence.json").is_file()

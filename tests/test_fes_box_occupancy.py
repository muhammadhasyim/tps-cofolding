"""1D FES-box occupancy and occupancy-triggered OPES freeze."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tps_cofolding.enhanced.opes.occupancy_freeze import (
    OccupancyFreezeConfig,
    OccupancyFreezeHooks,
    apply_occupancy_freeze_if_ready,
    current_update_until,
    fes_box_bin_occupancy,
    occupancy_from_samples,
    parse_occupancy_freeze_config,
    sync_occupancy_freeze,
)
from tps_cofolding.tps.samples import Replica0Sample, ReplicaCVSample
from tps_cofolding.enhanced.opes.scaled_explore import ScaledExploreBias
from tps_cofolding.enhanced.opes.bias import TorchOPESBias


def test_empty_occupancy_is_zero() -> None:
    assert fes_box_bin_occupancy([], grid_min=0.0, grid_max=1.0, n_bins=20) == 0.0


def test_two_endpoints_occupy_two_of_twenty_bins() -> None:
    occ = fes_box_bin_occupancy([0.0, 1.0], grid_min=0.0, grid_max=1.0, n_bins=20)
    assert occ == pytest.approx(0.10)


def test_bin_centers_fill_the_box() -> None:
    edges = np.linspace(0.0, 1.0, 21)
    centers = 0.5 * (edges[:-1] + edges[1:])
    assert fes_box_bin_occupancy(centers, grid_min=0.0, grid_max=1.0, n_bins=20) == 1.0


def test_outliers_outside_box_do_not_inflate_occupancy() -> None:
    # Span would look complete; occupancy of the declared box is still zero.
    occ = fes_box_bin_occupancy([-10.0, 100.0], grid_min=0.0, grid_max=1.0, n_bins=20)
    assert occ == 0.0


def _r0(*cvs: float) -> list[Replica0Sample]:
    return [
        Replica0Sample(mc_step=i, cv=(float(x), 0.0), explore_bias_kbt=0.0)
        for i, x in enumerate(cvs, start=1)
    ]


def _all(pairs: list[tuple[int, float]]) -> list[ReplicaCVSample]:
    return [
        ReplicaCVSample(
            replica_idx=int(idx),
            mc_step=i,
            cv=(float(x), 0.0),
            explore_bias_kbt=0.0,
        )
        for i, (idx, x) in enumerate(pairs, start=1)
    ]


def test_occupancy_from_samples_splits_r0_and_all_rung() -> None:
    report = occupancy_from_samples(
        _r0(0.0, 1.0),
        _all([(0, 0.0), (0, 1.0), (1, 0.25), (1, 0.5), (2, 0.75)]),
        grid_min=0.0,
        grid_max=1.0,
        n_bins=20,
    )
    assert report.r0_occupancy == pytest.approx(0.10)
    assert report.all_rung_occupancy > report.r0_occupancy
    assert report.n_r0 == 2
    assert report.n_all == 5


def test_parse_occupancy_freeze_reads_the_campaign_threshold(monkeypatch) -> None:
    monkeypatch.setenv("OCCUPANCY_R0_THRESHOLD", "0.25")  # the former override; no longer read
    campaign = {
        "study": {
            "fes": {"grid_min": 0.0, "grid_max": 5.0},
            "occupancy_freeze": {
                "enabled": True,
                "n_bins": 20,
                "r0_threshold": 0.50,
                "check_interval": 10,
            },
        }
    }
    cfg = parse_occupancy_freeze_config(campaign)
    assert cfg is not None
    assert cfg.r0_threshold == pytest.approx(0.50)
    assert cfg.grid_max == pytest.approx(5.0)
    assert parse_occupancy_freeze_config({"study": {}}) is None


def _shared_stack(*, update_until: int | None = None) -> list[ScaledExploreBias]:
    inner = TorchOPESBias(
        ndim=1,
        kbt=1.0,
        barrier=5.0,
        biasfactor=5.0,
        explore=True,
        fixed_sigma=torch.tensor([0.05]),
        pace=1,
        update_until=update_until,
        compression_threshold=0.0,
        device="cpu",
        dtype=torch.float64,
    )
    return [ScaledExploreBias(inner, bias_scale=s) for s in (1.0, 1.3)]


def test_occupancy_below_threshold_does_not_freeze() -> None:
    biases = _shared_stack(update_until=None)
    report = occupancy_from_samples(
        _r0(0.0, 1.0), None, grid_min=0.0, grid_max=1.0, n_bins=20
    )
    assert report.r0_occupancy == pytest.approx(0.10)
    cfg = OccupancyFreezeConfig(
        enabled=True, grid_min=0.0, grid_max=1.0, r0_threshold=0.50
    )
    assert not apply_occupancy_freeze_if_ready(
        biases, completed_round=10, report=report, config=cfg
    )
    assert current_update_until(biases) is None


def test_occupancy_freeze_waits_for_all_rung_threshold() -> None:
    biases = _shared_stack(update_until=None)
    report = occupancy_from_samples(
        _r0(*np.linspace(0.0, 1.0, 40)),
        _r0(0.0),
        grid_min=0.0,
        grid_max=1.0,
        n_bins=20,
    )
    assert report.r0_occupancy >= 0.50
    assert report.all_rung_occupancy < 0.15
    cfg = OccupancyFreezeConfig(
        enabled=True,
        grid_min=0.0,
        grid_max=1.0,
        r0_threshold=0.50,
        all_rung_threshold=0.15,
    )
    assert not apply_occupancy_freeze_if_ready(
        biases, completed_round=80, report=report, config=cfg
    )


def test_occupancy_freeze_latches_shared_update_until() -> None:
    biases = _shared_stack(update_until=None)
    report = occupancy_from_samples(
        _r0(*np.linspace(0.0, 1.0, 40)),
        None,
        grid_min=0.0,
        grid_max=1.0,
        n_bins=20,
    )
    assert report.r0_occupancy >= 0.50
    cfg = OccupancyFreezeConfig(
        enabled=True, grid_min=0.0, grid_max=1.0, r0_threshold=0.50
    )
    assert apply_occupancy_freeze_if_ready(
        biases, completed_round=80, report=report, config=cfg
    )
    assert biases[0].inner.update_until == 80
    assert biases[1].inner.update_until == 80
    # Latch: a later lower occupancy must not clear or move the freeze.
    low = occupancy_from_samples(_r0(0.0), None, grid_min=0.0, grid_max=1.0, n_bins=20)
    assert not apply_occupancy_freeze_if_ready(
        biases, completed_round=200, report=low, config=cfg
    )
    assert biases[0].inner.update_until == 80


def _local_stack() -> list[TorchOPESBias]:
    def _one() -> TorchOPESBias:
        return TorchOPESBias(
            ndim=1,
            kbt=1.0,
            barrier=5.0,
            biasfactor=5.0,
            explore=True,
            fixed_sigma=torch.tensor([0.05]),
            pace=1,
            update_until=None,
            compression_threshold=0.0,
            device="cpu",
            dtype=torch.float64,
        )

    return [_one(), _one()]


def test_occupancy_freeze_latches_only_r0_on_local_stacks() -> None:
    biases = _local_stack()
    report = occupancy_from_samples(
        _r0(*np.linspace(0.0, 1.0, 40)),
        None,
        grid_min=0.0,
        grid_max=1.0,
        n_bins=20,
    )
    cfg = OccupancyFreezeConfig(
        enabled=True, grid_min=0.0, grid_max=1.0, r0_threshold=0.50
    )
    assert apply_occupancy_freeze_if_ready(
        biases, completed_round=80, report=report, config=cfg
    )
    assert biases[0].update_until == 80
    assert biases[1].update_until is None


def test_occupancy_freeze_keeps_checkpoint_update_until() -> None:
    biases = _shared_stack(update_until=40)
    report = occupancy_from_samples(
        _r0(*np.linspace(0.0, 1.0, 40)),
        None,
        grid_min=0.0,
        grid_max=1.0,
        n_bins=20,
    )
    cfg = OccupancyFreezeConfig(
        enabled=True, grid_min=0.0, grid_max=1.0, r0_threshold=0.50
    )
    assert not apply_occupancy_freeze_if_ready(
        biases, completed_round=200, report=report, config=cfg
    )
    assert current_update_until(biases) == 40


def test_sync_and_hook_write_occupancy_json(tmp_path: Path) -> None:
    biases = _shared_stack(update_until=None)
    cfg = OccupancyFreezeConfig(
        enabled=True,
        grid_min=0.0,
        grid_max=1.0,
        r0_threshold=0.50,
        check_interval=10,
    )
    r0 = _r0(*np.linspace(0.0, 1.0, 40))
    report = sync_occupancy_freeze(
        r0_samples=r0,
        all_samples=r0,
        explore_biases=biases,
        completed_round=2000,
        config=cfg,
        output_dir=tmp_path,
        checkpoint_dir=tmp_path / "ckpt",
    )
    assert report.r0_occupancy >= 0.50
    payload = (tmp_path / "occupancy.json").read_text(encoding="utf-8")
    assert '"frozen": true' in payload
    assert '"update_until": 2000' in payload
    assert (tmp_path / "ckpt" / "occupancy.json").is_file()

    class _State:
        completed_round = 10
        replica0_samples = _r0(0.0, 1.0)
        all_replica_samples = _r0(0.0, 1.0)

    hooks = OccupancyFreezeHooks(cfg, _shared_stack(), tmp_path / "hook")
    hooks.after_round(_State(), rng=None)
    assert (tmp_path / "hook" / "occupancy.json").is_file()

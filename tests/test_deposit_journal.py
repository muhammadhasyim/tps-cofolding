"""Observational OPES deposit journal: weight rules, replay, and live hook."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tps_cofolding.evaluation.tps.deposit_journal import (
    HEIGHT_RULES,
    DepositRecord,
    ExpandedObservationRecord,
    MultithermalObservationRecord,
    composite_reference_log_weights,
    empty_opes_like,
    expanded_pt_reference_log_weights,
    expanded_records_from_payload,
    expanded_records_to_payload,
    journal_height_scales,
    journal_kernel_fes_1d,
    journal_kernel_fes_2d,
    journal_raw_deposits,
    append_deposit_records,
    load_deposit_journal_jsonl,
    records_from_payload,
    records_to_payload,
    load_expanded_journal_jsonl,
    records_from_samples,
    replace_journal_with_live_kernels,
    replay_deposits,
    save_deposit_journal_jsonl,
    save_expanded_journal_jsonl,
    write_expanded_pt_reweight_fes,
)
from tps_cofolding.evaluation.tps.oneopes_checkpoint import (
    pack_run_state_payload,
    unpack_run_state_payload,
)
from tps_cofolding.evaluation.tps.oneopes_fes import ReplicaCVSample
from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig
from tps_cofolding.evaluation.tps.replica_exchange import (
    OneOPESProgress,
    OneOPESRunState,
    ReplicaState,
    _deposit_one_bucket,
    _journal_and_update_single,
)
from tps_cofolding.physics.bias.composite_kernel_expanded import CompositeOpesBias
from tps_cofolding.physics.bias.opes_expanded_gpu import TorchOPESExpanded
from tps_cofolding.physics.bias.opes_expanded_score_pt import TorchOPESExpandedScorePT
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.bias.opes_postprocess.fes_reweight import effective_sample_size_np
from tps_cofolding.physics.tilt import PathStatSums, joint_tempering_log_weight_from_sums


def _sums(*, quad: float, linear: float = 0.0, dof: float = 4.0) -> PathStatSums:
    return PathStatSums(
        eps_quadratic=float(quad),
        linear=float(linear),
        quadratic=float(quad),
        noise_dof=float(dof),
    )


def _record(
    *,
    cv: tuple[float, ...] = (0.1, 0.2),
    sigma: tuple[float, ...] = (0.05, 0.02),
    mc_step: int = 1,
    replica_idx: int = 0,
    walker_idx: int = 0,
    sums: PathStatSums | None = None,
    explore_bias_kbt: float = 0.0,
    bias_scale: float = 1.0,
    score_scale: float = 1.0,
    noise_scale: float = 1.0,
    height_scale_live: float | None = 1.0,
) -> DepositRecord:
    if sums is None:
        sums = _sums(quad=1.0)
    log_w = float(
        joint_tempering_log_weight_from_sums(
            sums,
            score_scale=score_scale,
            noise_scale=noise_scale,
        ),
    )
    return DepositRecord(
        cv=cv,
        sigma=sigma,
        mc_step=mc_step,
        replica_idx=replica_idx,
        walker_idx=walker_idx,
        path_eps_quadratic=sums.eps_quadratic,
        path_score_linear=sums.linear,
        path_score_quadratic=sums.quadratic,
        path_noise_dof=sums.noise_dof,
        explore_bias_kbt=explore_bias_kbt,
        bias_scale=bias_scale,
        score_scale=score_scale,
        noise_scale=noise_scale,
        height_scale_live=height_scale_live,
        log_path_weight=log_w,
    )


def test_vanilla_heights_are_ones() -> None:
    records = [
        _record(replica_idx=0, sums=_sums(quad=0.5)),
        _record(replica_idx=1, sums=_sums(quad=50.0), noise_scale=1.3),
    ]
    heights = journal_height_scales(records, "vanilla")
    assert HEIGHT_RULES == ("vanilla", "path_weight", "snis", "mbar", "equal_rung")
    np.testing.assert_allclose(heights, np.ones(2), atol=0.0)


def test_equal_rung_gives_each_rung_equal_total_height() -> None:
    """A hot rung with many deposits cannot dominate after per-rung unit-mass."""
    records = [
        _record(mc_step=1, replica_idx=0, sums=_sums(quad=1.0), explore_bias_kbt=8.0),
        _record(mc_step=1, replica_idx=1, sums=_sums(quad=1.0), explore_bias_kbt=0.0),
        _record(mc_step=2, replica_idx=1, sums=_sums(quad=1.0), explore_bias_kbt=1.0),
        _record(mc_step=3, replica_idx=1, sums=_sums(quad=1.0), explore_bias_kbt=0.5),
    ]
    snis = journal_height_scales(records, "snis")
    equal = journal_height_scales(records, "equal_rung")
    assert float(snis[0]) > float(snis[1:].sum())
    assert equal[0] == pytest.approx(equal[1:].sum(), rel=1e-12)
    snis_hot = snis[1:]
    equal_hot = equal[1:]
    np.testing.assert_allclose(
        equal_hot / equal_hot.sum(),
        snis_hot / snis_hot.sum(),
        atol=1e-12,
    )


def test_path_weight_softmax_is_per_mc_step() -> None:
    """Live path_weight is a softmax over the depositing bucket at that step."""
    cold = _sums(quad=0.5)
    hot = _sums(quad=50.0)
    records = [
        _record(mc_step=1, replica_idx=0, sums=cold),
        _record(mc_step=1, replica_idx=1, sums=hot, noise_scale=1.3),
        _record(mc_step=2, replica_idx=0, sums=hot),
        _record(mc_step=2, replica_idx=1, sums=cold, noise_scale=1.3),
    ]
    heights = journal_height_scales(records, "path_weight")
    assert heights.shape == (4,)
    # Live path_weight is max-subtracted exp, not a unit-mass softmax.
    assert heights[0] == pytest.approx(1.0)
    assert float(heights[1]) < float(heights[0])
    assert heights[3] == pytest.approx(1.0)
    assert float(heights[2]) < float(heights[3])


def test_snis_is_global_softmax_of_logw_plus_abv() -> None:
    """SNIS uses one self-normalization over every journaled deposit."""
    records = [
        _record(mc_step=1, replica_idx=0, sums=_sums(quad=1.0), explore_bias_kbt=0.0),
        _record(
            mc_step=1,
            replica_idx=1,
            sums=_sums(quad=1.0),
            explore_bias_kbt=2.0,
            bias_scale=1.5,
        ),
        _record(mc_step=2, replica_idx=0, sums=_sums(quad=4.0), explore_bias_kbt=0.1),
    ]
    heights = journal_height_scales(records, "snis")
    logits = np.asarray(
        [r.log_path_weight + r.bias_scale * r.explore_bias_kbt for r in records],
        dtype=np.float64,
    )
    logits = logits - float(np.max(logits))
    expected = np.exp(logits)
    expected = expected / expected.sum()
    np.testing.assert_allclose(heights, expected, atol=1e-12)
    assert not np.allclose(heights, journal_height_scales(records, "path_weight"))


def test_snis_height_clip_preserves_50_kbt_and_zeros_2000_kbt() -> None:
    """Journal SNIS must not lift decoys onto an e^{-30} tabletop.

    A 50 kBT gap stays ``exp(-50)``. A 2000 kBT gap underflows to 0; the
    four-panel 50 kBT display mask is what hides that region, not this clip.
    """
    well = _record(replica_idx=0, explore_bias_kbt=0.0)
    gap50 = _record(replica_idx=1, explore_bias_kbt=-50.0)
    gap2000 = _record(replica_idx=2, explore_bias_kbt=-2000.0)
    heights = journal_height_scales([well, gap50, gap2000], "snis")
    assert float(heights[1] / heights[0]) == pytest.approx(
        float(np.exp(-50.0)),
        rel=1e-12,
        abs=0.0,
    )
    assert float(heights[2]) == 0.0


def test_replay_snis_heights_differ_from_vanilla() -> None:
    template = TorchOPESBias(
        ndim=2,
        kbt=2.4943398,
        barrier=250.0,
        biasfactor=50.0,
        pace=1,
        fixed_sigma=[0.05, 0.02],
        explore=True,
        recursive_merge=False,
        deposit_weight_mode="path_weight",
        device="cpu",
        dtype=torch.float64,
    )
    records = [
        _record(cv=(0.10, 0.04), mc_step=1, replica_idx=0, sums=_sums(quad=0.5)),
        _record(
            cv=(0.80, 0.30),
            mc_step=1,
            replica_idx=1,
            sums=_sums(quad=40.0),
            noise_scale=1.3,
        ),
    ]
    empty = empty_opes_like(template)
    assert empty is not template
    assert empty.n_kernels == 0
    vanilla = replay_deposits(records, empty_opes_like(template), rule="vanilla")
    snis = replay_deposits(records, empty_opes_like(template), rule="snis")
    assert vanilla.n_kernels == 2
    assert snis.n_kernels == 2
    assert not torch.allclose(
        vanilla.heights[:2],
        snis.heights[:2],
    )
    assert template.n_kernels == 0


def test_jsonl_roundtrip(tmp_path: Path) -> None:
    records = [
        _record(cv=(0.2, 0.1), replica_idx=0),
        _record(cv=(0.3, 0.2), replica_idx=1, walker_idx=3, explore_bias_kbt=0.4),
    ]
    path = tmp_path / "deposit_journal.jsonl"
    save_deposit_journal_jsonl(path, records)
    restored = load_deposit_journal_jsonl(path)
    assert restored == records


def test_records_from_samples_copy_path_sums() -> None:
    row = ReplicaCVSample(
        replica_idx=2,
        mc_step=7,
        cv=(0.4, 0.15),
        explore_bias_kbt=0.3,
        log_path_weight=-1.2,
        path_eps_quadratic=1.0,
        path_score_linear=0.0,
        path_score_quadratic=1.0,
        path_noise_dof=4.0,
        walker_idx=1,
    )
    records = records_from_samples(
        [row],
        sigma=(0.05, 0.02),
        bias_scale_by_replica={2: 1.6},
        score_scale_by_replica={2: 0.8},
        noise_scale_by_replica={2: 1.1},
    )
    assert len(records) == 1
    rec = records[0]
    assert rec.cv == (0.4, 0.15)
    assert rec.sigma == (0.05, 0.02)
    assert rec.replica_idx == 2
    assert rec.walker_idx == 1
    assert rec.bias_scale == pytest.approx(1.6)
    assert rec.score_scale == pytest.approx(0.8)
    assert rec.noise_scale == pytest.approx(1.1)
    assert rec.explore_bias_kbt == pytest.approx(0.3)
    assert rec.log_path_weight == pytest.approx(-1.2)
    assert rec.multithermal_bias_kbt is None
    assert rec.kernel_bias_kbt is None


def test_records_from_samples_copy_multithermal_and_kernel_bias() -> None:
    well = ReplicaCVSample(
        replica_idx=0,
        mc_step=1,
        cv=(0.1, 0.0),
        explore_bias_kbt=0.0,
        log_path_weight=0.0,
        walker_idx=0,
    )
    hot = ReplicaCVSample(
        replica_idx=1,
        mc_step=1,
        cv=(0.8, 0.0),
        explore_bias_kbt=1.0,
        log_path_weight=-0.5,
        walker_idx=0,
        multithermal_bias_kbt=4.0,
        kernel_bias_kbt=1.25,
    )
    records = records_from_samples([well, hot], sigma=(0.05, 0.02))
    assert records[1].multithermal_bias_kbt == pytest.approx(4.0)
    assert records[1].kernel_bias_kbt == pytest.approx(1.25)
    plain = records_from_samples(
        [well, ReplicaCVSample(**{**hot.__dict__, "multithermal_bias_kbt": None})],
        sigma=(0.05, 0.02),
    )
    with_mt = journal_height_scales(records, "snis")
    without_mt = journal_height_scales(plain, "snis")
    assert not np.allclose(with_mt, without_mt)
    assert with_mt[1] > without_mt[1]


def test_mbar_heights_are_positive_and_finite() -> None:
    records = [
        _record(mc_step=1, replica_idx=0, sums=_sums(quad=1.0)),
        _record(mc_step=1, replica_idx=1, sums=_sums(quad=8.0), score_scale=0.5),
        _record(mc_step=2, replica_idx=0, sums=_sums(quad=1.2)),
        _record(mc_step=2, replica_idx=1, sums=_sums(quad=6.0), score_scale=0.5),
    ]
    heights = journal_height_scales(records, "mbar")
    assert heights.shape == (4,)
    assert np.all(np.isfinite(heights))
    assert np.all(heights > 0.0)
    assert heights.sum() == pytest.approx(1.0)


def _fes_at(fes: np.ndarray, axis_x: np.ndarray, axis_y: np.ndarray, xy: tuple[float, float]) -> float:
    ix = int(np.argmin(np.abs(axis_x - xy[0])))
    iy = int(np.argmin(np.abs(axis_y - xy[1])))
    return float(fes[iy, ix])


def test_journal_kernel_fes_torch_matches_numpy() -> None:
    rng = np.random.default_rng(1)
    records = [
        _record(
            cv=(float(rng.normal()), float(rng.normal())),
            sigma=(0.04 + 0.01 * (i % 3), 0.05),
            replica_idx=i % 3,
            explore_bias_kbt=float(i),
        )
        for i in range(24)
    ]
    axis_x = np.linspace(-1.2, 1.2, 21)
    axis_y = np.linspace(-1.0, 1.0, 17)
    numpy_fes, numpy_c, numpy_h = journal_kernel_fes_2d(
        records, "snis", axis_x, axis_y, kbt=2.4943398, backend="numpy",
    )
    torch_fes, torch_c, torch_h = journal_kernel_fes_2d(
        records, "snis", axis_x, axis_y, kbt=2.4943398, backend="torch", device="cpu",
    )
    np.testing.assert_allclose(torch_c, numpy_c)
    np.testing.assert_allclose(torch_h, numpy_h)
    np.testing.assert_allclose(torch_fes, numpy_fes, rtol=1.0e-5, atol=1.0e-6)


def test_journal_kernel_fes_torch_period_matches_numpy() -> None:
    records = [
        _record(cv=(0.1, 5.8), sigma=(0.05, 0.05), replica_idx=0),
        _record(cv=(0.9, 0.2), sigma=(0.05, 0.05), replica_idx=1),
    ]
    axis_x = np.linspace(0.0, 1.0, 13)
    axis_y = np.linspace(0.0, 6.28, 15)
    numpy_fes, _, _ = journal_kernel_fes_2d(
        records,
        "vanilla",
        axis_x,
        axis_y,
        kbt=2.4943398,
        period=(0.0, 6.283185307179586),
        backend="numpy",
    )
    torch_fes, _, _ = journal_kernel_fes_2d(
        records,
        "vanilla",
        axis_x,
        axis_y,
        kbt=2.4943398,
        period=(0.0, 6.283185307179586),
        backend="torch",
        device="cpu",
    )
    np.testing.assert_allclose(torch_fes, numpy_fes, rtol=1.0e-5, atol=1.0e-6)


def test_journal_kernel_fes_1d_torch_matches_numpy() -> None:
    rng = np.random.default_rng(4)
    records = [
        _record(
            cv=(float(rng.normal()), float(rng.normal())),
            sigma=(0.04 + 0.01 * (i % 3), 0.05),
            replica_idx=i % 3,
            explore_bias_kbt=float(i),
        )
        for i in range(24)
    ]
    heights = journal_height_scales(records, "snis")
    axis = np.linspace(-1.2, 1.2, 41)
    numpy_fes = journal_kernel_fes_1d(
        records, heights, axis, backend="numpy",
    )
    torch_fes = journal_kernel_fes_1d(
        records, heights, axis, backend="torch", device="cpu",
    )
    np.testing.assert_allclose(torch_fes, numpy_fes, rtol=1.0e-5, atol=1.0e-6)
    assert float(np.nanmin(numpy_fes)) == pytest.approx(0.0, abs=1.0e-12)


def test_journal_kernel_fes_1d_period_matches_numpy() -> None:
    records = [
        _record(cv=(0.1, 0.0), sigma=(0.05, 0.05), replica_idx=0),
        _record(cv=(0.95, 0.0), sigma=(0.05, 0.05), replica_idx=1),
    ]
    heights = np.array([0.6, 0.4], dtype=np.float64)
    axis = np.linspace(0.0, 1.0, 21)
    numpy_fes = journal_kernel_fes_1d(
        records, heights, axis, period=1.0, backend="numpy",
    )
    torch_fes = journal_kernel_fes_1d(
        records, heights, axis, period=1.0, backend="torch", device="cpu",
    )
    np.testing.assert_allclose(torch_fes, numpy_fes, rtol=1.0e-5, atol=1.0e-6)


def test_journal_kernel_fes_rejects_unknown_backend() -> None:
    records = [_record()]
    with pytest.raises(ValueError, match="backend"):
        journal_kernel_fes_2d(
            records,
            "vanilla",
            np.linspace(0.0, 1.0, 5),
            np.linspace(0.0, 1.0, 5),
            kbt=2.4943398,
            backend="jax",
        )


def test_journal_kernel_fes_chunked_matches_full() -> None:
    rng = np.random.default_rng(0)
    records = [
        _record(
            cv=(float(rng.normal()), float(rng.normal())),
            sigma=(0.05, 0.05),
            replica_idx=i % 3,
            explore_bias_kbt=float(i),
        )
        for i in range(48)
    ]
    axis_x = np.linspace(-1.0, 1.0, 33)
    axis_y = np.linspace(-1.0, 1.0, 33)
    full, _, _ = journal_kernel_fes_2d(
        records, "mbar", axis_x, axis_y, kbt=2.4943398, deposit_chunk=48,
    )
    chunked, _, _ = journal_kernel_fes_2d(
        records, "mbar", axis_x, axis_y, kbt=2.4943398, deposit_chunk=3,
    )
    np.testing.assert_allclose(chunked, full, rtol=0.0, atol=1e-12)


def test_journal_kernel_fes_vanilla_equal_basin_depth() -> None:
    records = [
        _record(cv=(0.0, 0.0), sigma=(0.05, 0.05), replica_idx=0),
        _record(cv=(2.0, 0.0), sigma=(0.05, 0.05), replica_idx=1),
    ]
    axis_x = np.linspace(-0.4, 2.4, 57)
    axis_y = np.linspace(-0.4, 0.4, 17)
    fes, centers, heights = journal_kernel_fes_2d(
        records, "vanilla", axis_x, axis_y, kbt=2.4943398,
    )
    assert centers.shape == (2, 2)
    np.testing.assert_allclose(heights, np.ones(2))
    left = _fes_at(fes, axis_x, axis_y, (0.0, 0.0))
    right = _fes_at(fes, axis_x, axis_y, (2.0, 0.0))
    mid = _fes_at(fes, axis_x, axis_y, (1.0, 0.0))
    assert left == pytest.approx(0.0, abs=1e-6)
    assert right == pytest.approx(0.0, abs=1e-6)
    assert mid > 5.0


def test_journal_kernel_fes_snis_prefers_heavy_deposit() -> None:
    records = [
        _record(cv=(0.0, 0.0), sigma=(0.05, 0.05), replica_idx=0, explore_bias_kbt=8.0),
        _record(cv=(2.0, 0.0), sigma=(0.05, 0.05), replica_idx=1, explore_bias_kbt=0.0),
    ]
    axis_x = np.linspace(-0.4, 2.4, 57)
    axis_y = np.linspace(-0.4, 0.4, 17)
    fes, _centers, heights = journal_kernel_fes_2d(
        records, "snis", axis_x, axis_y, kbt=2.4943398,
    )
    assert float(heights[0]) > 10.0 * float(heights[1])
    left = _fes_at(fes, axis_x, axis_y, (0.0, 0.0))
    right = _fes_at(fes, axis_x, axis_y, (2.0, 0.0))
    assert left == pytest.approx(0.0, abs=1e-6)
    assert right > 5.0


def test_journal_kernel_fes_equal_rung_balances_hot_rung_cluster() -> None:
    records = [
        _record(cv=(0.0, 0.0), sigma=(0.05, 0.05), replica_idx=0, explore_bias_kbt=8.0),
        _record(cv=(2.0, 0.0), sigma=(0.05, 0.05), replica_idx=1, explore_bias_kbt=0.0),
        _record(cv=(2.0, 0.0), sigma=(0.05, 0.05), replica_idx=1, explore_bias_kbt=1.0, mc_step=2),
        _record(cv=(2.0, 0.0), sigma=(0.05, 0.05), replica_idx=1, explore_bias_kbt=0.5, mc_step=3),
    ]
    axis_x = np.linspace(-0.4, 2.4, 57)
    axis_y = np.linspace(-0.4, 0.4, 17)
    fes_snis, _, _ = journal_kernel_fes_2d(
        records, "snis", axis_x, axis_y, kbt=2.4943398,
    )
    fes_eq, _, heights_eq = journal_kernel_fes_2d(
        records, "equal_rung", axis_x, axis_y, kbt=2.4943398,
    )
    assert _fes_at(fes_snis, axis_x, axis_y, (2.0, 0.0)) > 2.0
    left = _fes_at(fes_eq, axis_x, axis_y, (0.0, 0.0))
    right = _fes_at(fes_eq, axis_x, axis_y, (2.0, 0.0))
    assert left == pytest.approx(0.0, abs=1e-5)
    assert right == pytest.approx(0.0, abs=1e-5)
    assert heights_eq[0] == pytest.approx(heights_eq[1:].sum(), rel=1e-12)


def test_one_journal_yields_three_distinct_state_surfaces() -> None:
    records = [
        _record(cv=(0.0, 0.0), sigma=(0.05, 0.05), replica_idx=0, explore_bias_kbt=8.0),
        _record(cv=(2.0, 0.0), sigma=(0.05, 0.05), replica_idx=1, explore_bias_kbt=0.0),
        _record(cv=(2.0, 0.0), sigma=(0.05, 0.05), replica_idx=1, explore_bias_kbt=1.0, mc_step=2),
        _record(cv=(2.2, 0.1), sigma=(0.05, 0.05), replica_idx=2, explore_bias_kbt=0.2, mc_step=3, score_scale=0.5),
    ]
    axis_x = np.linspace(-0.4, 2.6, 41)
    axis_y = np.linspace(-0.4, 0.4, 17)
    surfaces = {
        rule: journal_kernel_fes_2d(records, rule, axis_x, axis_y, kbt=2.4943398)[0]
        for rule in ("snis", "mbar", "equal_rung")
    }
    assert not np.allclose(surfaces["snis"], surfaces["equal_rung"])
    assert not np.allclose(surfaces["snis"], surfaces["mbar"])
    assert not np.allclose(surfaces["mbar"], surfaces["equal_rung"])


def test_replay_merge_off_keeps_one_kernel_per_record() -> None:
    template = _fresh_bias()
    records = [
        _record(cv=(0.0, 0.0), sigma=(0.05, 0.02), mc_step=1),
        _record(cv=(2.0, 0.0), sigma=(0.05, 0.02), mc_step=2, replica_idx=1),
    ]
    replayed = replay_deposits(
        records, template, rule="vanilla", recursive_merge=False,
    )
    assert replayed.n_kernels == len(records)


def test_unknown_height_rule_raises() -> None:
    with pytest.raises(ValueError, match="height rule"):
        journal_height_scales([_record()], "deposited")


def _shared_walkers(bias: TorchOPESBias) -> list[ReplicaState]:
    cold = _sums(quad=0.5)
    hot = _sums(quad=20.0)
    return [
        ReplicaState(
            config=ReplicaConfig(kbt=2.5, score_scale=1.0, noise_scale=1.0),
            path=SimpleNamespace(stat_sums=lambda s=cold: s),
            cv_committed=torch.tensor([0.10, 0.04], dtype=torch.float64),
            explore_bias=bias,
            group_idx=0,
            walker_idx=0,
        ),
        ReplicaState(
            config=ReplicaConfig(kbt=2.5, score_scale=1.0, noise_scale=1.3),
            path=SimpleNamespace(stat_sums=lambda s=hot: s),
            cv_committed=torch.tensor([0.80, 0.30], dtype=torch.float64),
            explore_bias=bias,
            group_idx=1,
            walker_idx=0,
        ),
    ]


def _fresh_bias(*, compression_threshold: float = 0.0, recursive_merge: bool = False) -> TorchOPESBias:
    return TorchOPESBias(
        ndim=2,
        kbt=2.4943398,
        barrier=250.0,
        biasfactor=50.0,
        pace=1,
        fixed_sigma=[0.05, 0.02],
        explore=True,
        recursive_merge=recursive_merge,
        compression_threshold=compression_threshold,
        deposit_weight_mode="path_weight",
        device="cpu",
        dtype=torch.float64,
    )


def test_journal_raw_deposits_only_when_compression_off() -> None:
    """First-pass merge still runs at compression_threshold > 0, even with recursive merge off."""
    assert journal_raw_deposits(None) is True
    assert journal_raw_deposits(_fresh_bias(compression_threshold=0.0)) is True
    assert journal_raw_deposits(_fresh_bias(compression_threshold=1.0, recursive_merge=False)) is False
    assert journal_raw_deposits(_fresh_bias(compression_threshold=1.0, recursive_merge=True)) is False


def test_replace_journal_with_live_kernels_matches_bank() -> None:
    bias = _fresh_bias(compression_threshold=1.0, recursive_merge=True)
    bias._is_first_step = False
    for step, shift in enumerate((0.0, 0.001, 0.002, 0.80)):
        bias.update(torch.tensor([0.10 + shift, 0.04], dtype=torch.float64), step)
    assert bias.n_kernels >= 1
    assert bias.n_kernels < 4
    journal: list[DepositRecord] = [
        _record(cv=(9.0, 9.0), replica_idx=0),
        _record(cv=(8.0, 8.0), replica_idx=1),
    ]
    replace_journal_with_live_kernels(
        journal,
        bias,
        replica_indices=(0,),
        mc_step=7,
        deposit_weight_branch="path_weight",
    )
    assert len(journal) == bias.n_kernels + 1
    own = [rec for rec in journal if rec.replica_idx == 0]
    other = [rec for rec in journal if rec.replica_idx == 1]
    assert len(other) == 1
    assert other[0].cv == (8.0, 8.0)
    assert len(own) == bias.n_kernels
    for i, rec in enumerate(own):
        assert rec.source == "live_bank"
        assert rec.cv == tuple(float(v) for v in bias.centers[i].detach().cpu().tolist())
        assert rec.sigma == tuple(float(v) for v in bias.sigmas[i].detach().cpu().tolist())
        assert rec.height_scale_live == pytest.approx(float(bias.heights[i].detach().cpu()))
        assert rec.log_path_weight is None


def test_journal_height_scales_live_bank_uses_kernel_heights() -> None:
    records = [
        _record(cv=(0.1, 0.0), height_scale_live=2.5),
        _record(cv=(0.2, 0.0), height_scale_live=0.5),
    ]
    live = [
        DepositRecord(**{**rec.__dict__, "source": "live_bank", "log_path_weight": None})
        for rec in records
    ]
    heights = journal_height_scales(live, "vanilla")
    assert heights == pytest.approx(np.array([2.5, 0.5]))


def test_journal_height_scales_live_bank_rejects_snis_mbar_equal_rung() -> None:
    records = [
        _record(cv=(0.1, 0.0), height_scale_live=2.5),
        _record(cv=(0.2, 0.0), height_scale_live=0.5),
    ]
    live = [
        DepositRecord(**{**rec.__dict__, "source": "live_bank", "log_path_weight": None})
        for rec in records
    ]
    for rule in ("snis", "mbar", "equal_rung"):
        with pytest.raises(ValueError, match="live_bank"):
            journal_height_scales(live, rule)


def test_snis_heights_include_multithermal_bias_kbt() -> None:
    well = _record(cv=(0.1, 0.0), explore_bias_kbt=0.0, replica_idx=0)
    hot = _record(
        cv=(0.8, 0.0),
        explore_bias_kbt=1.0,
        replica_idx=1,
        sums=_sums(quad=2.0),
    )
    hot_mt = DepositRecord(**{**hot.__dict__, "multithermal_bias_kbt": 4.0})
    plain = journal_height_scales([well, hot], "snis")
    with_mt = journal_height_scales([well, hot_mt], "snis")
    assert not np.allclose(plain, with_mt)
    assert with_mt[1] > plain[1]


def test_journal_snis_heights_use_composite_when_mt_present() -> None:
    kernel0 = TorchOPESBias(
        ndim=1, kbt=2.5, barrier=20.0, biasfactor=10.0, pace=1,
        explore=True, fixed_sigma=0.1, device="cpu",
    )
    kernel0.update(torch.tensor([0.1]), 1)
    kernel4 = TorchOPESBias(
        ndim=1, kbt=2.5, barrier=20.0, biasfactor=10.0, pace=1,
        explore=True, fixed_sigma=0.1, device="cpu",
    )
    kernel4.update(torch.tensor([0.3]), 1)
    mt = TorchOPESExpanded(kbt=2.5, temp_max=400.0, pace=1, observation_steps=1, device="cpu")
    mt.update(1.5, 1)
    mt.update(2.0, 2)
    sums0 = _sums(quad=0.2, linear=0.1)
    sums4 = _sums(quad=0.4, linear=0.2)
    log_w0 = float(joint_tempering_log_weight_from_sums(sums0, score_scale=1.0, noise_scale=1.0))
    log_w4 = float(joint_tempering_log_weight_from_sums(sums4, score_scale=0.7, noise_scale=1.0))
    dep0 = DepositRecord(
        cv=(0.1,),
        sigma=(0.1,),
        mc_step=2,
        replica_idx=0,
        walker_idx=0,
        path_eps_quadratic=sums0.eps_quadratic,
        path_score_linear=sums0.linear,
        path_score_quadratic=sums0.quadratic,
        path_noise_dof=sums0.noise_dof,
        explore_bias_kbt=0.5,
        bias_scale=1.0,
        score_scale=1.0,
        noise_scale=1.0,
        height_scale_live=1.0,
        log_path_weight=log_w0,
    )
    dep4 = DepositRecord(
        cv=(0.3,),
        sigma=(0.1,),
        mc_step=2,
        replica_idx=4,
        walker_idx=0,
        path_eps_quadratic=sums4.eps_quadratic,
        path_score_linear=sums4.linear,
        path_score_quadratic=sums4.quadratic,
        path_noise_dof=sums4.noise_dof,
        explore_bias_kbt=0.5,
        bias_scale=1.0,
        score_scale=0.7,
        noise_scale=1.0,
        height_scale_live=1.0,
        log_path_weight=log_w4,
    )
    mt_rec = MultithermalObservationRecord(
        cv=(0.3,),
        mc_step=2,
        replica_idx=4,
        walker_idx=0,
        path_eps_quadratic=sums4.eps_quadratic,
        path_score_linear=sums4.linear,
        path_score_quadratic=sums4.quadratic,
        path_noise_dof=sums4.noise_dof,
        score_scale=0.7,
        noise_scale=1.0,
        u_surrogate=-log_w4,
        v_mt_kbt=0.0,
    )
    kernels = {0: kernel0, 4: kernel4}
    multithermals = {0: None, 4: mt}
    explore_only = journal_height_scales([dep0, dep4], "snis")
    composite = journal_height_scales(
        [dep0, dep4],
        "snis",
        multithermal_records=[mt_rec],
        kernels=kernels,
        multithermals=multithermals,
    )
    logits = composite_reference_log_weights(
        [dep0, dep4],
        [mt_rec],
        kernels=kernels,
        multithermals=multithermals,
    )
    shifted = logits - float(np.max(logits))
    expected = np.exp(shifted) / float(np.exp(shifted).sum())
    assert not np.allclose(explore_only, composite)
    np.testing.assert_allclose(composite, expected)


def test_deposit_one_bucket_appends_raw_when_merge_on() -> None:
    """Compression on: still keep one raw row per deposit so SNIS can run."""
    live = _fresh_bias(compression_threshold=1.0, recursive_merge=True)
    journal: list[DepositRecord] = []
    cv0 = torch.tensor([0.10, 0.04], dtype=torch.float64)
    for step in range(8):
        sums = _sums(quad=1.0 + 0.2 * float(step))
        reps = [
            ReplicaState(
                config=ReplicaConfig(kbt=2.5, score_scale=1.0, noise_scale=1.0),
                path=SimpleNamespace(stat_sums=lambda s=sums: s),
                cv_committed=cv0 + 0.001 * float(step),
                explore_bias=live,
                group_idx=0,
                walker_idx=0,
            ),
        ]
        _deposit_one_bucket(
            reps,
            (0,),
            mc_step=step,
            leading_ndim=2,
            deposit_journal=journal,
        )
    assert live.n_kernels >= 1
    assert live.n_kernels < 7
    assert len(journal) == 8
    assert all(rec.source == "raw" for rec in journal)
    assert all(rec.log_path_weight is not None for rec in journal)
    heights = journal_height_scales(journal, "snis")
    assert heights.shape == (8,)
    assert heights.sum() == pytest.approx(1.0)


def test_single_slot_appends_raw_when_merge_on() -> None:
    live = _fresh_bias(compression_threshold=1.0, recursive_merge=True)
    journal: list[DepositRecord] = []
    cv = torch.tensor([0.10, 0.04], dtype=torch.float64)
    for step in range(6):
        sums = _sums(quad=0.8 + 0.1 * float(step))
        rep = ReplicaState(
            config=ReplicaConfig(kbt=2.5, score_scale=1.0, noise_scale=1.0),
            path=SimpleNamespace(stat_sums=lambda s=sums: s),
            cv_committed=cv + 0.001 * float(step),
            explore_bias=live,
            group_idx=0,
            walker_idx=0,
        )
        _journal_and_update_single(
            journal,
            replica=rep,
            slot=0,
            bias=live,
            cv=rep.cv_committed,
            mc_step=step,
            leading_ndim=2,
        )
    assert live.n_kernels >= 1
    assert live.n_kernels < 5
    assert len(journal) == 6
    assert all(rec.source == "raw" for rec in journal)
    heights = journal_height_scales(journal, "snis")
    assert heights.shape == (6,)
    assert heights.sum() == pytest.approx(1.0)


def test_append_deposit_records_stores_multithermal_bias_kbt() -> None:
    kernel = _fresh_bias(compression_threshold=1.0, recursive_merge=True)
    mt = TorchOPESExpanded(kbt=2.5, temp_max=400.0, pace=1, observation_steps=1, device="cpu")
    mt.update(1.5, 1)
    mt.update(2.0, 2)
    composite = CompositeOpesBias(
        kernel=kernel,
        multithermal=mt,
        cv_names=("x", "y"),
        score_scale=0.7,
        noise_scale=1.0,
    )
    sums = _sums(quad=0.4, linear=0.2)
    journal: list[DepositRecord] = []
    append_deposit_records(
        journal,
        kept=[
            ReplicaState(
                config=ReplicaConfig(kbt=2.5, score_scale=0.7, noise_scale=1.0),
                path=SimpleNamespace(stat_sums=lambda: sums),
                cv_committed=torch.tensor([0.10, 0.04], dtype=torch.float64),
                explore_bias=composite,
                group_idx=4,
                walker_idx=0,
            ),
        ],
        slots=(4,),
        mc_step=2,
        height_scales=None,
        leading_ndim=2,
        inner=kernel,
    )
    expected = float(composite.evaluate_multithermal_kbt(sums))
    assert expected != 0.0
    assert journal[0].multithermal_bias_kbt == pytest.approx(expected)
    assert journal[0].source == "raw"


def test_live_snapshot_replaces_only_this_groups_rows() -> None:
    group0 = _fresh_bias(compression_threshold=1.0, recursive_merge=True)
    group1 = _fresh_bias(compression_threshold=1.0, recursive_merge=True)
    journal: list[DepositRecord] = []
    for step in (1, 2, 3):
        for bias, group, cv0 in (
            (group0, 0, (0.10, 0.04)),
            (group1, 1, (0.80, 0.30)),
        ):
            reps = [
                ReplicaState(
                    config=ReplicaConfig(kbt=2.5),
                    path=SimpleNamespace(stat_sums=lambda: None),
                    cv_committed=torch.tensor(cv0, dtype=torch.float64),
                    explore_bias=bias,
                    group_idx=group,
                    walker_idx=0,
                ),
            ]
            _deposit_one_bucket(
                reps,
                (0,),
                mc_step=step,
                leading_ndim=2,
                deposit_journal=journal,
            )
    own0 = [rec for rec in journal if rec.replica_idx == 0]
    own1 = [rec for rec in journal if rec.replica_idx == 1]
    assert len(own0) == 3
    assert len(own1) == 3
    assert all(rec.source == "raw" for rec in journal)
    assert group0.n_kernels >= 1
    assert group1.n_kernels >= 1


def test_deposit_one_bucket_journals_without_changing_live_heights() -> None:
    """The sidecar must not change the kernels the walkers actually feel."""
    live = _fresh_bias()
    control = _fresh_bias()
    journal: list[DepositRecord] = []
    live_reps = _shared_walkers(live)
    control_reps = _shared_walkers(control)
    # First tick is the OPES no-op; the second actually deposits.
    for step in (3, 4):
        branch_live = _deposit_one_bucket(
            live_reps,
            (0, 1),
            mc_step=step,
            leading_ndim=2,
            deposit_weight_mode="path_weight",
            deposit_journal=journal,
        )
        branch_ctrl = _deposit_one_bucket(
            control_reps,
            (0, 1),
            mc_step=step,
            leading_ndim=2,
            deposit_weight_mode="path_weight",
        )
    assert branch_live == branch_ctrl
    assert live.n_kernels >= 1
    assert live.n_kernels == control.n_kernels
    assert torch.allclose(
        live.heights[: live.n_kernels],
        control.heights[: control.n_kernels],
        atol=1e-12,
    )
    assert len(journal) == 4
    deposited = [rec for rec in journal if rec.mc_step == 4]
    assert deposited[0].replica_idx == 0
    assert deposited[1].replica_idx == 1
    assert deposited[0].height_scale_live is not None
    assert float(deposited[0].height_scale_live) > float(
        deposited[1].height_scale_live or 0.0
    )


def test_single_slot_update_journals_without_changing_live_heights() -> None:
    """Per-replica update stays bit-identical; the journal is observational."""
    live = _fresh_bias()
    control = _fresh_bias()
    journal: list[DepositRecord] = []
    live_rep = _shared_walkers(live)[0]
    control_rep = _shared_walkers(control)[0]
    cv = torch.tensor([0.10, 0.04], dtype=torch.float64)
    for step in (3, 4):
        _journal_and_update_single(
            journal,
            replica=live_rep,
            slot=0,
            bias=live,
            cv=cv,
            mc_step=step,
            leading_ndim=2,
        )
        control.update(cv, step)
    assert live.n_kernels >= 1
    assert live.n_kernels == control.n_kernels
    assert torch.allclose(
        live.heights[: live.n_kernels],
        control.heights[: control.n_kernels],
        atol=1e-12,
    )
    assert len(journal) == 2
    assert journal[1].mc_step == 4
    assert journal[1].replica_idx == 0
    assert journal[1].cv == (0.10, 0.04)


def _checkpoint_replica() -> ReplicaState:
    return ReplicaState(
        config=ReplicaConfig(kbt=2.5, bias_scale=1.0),
        path=TPSPath(
            trajectory=torch.zeros(2, 1, 1, 3),
            sigmas=torch.tensor([1.0, 0.1]),
        ),
        cv_committed=torch.tensor([0.1], dtype=torch.float64),
    )


def _minimal_run_state(*, journal: list[DepositRecord] | None = None) -> OneOPESRunState:
    kwargs: dict = {
        "replicas": [_checkpoint_replica()],
        "completed_round": 3,
        "exchange_round": 1,
        "replica0_terminals": [],
        "replica0_samples": [],
        "all_replica_samples": [],
        "progress": OneOPESProgress(
            n_shoot=0,
            n_shoot_accepted=0,
            n_exchange=0,
            n_exchange_accepted=0,
            per_replica=[],
        ),
    }
    if journal is not None:
        kwargs["deposit_journal"] = journal
    return OneOPESRunState(**kwargs)


def test_pack_unpack_preserves_deposit_journal() -> None:
    rec = _record()
    payload = pack_run_state_payload(_minimal_run_state(journal=[rec]))
    assert "deposit_journal" in payload
    restored, _bias = unpack_run_state_payload(payload)
    assert restored.deposit_journal == [rec]


def test_pack_omits_empty_deposit_journal() -> None:
    payload = pack_run_state_payload(_minimal_run_state())
    assert "deposit_journal" not in payload
    restored, _bias = unpack_run_state_payload(payload)
    assert restored.deposit_journal == []


def _expanded_record(
    *,
    cv: tuple[float, ...] = (),
    mc_step: int = 1,
    replica_idx: int = 0,
    walker_idx: int = 0,
    sums: PathStatSums | None = None,
    score_scale: float = 1.0,
    noise_scale: float = 1.0,
    v_kbt: float = 0.0,
) -> ExpandedObservationRecord:
    if sums is None:
        sums = _sums(quad=1.0)
    return ExpandedObservationRecord(
        cv=cv,
        mc_step=mc_step,
        replica_idx=replica_idx,
        walker_idx=walker_idx,
        path_eps_quadratic=sums.eps_quadratic,
        path_score_linear=sums.linear,
        path_score_quadratic=sums.quadratic,
        path_noise_dof=sums.noise_dof,
        score_scale=score_scale,
        noise_scale=noise_scale,
        v_kbt=v_kbt,
    )


def test_expanded_jsonl_roundtrip(tmp_path: Path) -> None:
    records = [
        _expanded_record(replica_idx=0, v_kbt=0.0),
        _expanded_record(replica_idx=1, score_scale=0.9, walker_idx=2, v_kbt=1.5),
    ]
    path = tmp_path / "expanded_journal.jsonl"
    save_expanded_journal_jsonl(path, records)
    restored = load_expanded_journal_jsonl(path)
    assert restored == records
    assert expanded_records_from_payload(expanded_records_to_payload(records)) == records


def test_deposit_one_bucket_journals_expanded_observations_before_delta_f_moves() -> None:
    """``v_kbt`` is the *pre-update* bias value, so a replay against the
    checkpointed (final) DeltaF recovers the direct SNIS reference weight."""
    bias = TorchOPESExpandedScorePT(
        kbt=2.5, score_scales=[1.0, 0.5], noise_scales=[1.0, 1.0], observation_steps=1,
    )
    cold = _sums(quad=0.5)
    hot = _sums(quad=20.0)
    replicas = [
        ReplicaState(
            config=ReplicaConfig(kbt=2.5, score_scale=1.0),
            path=SimpleNamespace(stat_sums=lambda s=cold: s),
            explore_bias=bias,
            group_idx=0,
        ),
        ReplicaState(
            config=ReplicaConfig(kbt=2.5, score_scale=0.5),
            path=SimpleNamespace(stat_sums=lambda s=hot: s),
            explore_bias=bias,
            group_idx=1,
        ),
    ]
    journal: list[ExpandedObservationRecord] = []

    branch = _deposit_one_bucket(
        replicas, (0, 1), mc_step=1, leading_ndim=None, expanded_journal=journal,
    )

    assert branch == "vanilla"
    assert len(journal) == 2
    # Before this tick's DeltaF update, the bias is uninitialized: v ≡ 0.
    assert journal[0].v_kbt == pytest.approx(0.0)
    assert journal[1].v_kbt == pytest.approx(0.0)
    assert journal[0].replica_idx == 0
    assert journal[1].replica_idx == 1
    assert journal[0].stat_sums == cold
    assert journal[1].stat_sums == hot
    assert bias.initialized  # the deposit itself did run


def test_pack_unpack_preserves_expanded_journal() -> None:
    rec = _expanded_record()
    state = OneOPESRunState(
        replicas=[_checkpoint_replica()],
        completed_round=3,
        exchange_round=1,
        replica0_terminals=[],
        replica0_samples=[],
        all_replica_samples=[],
        progress=OneOPESProgress(
            n_shoot=0, n_shoot_accepted=0, n_exchange=0, n_exchange_accepted=0, per_replica=[],
        ),
        expanded_journal=[rec],
    )
    payload = pack_run_state_payload(state)
    assert "expanded_journal" in payload
    restored, _bias = unpack_run_state_payload(payload)
    assert restored.expanded_journal == [rec]


def test_pack_omits_empty_expanded_journal() -> None:
    payload = pack_run_state_payload(_minimal_run_state())
    assert "expanded_journal" not in payload
    restored, _bias = unpack_run_state_payload(payload)
    assert restored.expanded_journal == []


def test_expanded_pt_reference_log_weights_is_log_w_alone_pre_init() -> None:
    """Before DeltaF is initialized, v(S) ≡ 0, so the reference weight
    reduces to the bare Girsanov log-weight log W_r(S)."""
    bias = TorchOPESExpandedScorePT(
        kbt=2.5, score_scales=[1.0, 0.5], noise_scales=[1.0, 1.0], observation_steps=100,
    )
    assert not bias.initialized
    records = [
        _expanded_record(replica_idx=0, sums=_sums(quad=0.5, linear=0.1), score_scale=1.0),
        _expanded_record(replica_idx=1, sums=_sums(quad=4.0, linear=-0.3), score_scale=0.5),
    ]
    log_w = expanded_pt_reference_log_weights(records, bias)
    expected_log_w_r = np.asarray(
        [
            joint_tempering_log_weight_from_sums(
                rec.stat_sums, score_scale=rec.score_scale, noise_scale=rec.noise_scale,
            )
            for rec in records
        ],
    )
    np.testing.assert_allclose(log_w, expected_log_w_r, atol=1e-12)


def test_expanded_pt_reference_log_weights_adds_v_over_kbt_after_init() -> None:
    bias = TorchOPESExpandedScorePT(
        kbt=2.5, score_scales=[1.0, 0.5], noise_scales=[1.0, 1.0], observation_steps=1,
    )
    bias.update_from_path_sums(_sums(quad=1.0, linear=0.5), mc_step=1)
    bias.update_from_path_sums(_sums(quad=3.0, linear=-0.2), mc_step=2)
    assert bias.initialized

    rec = _expanded_record(replica_idx=1, sums=_sums(quad=4.0, linear=-0.3), score_scale=0.5)
    log_w = expanded_pt_reference_log_weights([rec], bias)

    expected = float(bias.evaluate_from_sums(rec.stat_sums)) / bias.kbt + float(
        joint_tempering_log_weight_from_sums(
            rec.stat_sums, score_scale=rec.score_scale, noise_scale=rec.noise_scale,
        ),
    )
    assert log_w[0] == pytest.approx(expected, abs=1e-12)
    # v(S) is genuinely non-zero post-init, so this must differ from log W_r alone.
    assert log_w[0] != pytest.approx(
        float(
            joint_tempering_log_weight_from_sums(
                rec.stat_sums, score_scale=rec.score_scale, noise_scale=rec.noise_scale,
            ),
        ),
    )


def test_expanded_pt_reference_log_weights_empty() -> None:
    bias = TorchOPESExpandedScorePT(kbt=2.5, score_scales=[1.0, 0.5], noise_scales=[1.0, 1.0])
    assert expanded_pt_reference_log_weights([], bias).shape == (0,)


def test_write_expanded_pt_reweight_fes_matches_reference_log_weights(tmp_path: Path) -> None:
    bias = TorchOPESExpandedScorePT(
        kbt=2.5, score_scales=[1.0, 0.5], noise_scales=[1.0, 1.0], observation_steps=1,
    )
    bias.update_from_path_sums(_sums(quad=1.0, linear=0.5), mc_step=1)
    bias.update_from_path_sums(_sums(quad=3.0, linear=-0.2), mc_step=2)
    assert bias.initialized

    records = [
        _expanded_record(cv=(0.1,), mc_step=1, replica_idx=0, sums=_sums(quad=0.5, linear=0.1)),
        _expanded_record(
            cv=(0.4,), mc_step=2, replica_idx=1, score_scale=0.5, sums=_sums(quad=4.0, linear=-0.3),
        ),
        _expanded_record(
            cv=(-0.2,), mc_step=3, replica_idx=0, sums=_sums(quad=2.0, linear=0.2),
        ),
    ]
    out_path = tmp_path / "opes_expanded_pt_reweight_fes.json"

    summary = write_expanded_pt_reweight_fes(
        records,
        bias=bias,
        out_path=out_path,
        cv_index=0,
        kbt=2.5,
        sigma=0.1,
        grid_min=-1.0,
        grid_max=1.0,
        n_bins=20,
        burnin_fraction=0.0,
    )

    assert summary is not None
    assert summary["estimator"] == "opes_expanded_pt"
    assert summary["opes_expanded_pt_n_used"] == len(records)
    assert summary["n_samples"] == len(records)
    expected_log_w = expanded_pt_reference_log_weights(records, bias)
    expected_ess = effective_sample_size_np(
        np.exp(np.clip(expected_log_w - float(np.max(expected_log_w)), -700.0, 0.0)),
    )
    np.testing.assert_allclose(summary["effective_sample_size"], expected_ess, atol=1e-8)
    assert out_path.exists()


def test_write_expanded_pt_reweight_fes_empty_records_returns_none(tmp_path: Path) -> None:
    bias = TorchOPESExpandedScorePT(kbt=2.5, score_scales=[1.0, 0.5], noise_scales=[1.0, 1.0])
    out_path = tmp_path / "opes_expanded_pt_reweight_fes.json"
    assert (
        write_expanded_pt_reweight_fes(
            [],
            bias=bias,
            out_path=out_path,
            cv_index=0,
            kbt=2.5,
            sigma=0.1,
            grid_min=-1.0,
            grid_max=1.0,
        )
        is None
    )
    assert not out_path.exists()


def test_multithermal_journal_round_trip(tmp_path: Path) -> None:
    from tps_cofolding.evaluation.tps.deposit_journal import (
        MultithermalObservationRecord,
        load_multithermal_journal_jsonl,
        save_multithermal_journal_jsonl,
    )

    rec = MultithermalObservationRecord(
        cv=(0.4, 0.1),
        mc_step=3,
        replica_idx=4,
        walker_idx=0,
        path_eps_quadratic=1.0,
        path_score_linear=0.2,
        path_score_quadratic=0.3,
        path_noise_dof=8.0,
        score_scale=0.6,
        noise_scale=1.0,
        u_surrogate=1.25,
        v_mt_kbt=0.4,
    )
    path = tmp_path / "multithermal_journal.jsonl"
    save_multithermal_journal_jsonl(path, [rec])
    loaded = load_multithermal_journal_jsonl(path)
    assert loaded == [rec]


def test_composite_reference_log_weights_match_hand_snis() -> None:
    from tps_cofolding.evaluation.tps.deposit_journal import (
        MultithermalObservationRecord,
        composite_reference_log_weights,
    )
    from tps_cofolding.physics.bias.opes_expanded_gpu import TorchOPESExpanded
    from tps_cofolding.physics.bias.reweighting import evaluate_bias_kbt

    kernel = TorchOPESBias(
        ndim=1, kbt=2.5, barrier=20.0, biasfactor=10.0, pace=1,
        explore=True, fixed_sigma=0.1, device="cpu",
    )
    kernel.update(torch.tensor([0.3]), 1)
    mt = TorchOPESExpanded(kbt=2.5, temp_max=400.0, pace=1, observation_steps=1, device="cpu")
    mt.update(1.5, 1)
    mt.update(2.0, 2)
    sums = _sums(quad=0.4, linear=0.2)
    log_w_r = float(joint_tempering_log_weight_from_sums(sums, score_scale=0.7, noise_scale=1.0))
    dep = DepositRecord(
        cv=(0.3,),
        sigma=(0.1,),
        mc_step=2,
        replica_idx=4,
        walker_idx=0,
        path_eps_quadratic=sums.eps_quadratic,
        path_score_linear=sums.linear,
        path_score_quadratic=sums.quadratic,
        path_noise_dof=sums.noise_dof,
        explore_bias_kbt=0.0,
        bias_scale=1.0,
        score_scale=0.7,
        noise_scale=1.0,
        height_scale_live=1.0,
        log_path_weight=log_w_r,
    )
    mt_rec = MultithermalObservationRecord(
        cv=(0.3,),
        mc_step=2,
        replica_idx=4,
        walker_idx=0,
        path_eps_quadratic=sums.eps_quadratic,
        path_score_linear=sums.linear,
        path_score_quadratic=sums.quadratic,
        path_noise_dof=sums.noise_dof,
        score_scale=0.7,
        noise_scale=1.0,
        u_surrogate=-log_w_r,
        v_mt_kbt=0.0,
    )
    log_w = composite_reference_log_weights(
        [dep],
        [mt_rec],
        kernels={4: kernel},
        multithermals={4: mt},
    )
    expected = (
        float(evaluate_bias_kbt(kernel, torch.as_tensor(dep.cv, dtype=torch.float64)))
        + float(mt.evaluate(-log_w_r)) / 2.5
        + log_w_r
    )
    assert log_w[0] == pytest.approx(expected)


def _legacy_steer_row(rec: DepositRecord) -> dict:
    """A journal row as written before the OPES coordinate steering was removed.

    Those journals carried two audit columns, ``log_steer_rn`` and
    ``opes_steer_lambda``, that ``DepositRecord`` no longer has.
    """
    row = records_to_payload([rec])[0]
    row["log_steer_rn"] = 2.25
    row["opes_steer_lambda"] = 0.5
    return row


def test_records_from_payload_ignores_legacy_steer_columns() -> None:
    rec = _record(explore_bias_kbt=1.5)
    (restored,) = records_from_payload([_legacy_steer_row(rec)])
    assert restored == rec
    assert not hasattr(restored, "log_steer_rn")
    assert not hasattr(restored, "opes_steer_lambda")
    # The dropped columns never entered the SNIS logits.
    np.testing.assert_allclose(
        journal_height_scales([restored], "snis"),
        journal_height_scales([rec], "snis"),
    )


def test_jsonl_journal_with_legacy_steer_columns_loads(tmp_path: Path) -> None:
    rec = _record(mc_step=7)
    path = tmp_path / "deposit_journal.jsonl"
    path.write_text(json.dumps(_legacy_steer_row(rec)) + "\n", encoding="utf-8")
    assert load_deposit_journal_jsonl(path) == [rec]
    # A freshly written journal no longer carries the columns at all.
    save_deposit_journal_jsonl(path, [rec])
    assert "log_steer_rn" not in path.read_text(encoding="utf-8")
    assert "opes_steer_lambda" not in path.read_text(encoding="utf-8")


def test_checkpoint_payload_with_legacy_steer_columns_unpacks() -> None:
    rec = _record()
    packed = pack_run_state_payload(_minimal_run_state(journal=[rec]))
    packed["deposit_journal"] = [_legacy_steer_row(rec)]
    restored, _bias = unpack_run_state_payload(packed)
    assert restored.deposit_journal == [rec]

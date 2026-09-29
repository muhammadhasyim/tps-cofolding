"""MBAR-live and path-weighted shared OPES deposit mechanics."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tps_cofolding.evaluation.tps.mbar_live import (
    MbarLiveState,
    compute_deposit_height_scales,
    deposit_log_weight,
    mbar_live_ready,
    resolve_deposit_weight_mode,
)
from tps_cofolding.evaluation.tps.oneopes_checkpoint import (
    pack_run_state_payload,
    unpack_run_state_payload,
)
from tps_cofolding.evaluation.tps.oneopes_fes import (
    pooled_fes_out_path,
    resolve_fes_estimators,
)
from tps_cofolding.evaluation.tps.replica_exchange import OneOPESProgress, OneOPESRunState
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.tilt import PathStatSums


def _path_sums(*, linear: float = 0.0, quad: float = 1.0, dof: float = 4.0) -> PathStatSums:
    return PathStatSums(
        eps_quadratic=float(quad),
        linear=float(linear),
        quadratic=float(quad),
        noise_dof=float(dof),
    )


def test_deposit_weight_mode_vanilla_unchanged() -> None:
    """Vanilla explore batch deposition matches unweighted sequential updates."""
    torch.manual_seed(0)
    mc_step = 4
    cvs = torch.tensor([[0.2], [0.5], [0.8], [0.3]])

    seq = TorchOPESBias(
        ndim=1,
        kbt=1.0,
        biasfactor=10.0,
        device="cpu",
        explore=True,
        pace=1,
        deposit_weight_mode="vanilla",
    )
    bat = TorchOPESBias(
        ndim=1,
        kbt=1.0,
        biasfactor=10.0,
        device="cpu",
        explore=True,
        pace=1,
        deposit_weight_mode="vanilla",
    )

    for i in range(3):
        seq.update(torch.tensor([0.1 + 0.1 * i]), mc_step=i + 1)
        bat.update_batch(torch.tensor([[0.1 + 0.1 * i]]), mc_step=i + 1)

    for i in range(cvs.shape[0]):
        seq.update(cvs[i], mc_step=mc_step)
    bat.update_batch(cvs, mc_step=mc_step)

    assert seq.n_kernels == bat.n_kernels
    assert torch.allclose(seq.heights[: seq.n_kernels], bat.heights[: bat.n_kernels], atol=1e-4)
    assert seq.counter == bat.counter


def test_path_weight_explore_sum_weights_tracks_scales_not_exp_v() -> None:
    """Weighted explore must accumulate Σ W_r into sum_weights / kde_norm.

    Folding PLUMED ``exp(V/kT)`` into ``kde_norm`` mid-batch (while Zed is
    stale) collapses the norm after the first deposit and the next walker
    hits ``exp(700)`` overflow. Path/MBAR scales alone stay O(1).
    """
    torch.manual_seed(0)
    kbt = 2.4943398
    n_walkers = 8
    bias = TorchOPESBias(
        ndim=2,
        kbt=kbt,
        barrier=250.0,
        biasfactor=50.0,
        pace=1,
        fixed_sigma=[0.02, 0.02],
        sigma_min=[0.01, 0.01],
        explore=True,
        max_bias_height_kbt=1.0,
        deposit_weight_mode="path_weight",
        num_walkers=n_walkers,
        compression_threshold=0.5,
        recursive_merge=False,
        device="cpu",
        dtype=torch.float64,
    )
    scales = torch.ones(n_walkers, dtype=torch.float64)
    scales[1:] = 0.05
    # Skip the first-step no-op, then deposit one MW pace tick.
    bias.update_batch(0.05 * torch.randn(n_walkers, 2), mc_step=0, height_scales=scales)
    bias.update_batch(0.05 * torch.randn(n_walkers, 2), mc_step=1, height_scales=scales)

    sum_w = float(bias.sum_weights.item())
    kde_n = float(bias.kde_norm.item())
    assert sum_w < 1.0e6, f"sum_weights overflowed: {sum_w:g}"
    assert kde_n < 1.0e6, f"kde_norm overflowed: {kde_n:g}"
    # After one real deposit pass, norm ≈ Σ height_scales (init ε^prefactor ≈ 0).
    assert sum_w == pytest.approx(float(scales.sum().item()), rel=0.05, abs=0.05)
    assert kde_n == pytest.approx(sum_w, rel=1e-6, abs=1e-6)
    v_kbt = float(bias.evaluate(torch.zeros(2, dtype=torch.float64)).item()) / kbt
    assert abs(v_kbt) < 200.0, f"V/kBT still exploded: {v_kbt:g}"


def test_path_weight_downweights_hot_far_kernel() -> None:
    """Hot replica with large path penalty gets smaller deposit height than cold."""
    cold_sums = _path_sums(quad=0.5)
    hot_sums = _path_sums(quad=50.0)
    replicas = [
        SimpleNamespace(
            path=SimpleNamespace(stat_sums=lambda s=cold_sums: s),
            config=SimpleNamespace(score_scale=1.0, noise_scale=1.0),
            explore_bias=None,
            cv_committed=0.0,
        ),
        SimpleNamespace(
            path=SimpleNamespace(stat_sums=lambda s=hot_sums: s),
            config=SimpleNamespace(score_scale=1.0, noise_scale=1.3),
            explore_bias=None,
            cv_committed=0.0,
        ),
    ]
    scales, branch = compute_deposit_height_scales(
        replicas,
        deposit_weight_mode="path_weight",
        ladder=[
            {"replica_idx": 0, "gamma": 1.0, "c": 1.0, "bias_scale": 1.0},
            {"replica_idx": 1, "gamma": 1.0, "c": 1.3, "bias_scale": 1.0},
        ],
        mbar_live=None,
        leading_ndim=1,
    )
    assert branch == "path_weight"
    assert scales is not None
    assert float(scales[1]) < float(scales[0])


def test_mbar_live_deposit_weight_matches_offline_mbar() -> None:
    """Live deposit log weight matches MBAR formula at fixed f_j, N_j."""
    from tps_cofolding.physics.tilt import joint_tempering_log_weight_from_sums

    ladder = [
        {"replica_idx": 0, "gamma": 1.0, "c": 1.0, "bias_scale": 1.0},
        {"replica_idx": 1, "gamma": 0.5, "c": 1.0, "bias_scale": 1.0},
    ]
    live = MbarLiveState(
        free_energies=np.asarray([0.0, 0.2], dtype=np.float64),
        n_per_state=np.asarray([100.0, 100.0], dtype=np.float64),
        replica_of_state=(0, 1),
        epoch_of_state=(0, 0),
        ladder=ladder,
        overlap_min=0.5,
        ess_over_n=0.2,
        converged=True,
        last_refresh_round=100,
        n_samples_used=200,
    )
    sums = _path_sums(quad=2.0)
    log_w = deposit_log_weight(live, path_sums=sums, bias_kbt=0.1)
    u0 = joint_tempering_log_weight_from_sums(sums, score_scale=1.0, noise_scale=1.0) + 0.1
    u1 = joint_tempering_log_weight_from_sums(sums, score_scale=0.5, noise_scale=1.0) + 0.1
    expected = float(
        -np.logaddexp(
            np.log(100.0) + 0.0 - u0,
            np.log(100.0) + 0.2 - u1,
        ),
    )
    assert log_w == pytest.approx(expected, rel=1e-6)


def test_mbar_live_fallback_when_not_ready() -> None:
    """mbar_live falls back to path_weight until readiness gate passes."""
    replicas = [
        SimpleNamespace(
            path=SimpleNamespace(stat_sums=lambda: _path_sums(quad=1.0)),
            config=SimpleNamespace(score_scale=1.0, noise_scale=1.0),
            explore_bias=None,
            cv_committed=0.0,
        ),
    ]
    not_ready = MbarLiveState(
        free_energies=np.asarray([0.0], dtype=np.float64),
        n_per_state=np.asarray([10.0], dtype=np.float64),
        replica_of_state=(0,),
        epoch_of_state=(0,),
        ladder=[{"replica_idx": 0, "gamma": 1.0, "c": 1.0, "bias_scale": 1.0}],
        overlap_min=0.0,
        ess_over_n=0.001,
        converged=False,
        last_refresh_round=0,
        n_samples_used=10,
    )
    _, branch = compute_deposit_height_scales(
        replicas,
        deposit_weight_mode="mbar_live",
        ladder=not_ready.ladder,
        mbar_live=not_ready,
        leading_ndim=1,
        ess_min=0.01,
    )
    assert branch == "mbar_live_fallback"
    assert not mbar_live_ready(not_ready, ess_min=0.01)


def test_checkpoint_writes_both_estimators(tmp_path: Path) -> None:
    """Dual estimators resolve to distinct pooled FES filenames."""
    fes_cfg = {"estimators": ["per_replica", "mbar"]}
    assert resolve_fes_estimators(fes_cfg) == ["per_replica", "mbar"]
    assert pooled_fes_out_path("score_tempering", "per_replica") == (
        "all_replicas_score_reweight_fes.json"
    )
    assert pooled_fes_out_path("score_tempering", "mbar") == (
        "all_replicas_score_reweight_fes_mbar.json"
    )


def test_every_estimator_summary_key_names_the_file_it_was_written_to(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The checkpoint log loop resolves a filename for every returned key.

    ``_write_pooled_fes_estimators`` also returns the journal-replay composite
    FES under ``"composite"``, which ``pooled_fes_out_path`` rejects; resolving
    it there raised inside the checkpoint hook and logged "Checkpoint pooled FES
    failed: ... got 'composite'" on every composite cell although the file had
    been written.
    """
    import tps_cofolding.evaluation.tps.studies.oneopes as study

    written_to: dict[str, Path] = {}

    def _fake_pooled(samples, *, out_path, estimator, **kwargs):
        del samples, kwargs
        written_to[estimator] = Path(out_path)
        return {"n_samples": 1}

    def _fake_composite(deposit, mt, *, out_path, **kwargs):
        del deposit, mt, kwargs
        written_to["composite"] = Path(out_path)
        return {"n_samples": 1}

    monkeypatch.setattr(study, "write_pooled_reweight_fes", _fake_pooled)
    monkeypatch.setattr(study, "write_composite_reweight_fes", _fake_composite)
    summaries = study._write_pooled_fes_estimators(
        [],
        out_dir=tmp_path,
        fes_cfg={"estimators": ["per_replica", "opes", "mbar"]},
        cv_index=0,
        kbt=1.0,
        sigma=0.1,
        tempering_mode="score_tempering",
        replica_ladder=[],
        run_root=tmp_path,
        deposit_journal=[object()],
        composite_kernels={0: object()},
    )
    assert set(summaries) == {"per_replica", "opes", "mbar", "composite"}
    for estimator in summaries:
        name = study._estimator_fes_filename("score_tempering", estimator)
        assert written_to[estimator] == tmp_path / name, estimator
    assert study._estimator_fes_filename("score_tempering", "composite") == (
        study.COMPOSITE_JOURNAL_FES_FILENAME
    )


def test_mbar_live_state_roundtrip_checkpoint() -> None:
    """Deposit-weight fields survive pack/unpack of run state."""
    state = OneOPESRunState(
        replicas=[],
        completed_round=3,
        exchange_round=1,
        replica0_terminals=[],
        replica0_samples=[],
        all_replica_samples=[],
        progress=OneOPESProgress(
            n_shoot=0,
            n_shoot_accepted=0,
            n_exchange=0,
            n_exchange_accepted=0,
            per_replica=[],
        ),
        deposit_weight_mode="mbar_live",
        replica_ladder=[{"replica_idx": 0, "gamma": 1.0, "c": 1.0, "bias_scale": 1.0}],
        mbar_live_payload={
            "free_energies": [0.0],
            "n_per_state": [10.0],
            "replica_of_state": [0],
            "epoch_of_state": [0],
            "ladder": [{"replica_idx": 0, "gamma": 1.0, "c": 1.0, "bias_scale": 1.0}],
            "overlap_min": 0.5,
            "ess_over_n": 0.2,
            "converged": True,
            "last_refresh_round": 2,
            "n_samples_used": 10,
        },
        mbar_live_ess_min=0.02,
        mbar_live_overlap_min=0.1,
    )
    payload = pack_run_state_payload(state)
    restored, _ = unpack_run_state_payload(payload)
    assert restored.deposit_weight_mode == "mbar_live"
    assert restored.mbar_live_payload is not None
    assert restored.mbar_live_ess_min == pytest.approx(0.02)
    assert restored.mbar_live_overlap_min == pytest.approx(0.1)


def test_local_explore_forces_vanilla_mode() -> None:
    assert resolve_deposit_weight_mode("mbar_live", local_explore=True) == "vanilla"


def test_resolve_fes_estimators_backward_compat() -> None:
    assert resolve_fes_estimators({"estimator": "mbar"}) == ["mbar"]


def test_apply_deposit_weight_mode_path_weight_sibling() -> None:
    from generate_stochastic_heun_dense_yamls import apply_deposit_weight_mode

    campaign = {
        "name": "oneopes_cryptic_stochastic_heun_dense",
        "bias": {"params": {"barrier": 50.0}},
        "study": {"fes": {}},
    }
    out = apply_deposit_weight_mode(campaign, "path_weight")
    assert out["name"] == "oneopes_cryptic_stochastic_heun_dense_path_weight"
    assert out["bias"]["params"]["deposit_weight_mode"] == "path_weight"
    assert out["study"]["fes"]["estimators"] == ["per_replica", "mbar"]
    assert campaign["name"] == "oneopes_cryptic_stochastic_heun_dense"

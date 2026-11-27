"""MBAR pooled FES for composite cells with a multi-CV kernel.

``build_reduced_potential_matrix`` hands ``per_replica_bias_kbt_fn`` the
``(n_samples, n_cv)`` CV matrix as numpy. The composite callback passed each
numpy row to ``CompositeOpesBias.evaluate_kernel_kbt``, whose ``_leading_cv``
only recognised tensors, lists and tuples -- so a numpy row fell through to the
scalar branch and raised ``scalar CV cannot satisfy ndim=2``. The FES writer
caught that and silently fell back to the per-replica estimator
(``estimator_fallback_reason``), which is what every composite ablation cell
with two bias CVs was writing to ``all_replicas_score_reweight_fes_mbar.json``.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tps_cofolding.reweighting.pooled_mbar import build_reduced_potential_matrix
from tps_cofolding.tps.samples import ReplicaCVSample
from tps_cofolding.reweighting.pooled_mbar import per_replica_composite_bias_kbt_fn
from tps_cofolding.io.landscape_files import write_pooled_reweight_fes
from tps_cofolding.enhanced.composite.bias import CompositeOneOPESBias, _leading_cv
from tps_cofolding.enhanced.composite.multithermal import TorchOPESExpanded
from tps_cofolding.enhanced.opes.bias import TorchOPESBias

_KBT = 2.4943398
_DIM = 6


def _composite(score_scale: float, seed: int) -> CompositeOneOPESBias:
    kernel = TorchOPESBias(
        ndim=2,
        kbt=_KBT,
        barrier=20.0,
        biasfactor=8.0,
        pace=1,
        explore=False,
        fixed_sigma=[0.05, 0.05],
        device="cpu",
    )
    gen = torch.Generator().manual_seed(seed)
    for step in range(1, 13):
        kernel.update(torch.rand(2, generator=gen, dtype=torch.float64) * 0.5, step)
    mt = TorchOPESExpanded(
        kbt=_KBT, temp_max=400.0, pace=1, observation_steps=1, device="cpu",
    )
    mt.update(2.0, 1)
    return CompositeOneOPESBias(
        kernel=kernel,
        multithermal=mt,
        cv_names=("rmsd_to_state1", "rmsd_to_state2"),
        score_scale=score_scale,
        noise_scale=1.0,
    )


def _samples(n_per_rung: int = 60) -> list[ReplicaCVSample]:
    """Two rungs; three CVs per row (two bias CVs, then a dump-only CV)."""
    rng = np.random.default_rng(0)
    rows: list[ReplicaCVSample] = []
    for rung in (0, 1):
        for step in range(n_per_rung):
            eta = rng.normal(0.0, 1.0, size=_DIM)
            cv = tuple(float(v) for v in rng.uniform(0.0, 0.5, size=3))
            rows.append(
                ReplicaCVSample(
                    replica_idx=rung,
                    mc_step=step,
                    cv=cv,
                    explore_bias_kbt=0.0,
                    path_eps_quadratic=float(eta @ eta),
                    path_score_linear=float(rng.normal()),
                    path_score_quadratic=float(abs(rng.normal())),
                    path_noise_dof=float(_DIM),
                    tempering_mode="score",
                ),
            )
    return rows


def _ladder() -> list[dict[str, float]]:
    return [
        {"replica_idx": 0, "gamma": 1.0, "c": 1.0, "bias_scale": 1.0},
        {"replica_idx": 1, "gamma": 0.9, "c": 1.0, "bias_scale": 1.0},
    ]


def test_a_numpy_cv_row_is_a_sequence_not_a_scalar() -> None:
    row = np.asarray([0.1, 0.2, 0.3])
    torch.testing.assert_close(
        _leading_cv(row, 2), _leading_cv(tuple(row.tolist()), 2),
    )
    with pytest.raises(ValueError, match="need 2"):
        _leading_cv(np.asarray([0.1]), 2)


def test_per_rung_bias_matches_row_by_row_evaluation() -> None:
    composites = {0: _composite(1.0, seed=1), 1: _composite(0.9, seed=2)}
    samples = _samples()
    fn = per_replica_composite_bias_kbt_fn(composites, samples)
    cv = np.asarray([row.cv for row in samples], dtype=np.float64)
    for rung, bias in composites.items():
        got = fn(rung, 0, cv)
        want = np.asarray(
            [
                bias.evaluate_kernel_kbt(tuple(row.cv))
                + bias.evaluate_multithermal_kbt(row.stat_sums)
                for row in samples
            ],
        )
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=0.0)
        assert np.ptp(got) > 0.0, "kernel must be non-trivial for the check to bite"


def test_reduced_potentials_build_with_a_two_cv_composite() -> None:
    composites = {0: _composite(1.0, seed=1), 1: _composite(0.9, seed=2)}
    samples = _samples()
    states = build_reduced_potential_matrix(
        samples,
        ladder=_ladder(),
        per_replica_bias_kbt_fn=per_replica_composite_bias_kbt_fn(composites, samples),
    )
    assert np.all(np.isfinite(states.u_kn))


def test_mbar_pairs_each_cv_row_with_its_own_sample() -> None:
    """MBAR sees fewer rows than the callback captured (burn-in, filtering).

    The callback used to pair CV row ``i`` with the ``i``-th *captured* sample:
    once burn-in dropped rows that was an IndexError at the end, and silently
    the wrong sample's path statistics before it.
    """
    composites = {0: _composite(1.0, seed=1), 1: _composite(0.9, seed=2)}
    samples = _samples()
    kept = samples[17:]  # what MBAR retains after a burn-in cut
    states = build_reduced_potential_matrix(
        kept,
        ladder=_ladder(),
        per_replica_bias_kbt_fn=per_replica_composite_bias_kbt_fn(composites, samples),
    )
    from tps_cofolding.enhanced.tempering.path_weight import joint_tempering_log_weight_from_sums

    for k, rung in enumerate(_ladder()):
        bias = composites[rung["replica_idx"]]
        want = np.asarray(
            [
                joint_tempering_log_weight_from_sums(
                    row.stat_sums, score_scale=rung["gamma"], noise_scale=rung["c"],
                )
                + bias.evaluate_kernel_kbt(tuple(row.cv))
                + bias.evaluate_multithermal_kbt(row.stat_sums)
                for row in kept
            ],
        )
        np.testing.assert_allclose(states.u_kn[k], want, rtol=1e-12, atol=1e-12)


def test_a_misaligned_direct_call_fails_loudly() -> None:
    composites = {0: _composite(1.0, seed=1)}
    samples = _samples()
    fn = per_replica_composite_bias_kbt_fn(composites, samples)
    cv = np.asarray([row.cv for row in samples[5:]], dtype=np.float64)
    with pytest.raises(ValueError, match="CV rows"):
        fn(0, 0, cv)


def test_composite_mbar_fes_is_honoured_not_a_fallback(tmp_path) -> None:
    composites = {0: _composite(1.0, seed=1), 1: _composite(0.9, seed=2)}
    samples = _samples()
    summary = write_pooled_reweight_fes(
        samples,
        out_path=tmp_path / "all_replicas_score_reweight_fes_mbar.json",
        cv_index=0,
        kbt=_KBT,
        sigma=0.05,
        grid_min=0.0,
        grid_max=0.5,
        n_bins=16,
        # The production default: MBAR solves on the post-burn-in rows only.
        burnin_fraction=0.1,
        estimator="mbar",
        replica_ladder=_ladder(),
        per_replica_bias_kbt_fn=per_replica_composite_bias_kbt_fn(composites, samples),
        bias_sharing="per_group",
        backend="numpy",
        device="cpu",
    )
    assert summary is not None
    assert "estimator_fallback_reason" not in summary, summary.get(
        "estimator_fallback_reason",
    )
    assert summary["estimator"] == "mbar"

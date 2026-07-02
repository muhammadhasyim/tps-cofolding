"""Workstream D bugfix tests for asbs_sampler_evaluator.py."""

from __future__ import annotations

import numpy as np
import pytest

from tps_cofolding.evaluation.asbs_sampler_evaluator import compute_asbs_sampler_metrics
from tps_cofolding.evaluation.distribution_metrics import wasserstein_1d


def _tetrahedron(offset: np.ndarray) -> np.ndarray:
    base = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
        dtype=np.float64,
    )
    return base + offset


def test_energy_and_dist_metrics_named_w1_not_w2() -> None:
    ref = _tetrahedron(np.zeros(3))[None]
    gen = _tetrahedron(np.array([0.5, 0.0, 0.0]))[None]
    gen_e = np.array([0.0, 1.0, 2.0])
    ref_e = np.array([0.0, 1.5, 2.5])

    metrics = compute_asbs_sampler_metrics(
        gen,
        ref,
        gen_energies=gen_e,
        ref_energies=ref_e,
    )

    assert "energy_w1" in metrics
    assert "dist_w1" in metrics
    assert "energy_w2" not in metrics
    assert "dist_w2" not in metrics

    gen_dists = np.linalg.norm(gen[0, :, None, :] - gen[0, None, :, :], axis=-1)
    ref_dists = np.linalg.norm(ref[0, :, None, :] - ref[0, None, :, :], axis=-1)
    tri = np.triu(np.ones((4, 4), dtype=bool), k=1)
    expected_dist = float(
        wasserstein_1d(gen_dists[tri].ravel(), ref_dists[tri].ravel())
    )
    expected_energy = float(wasserstein_1d(gen_e, ref_e))

    assert metrics["dist_w1"] == pytest.approx(expected_dist)
    assert metrics["energy_w1"] == pytest.approx(expected_energy)


def test_struct_w2_alias_removed() -> None:
    ref = _tetrahedron(np.zeros(3))[None]
    gen = np.stack([_tetrahedron(np.zeros(3)), _tetrahedron(np.array([0.2, 0.0, 0.0]))])

    metrics = compute_asbs_sampler_metrics(gen, ref)

    assert "coverage_rmsd_p50" in metrics
    assert "struct_w2" not in metrics
    assert np.isfinite(metrics["coverage_rmsd_p50"])

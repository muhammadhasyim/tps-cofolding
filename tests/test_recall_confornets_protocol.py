"""ConforNets-protocol success@B / geometric filter tests."""

from __future__ import annotations

import numpy as np

from tps_cofolding.evaluation.suite.recall import (
    CONFORNETS_TAU_A,
    bootstrap_success_at_b,
    filter_geometrically_valid,
    geometric_validity_mask,
    success_at_b,
)
from tps_cofolding.evaluation.suite.usalign import kabsch_rmsd


def test_confornets_tau_table() -> None:
    assert CONFORNETS_TAU_A["crypticpocket"] == 1.0
    assert CONFORNETS_TAU_A["membrane"] == 2.0
    assert CONFORNETS_TAU_A["domainmotion"] == 3.0


def test_bootstrap_success_at_b_perfect() -> None:
    rmsd = np.zeros(50)
    stat = bootstrap_success_at_b(rmsd, tau=1.0, b=10, n_boot=50, seed=0)
    assert stat.mean == 1.0


def test_bootstrap_success_at_b_none() -> None:
    rmsd = np.full(50, 10.0)
    stat = bootstrap_success_at_b(rmsd, tau=1.0, b=10, n_boot=50, seed=0)
    assert stat.mean == 0.0


def test_hypergeometric_matches_pool() -> None:
    assert success_at_b(k=5, n=10, b=3) > 0.0
    assert success_at_b(k=0, n=10, b=3) == 0.0
    assert success_at_b(k=10, n=10, b=3) == 1.0


def test_geometric_validity_rejects_collapsed() -> None:
    # Healthy chain: consecutive Cα ~3.8 Å
    n = 8
    ca = np.zeros((n, 3), dtype=np.float64)
    ca[:, 0] = np.arange(n) * 3.8
    coords = ca[None, :, :]
    assert geometric_validity_mask(coords)[0]

    # Collapsed: all atoms on top of each other
    bad = np.zeros((1, n, 3), dtype=np.float64)
    assert not geometric_validity_mask(bad)[0]


def test_filter_geometrically_valid() -> None:
    n = 6
    good = np.zeros((n, 3))
    good[:, 0] = np.arange(n) * 3.8
    bad = np.zeros((n, 3))
    coords = np.stack([good, bad], axis=0)
    rmsd = np.array([0.5, 0.5])
    c2, r2 = filter_geometrically_valid(coords, rmsd)
    assert c2.shape[0] == 1
    assert r2.shape[0] == 1


def test_kabsch_rmsd_identical() -> None:
    x = np.random.randn(20, 3)
    assert kabsch_rmsd(x, x) < 1e-6

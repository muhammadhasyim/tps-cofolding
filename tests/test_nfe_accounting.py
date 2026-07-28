"""Tests for denoiser NFE accounting."""

from __future__ import annotations

from tps_cofolding.evaluation.nfe_accounting import (
    get_nfe_counter,
    iid_nfe_from_config,
    increment_nfe,
    reset_nfe_counter,
    snapshot_nfe,
)


def test_nfe_counter_increments_and_resets() -> None:
    reset_nfe_counter()
    assert get_nfe_counter() == 0
    increment_nfe(3)
    increment_nfe(2)
    assert get_nfe_counter() == 5
    reset_nfe_counter()
    assert get_nfe_counter() == 0


def test_snapshot_includes_method() -> None:
    reset_nfe_counter()
    increment_nfe(10)
    snap = snapshot_nfe(method="tps_opes_pt", n_samples=4, n_mc_rounds=100, n_replicas=8)
    assert snap.n_model_forwards == 10
    assert snap.method == "tps_opes_pt"
    assert snap.n_replicas == 8


def test_iid_nfe_formula() -> None:
    assert iid_nfe_from_config(n_samples=50, n_diffusion_steps=32, recycling_steps=1) == 50 * 32 * 2

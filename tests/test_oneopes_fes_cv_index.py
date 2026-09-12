"""Tests for replica-0 FES cv_index resolution."""

from __future__ import annotations

import numpy as np
import pytest

from tps_cofolding.evaluation.tps.oneopes_fes import Replica0Sample, compute_replica0_reweight_fes
from tps_cofolding.evaluation.tps.oneopes_cv_dump import stored_replica0_cv_names
from tps_cofolding.evaluation.tps.studies.oneopes import (
    _resolve_reweight_cv_index,
)


def test_stored_replica0_cv_names_psi_only() -> None:
    assert stored_replica0_cv_names(["psi"], ()) == ["psi"]


def test_resolve_reweight_cv_index_psi_with_single_column() -> None:
    stored = ["psi"]
    assert _resolve_reweight_cv_index("psi", stored_cv_names=stored, sample_cv_len=1) == 0


def test_resolve_reweight_cv_index_rejects_out_of_range() -> None:
    with pytest.raises(ValueError, match="maps to index 1"):
        _resolve_reweight_cv_index(
            "psi",
            stored_cv_names=["phi", "psi"],
            sample_cv_len=1,
        )


def test_reweight_fes_nonflat_for_psi_only_samples() -> None:
    """Regression: psi-only samples must not yield an all-zero FES."""
    samples = [
        Replica0Sample(mc_step=i, cv=(float(x),), explore_bias_kbt=0.0)
        for i, x in enumerate(
            [-2.5, -1.0, 0.0, 0.5, 1.2, 2.0, -0.3, 1.8, -1.5, 0.2],
        )
    ]
    out = compute_replica0_reweight_fes(
        samples,
        cv_index=0,
        kbt=2.4943398,
        sigma=0.2,
        grid_min=-3.14,
        grid_max=3.14,
        n_bins=50,
        burnin_fraction=0.0,
        period=6.283185307179586,
    )
    fes = out["fes_kbt"]
    assert float(fes.max() - fes.min()) > 0.1


def test_reweight_fes_device_cpu_matches_default() -> None:
    samples = [
        Replica0Sample(mc_step=i, cv=(float(x),), explore_bias_kbt=0.1 * float(i))
        for i, x in enumerate([-2.0, -1.0, 0.0, 0.5, 1.2, 2.0])
    ]
    kwargs = dict(
        cv_index=0,
        kbt=2.4943398,
        sigma=0.2,
        grid_min=-3.0,
        grid_max=3.0,
        n_bins=21,
        burnin_fraction=0.0,
    )
    default = compute_replica0_reweight_fes(samples, **kwargs)
    on_cpu = compute_replica0_reweight_fes(samples, device="cpu", **kwargs)
    np.testing.assert_allclose(on_cpu["fes_kbt"], default["fes_kbt"], rtol=1.0e-10)

"""Local OPES bank diagnostics for r0 flattening (no Boltz restore)."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.diagnose_opes_r0_bias import (
    bias_potential_kbt,
    kernel_bank_report,
    summarize_bias_graph,
)
from tps_cofolding.physics.bias.checkpoint import BiasGraphCheckpoint, BiasNodeRecord


def _one_kernel_state(*, center0: float, height: float = 2.5) -> dict:
    return {
        "ndim": 1,
        "kbt": 2.5,
        "bias_prefactor": 7.0,
        "epsilon": 1e-6,
        "kernel_cutoff": 20.0,
        "zed": 1.0,
        "kde_norm": 1.0,
        "kernels": [{"center": [center0], "sigma": [0.15], "height": height}],
    }


def test_bias_potential_is_taller_at_the_kernel_center() -> None:
    state = _one_kernel_state(center0=1.0)
    v = bias_potential_kbt(state, np.array([[1.0], [3.0]]))
    assert v.shape == (2,)
    assert v[0] > v[1]
    assert np.isfinite(v).all()


def test_kernel_bank_report_counts_near_r0() -> None:
    state = {
        "kernels": [
            {"center": [1.00, 10.0], "sigma": [0.15, 18.0], "height": 1.0},
            {"center": [1.10, 12.0], "sigma": [0.15, 18.0], "height": 1.0},
            {"center": [3.50, 40.0], "sigma": [0.15, 18.0], "height": 1.0},
        ],
    }
    report = kernel_bank_report(state, r0_cv0=1.0, near_nm=0.25)
    assert report["n_kernels"] == 3
    assert report["cv0_min"] == pytest.approx(1.0)
    assert report["cv0_max"] == pytest.approx(3.5)
    assert report["n_near_r0"] == 2
    assert report["frac_near_r0"] == pytest.approx(2.0 / 3.0)


def test_summarize_bias_graph_reports_one_bank_per_group() -> None:
    g0 = _one_kernel_state(center0=1.0)
    g1 = _one_kernel_state(center0=3.0)
    graph = BiasGraphCheckpoint(
        nodes={
            "bank0": BiasNodeRecord("bank0", "TorchOPESBias", state=g0),
            "bank1": BiasNodeRecord("bank1", "TorchOPESBias", state=g1),
        },
        replica_slots=[
            {"explore": "bank0"},
            {"explore": "bank0"},
            {"explore": "bank1"},
        ],
    )
    out = summarize_bias_graph(graph, r0_cv0=1.0, occupancy={"r0_occupancy": 0.1})
    assert out["n_banks"] == 2
    assert out["n_slots"] == 3
    assert out["group0_n_slots"] == 2
    assert out["occupancy"]["r0_occupancy"] == pytest.approx(0.1)
    assert out["group0"]["n_kernels"] == 1
    assert out["group0"]["v_kbt_at_r0"] > out["group0"]["v_kbt_far"]

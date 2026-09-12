"""Stage-timing helpers for scripts/bench_fes_four.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from tps_cofolding.evaluation.tps.deposit_journal import DepositRecord

_REPO = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO / "scripts" / "bench_fes_four.py"


def _load_bench():
    spec = importlib.util.spec_from_file_location("bench_fes_four", _SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def bench():
    return _load_bench()


def test_time_mbar_backends_are_finite_and_close(bench):
    rng = np.random.default_rng(0)
    n_states, n_per = 8, 80
    x_n = np.concatenate([rng.normal(float(k), 1.0, size=n_per) for k in range(n_states)])
    u_kn = np.stack([0.5 * (x_n - float(k)) ** 2 for k in range(n_states)])
    n_k = np.full(n_states, n_per, dtype=np.float64)
    t_numpy, f_numpy = bench._time_mbar(u_kn, n_k, backend="numpy", device="cpu")
    t_torch, f_torch = bench._time_mbar(u_kn, n_k, backend="torch", device="cpu")
    assert t_numpy > 0.0
    assert t_torch > 0.0
    np.testing.assert_allclose(f_torch, f_numpy, atol=1.0e-6)


def test_time_journal_1d_and_live_state_are_finite(bench):
    records = [
        DepositRecord(
            cv=(0.1 * i, 0.05),
            sigma=(0.05, 0.05),
            mc_step=i,
            replica_idx=0,
            walker_idx=0,
            path_eps_quadratic=1.0,
            path_score_linear=0.0,
            path_score_quadratic=1.0,
            path_noise_dof=4.0,
            explore_bias_kbt=0.0,
            bias_scale=1.0,
            score_scale=1.0,
            noise_scale=1.0,
            height_scale_live=1.0,
            log_path_weight=0.0,
        )
        for i in range(12)
    ]
    t_1d = bench._time_journal_1d(records, n_grid=32, backend="torch", device="cpu")
    assert t_1d > 0.0
    t_live = bench._time_live_state(n_kernels=4, n_grid=16, device="cpu")
    assert t_live > 0.0


def test_bench_stage_keys_include_mbar_and_live(bench, tmp_path):
    out = tmp_path / "bench.json"
    rc = bench.main(["--n-deposits", "16", "--n-grid", "12", "--out-json", str(out)])
    assert rc == 0
    payload = json.loads(out.read_text())
    for key in (
        "journal_numpy_s",
        "journal_torch_s",
        "journal_1d_s",
        "mbar_numpy_s",
        "mbar_torch_s",
        "live_state_s",
    ):
        assert key in payload
        assert float(payload[key]) >= 0.0

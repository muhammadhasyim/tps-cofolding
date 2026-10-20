"""``basin_fes_by_method.surface`` on an i.i.d. cell: every draw kept under ``iid_burnin=0`` whatever estimator,
normalisation or bias timing is asked for (the alternative loader path returns weights already cut at the campaign's
burn-in, which ``iid_burnin`` could not undo; an i.i.d. cell has no bias, so it is loaded through the uniform path)."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.progress_report import basin_fes_by_method as bfm
from scripts.progress_report import convergence_basins as cb

N = 1000


def _fake_rows(calls: list):
    def load_rows(target, method, cell, estimator="snis", normalization="pooled", bias_timing=None):
        calls.append({"estimator": estimator, "normalization": normalization, "bias_timing": bias_timing})
        rng = np.random.default_rng(0)
        step = np.repeat(np.arange(N // 10), 10)
        raw = np.zeros(N)
        if (estimator, normalization, bias_timing) != ("snis", "pooled", "post"):
            # the alternative path: -inf before the campaign's burn-in
            raw[~cb.burnin_mask(step, np.zeros(N, dtype=int), int(step.max()), 0.4)] = -np.inf
        return {"step": step, "ridx": np.zeros(N, dtype=int), "raw": raw, "cv": rng.uniform(0, 1, (N, 2)),
                "names": ["a", "b"], "burnin": 0.4}
    return load_rows


T = {"nb": 4, "labels": np.ones((4, 4), dtype=int).tolist(), "basins": [{}], "cv_x": "a", "cv_y": "b",
     "x": [0.0, 1.0], "y": [0.0, 1.0]}


@pytest.mark.parametrize("kw", [{}, {"bias_timing": "pre"}, {"estimator": "mbar"}, {"normalization": "per_walker"}])
def test_iid_keeps_every_draw(monkeypatch, kw):
    calls: list = []
    monkeypatch.setattr(cb, "load_rows", _fake_rows(calls))
    s = bfm.surface("t", "iid", T, [], iid_burnin=0.0, **kw)
    assert calls[-1] == {"estimator": "snis", "normalization": "pooled", "bias_timing": "post"}
    assert s["n"] == N and s["burnin"] == 0.0


def test_biased_cell_keeps_requested_options(monkeypatch):
    calls: list = []
    monkeypatch.setattr(cb, "load_rows", _fake_rows(calls))
    s = bfm.surface("t", "opes_metad", T, [], iid_burnin=0.0, bias_timing="pre")
    assert calls[-1]["bias_timing"] == "pre"
    assert s["n"] == int(0.6 * N)

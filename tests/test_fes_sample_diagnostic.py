"""Tests for sample-location FES diagnostics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.fes_sample_diagnostic import (
    _burnin_rows,
    _grid_edges,
    _histogram_counts,
    plot_sample_diagnostic,
)


def _minimal_dump(*, n_per_rep: int = 40) -> dict:
    grid0 = np.linspace(0.0, 4.0, 5)
    grid1 = np.linspace(0.0, 4.0, 5)
    samples = []
    idx = 0
    for rep in range(2):
        for j in range(n_per_rep):
            samples.append(
                {
                    "replica_idx": rep,
                    "mc_step": idx,
                    "cv": [float(rep) + 0.1 * j, float(j % 5)],
                    "explore_bias_kbt": 0.0,
                    "log_path_weight": 0.0,
                    "replica_score_scale": 1.0,
                    "tempering_mode": "score_tempering",
                    "frozen_bias_kbt": None,
                },
            )
            idx += 1
    _, _, edges0, edges1 = _grid_edges(
        {"grid0": grid0.tolist(), "grid1": grid1.tolist()},
    )
    xy = np.asarray([[s["cv"][0], s["cv"][1]] for s in samples], dtype=np.float64)
    hist = _histogram_counts(xy, edges0, edges1)
    return {
        "dump_cvs": ["cv0", "cv1"],
        "grid0": grid0.tolist(),
        "grid1": grid1.tolist(),
        "density": (hist / max(hist.max(), 1.0)).tolist(),
        "per_replica_density": {
            "0": hist.tolist(),
            "1": hist.tolist(),
        },
        "fes_kbt": np.zeros_like(hist).tolist(),
        "n_total": len(samples),
        "n_samples": len(samples),
        "burnin_fraction": 0.1,
        "samples": samples,
    }


def test_burnin_rows_trims_prefix() -> None:
    dump = _minimal_dump(n_per_rep=20)
    rows = _burnin_rows(dump["samples"], burnin_fraction=0.1)
    assert len(rows) == 36


def test_histogram_counts_shape_matches_grid() -> None:
    dump = _minimal_dump()
    grid0, grid1, edges0, edges1 = _grid_edges(dump)
    rows = _burnin_rows(dump["samples"], burnin_fraction=0.0)
    xy = np.asarray([row.cv[:2] for row in rows], dtype=np.float64)
    hist = _histogram_counts(xy, edges0, edges1)
    assert hist.shape == (len(grid1), len(grid0))
    assert hist.sum() <= len(rows)
    assert hist.sum() >= len(rows) - 4


def test_plot_sample_diagnostic_writes_png(tmp_path: Path) -> None:
    dump = _minimal_dump()
    dump_path = tmp_path / "all_replicas_cv_dump.json"
    dump_path.write_text(json.dumps(dump))
    out = tmp_path / "diag.png"
    meta = plot_sample_diagnostic(
        dump,
        dump_path=dump_path,
        step=1000,
        model="test",
        target="toy",
        out_path=out,
    )
    assert out.is_file()
    assert meta["n_post_burnin"] > 0
    assert meta["occupied_bins_pooled"] >= 1

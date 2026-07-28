"""Tests for OneOPES terminal ensemble export and confidence join helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from tps_cofolding.evaluation.confidence_pli_report import _q1_confidence_vs_flexibility
from tps_cofolding.evaluation.tps.oneopes_fes import Replica0Sample
from tps_cofolding.evaluation.tps.terminal_ensemble_export import (
    TERMINAL_ENSEMBLE_FILENAME,
    compute_terminal_importance_weights,
    export_oneopes_terminals,
    terminals_to_coords,
    write_samples_parquet,
)


def test_terminals_to_coords_squeezes_walker_dim() -> None:
    terminals = [torch.randn(1, 4, 3), torch.randn(1, 4, 3)]
    coords = terminals_to_coords(terminals)
    assert coords.shape == (2, 4, 3)


def test_compute_terminal_importance_weights_normalizes() -> None:
    samples = [
        Replica0Sample(mc_step=1, cv=(0.1,), explore_bias_kbt=0.0),
        Replica0Sample(mc_step=2, cv=(0.2,), explore_bias_kbt=1.0),
    ]
    weights, method = compute_terminal_importance_weights(samples, kbt0=2.5)
    assert method == "opes_on_the_fly"
    assert weights.shape == (2,)
    assert np.isclose(weights.sum(), 1.0)


def test_export_oneopes_terminals_roundtrip(tmp_path: Path) -> None:
    ck_root = tmp_path / "checkpoints"
    gen = ck_root / "step_000000000001-gen0"
    rank = gen / "rank_000"
    rank.mkdir(parents=True)
    (ck_root / "LATEST").write_text("step_000000000001-gen0", encoding="utf-8")

    terminals = [torch.randn(5, 3), torch.randn(5, 3)]
    samples = [
        {
            "mc_step": 10,
            "cv": [0.1, 0.2],
            "explore_bias_kbt": 0.5,
            "clash_count": 2.0,
        },
        {
            "mc_step": 20,
            "cv": [0.3, 0.4],
            "explore_bias_kbt": 1.0,
            "clash_count": 4.0,
        },
    ]
    torch.save(
        {
            "schema_version": 2,
            "completed_round": 20,
            "replica0_terminals": terminals,
            "replica0_samples": samples,
        },
        rank / "state.pt",
    )

    out = tmp_path / "cell"
    summary = export_oneopes_terminals(ck_root, output_dir=out)
    assert summary["n_samples"] == 2
    ens = np.load(out / TERMINAL_ENSEMBLE_FILENAME)
    assert ens["coords"].shape == (2, 5, 3)
    assert ens["sample_cvs"].shape == (2, 2)
    assert ens["weights"].shape == (2,)
    assert float(ens["partial"]) == 0.0

    write_samples_parquet(
        out / "samples.parquet",
        [
            Replica0Sample(
                mc_step=10,
                cv=(0.1, 0.2),
                explore_bias_kbt=0.5,
                clash_count=2.0,
            ),
        ],
        ("cv_a", "cv_b"),
    )
    assert (out / "samples.parquet").is_file() or (out / "samples.csv").is_file()


def test_q1_plddt_rmsf_join_on_fake_ensemble() -> None:
    rng = np.random.default_rng(0)
    coords = rng.normal(size=(8, 6, 3))
    residue_plddt = np.linspace(90.0, 60.0, 6, dtype=np.float32)[None, :].repeat(8, axis=0)
    stats = _q1_confidence_vs_flexibility(coords, residue_plddt)
    assert stats["n_residues"] == 6
    assert np.isfinite(stats["spearman_plddt_minus_rmsf"])

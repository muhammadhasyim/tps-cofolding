"""Round 4 WS1: asbs_sampler_evaluator reference CV inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tps_cofolding.evaluation.asbs_sampler_evaluator import (
    compute_asbs_sampler_metrics,
    load_reference_cv_npz,
)


def test_load_reference_cv_npz_auto_detects_ligand_arrays(tmp_path: Path) -> None:
    path = tmp_path / "ref.npz"
    np.savez(
        path,
        ligand_rmsd=np.linspace(0.1, 0.5, 20),
        ligand_contacts=np.linspace(4.0, 12.0, 20),
    )
    loaded = load_reference_cv_npz(path)
    assert set(loaded) == {"ligand_rmsd", "ligand_contacts"}


def test_compute_asbs_sampler_metrics_infers_ligand_cv_names_from_npz(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "ref.npz"
    np.savez(
        path,
        ligand_rmsd=np.linspace(0.2, 0.6, 30),
        ligand_contacts=np.linspace(5.0, 10.0, 30),
    )
    gen = np.random.default_rng(0).normal(size=(4, 6, 3))
    ref = np.random.default_rng(1).normal(size=(2, 6, 3))

    def _fake_generated_cv_samples(generated, reference_ang, cv_names, **kwargs):
        n = int(np.asarray(generated).shape[0])
        return {
            "ligand_rmsd": np.linspace(0.25, 0.55, n),
            "ligand_contacts": np.linspace(6.0, 9.0, n),
        }

    monkeypatch.setattr(
        "tps_cofolding.evaluation.asbs_sampler_evaluator.compute_generated_cv_samples",
        _fake_generated_cv_samples,
    )

    metrics = compute_asbs_sampler_metrics(
        gen,
        ref,
        reference_cv_npz=path,
        topo_npz=tmp_path / "dummy.npz",
    )
    assert "cv_ligand_rmsd_w1" in metrics
    assert "cv_ligand_contacts_w1" in metrics
    assert np.isfinite(metrics["cv_ligand_rmsd_w1"])

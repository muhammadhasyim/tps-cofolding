"""Integration test: paper rescore populates landscape.fes_rmse_kbt."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from tps_cofolding.evaluation.suite.paper_rescore import rescore_run_dir
from tps_cofolding.evaluation.tps.opes_fes_estimate import OpesKernelFesResult, save_opes_kernel_fes_npz


def _write_x1_cache(path: Path, coords: np.ndarray) -> None:
    np.savez(
        path,
        x1=coords.astype(np.float32),
        atom_mask=np.ones(len(coords), dtype=np.float32),
        cache_version="test",
        x1_source="test",
        pdb_id="test",
        target_name="test",
        h_provenance="test",
    )


def test_rescore_run_dir_populates_landscape_rmse(tmp_path: Path) -> None:
    ref_coords = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    cache_path = tmp_path / "bound.npz"
    _write_x1_cache(cache_path, ref_coords)

    manifest_path = tmp_path / "case.yaml"
    manifest = {
        "id": "rescore_landscape_smoke",
        "tier": "multistate",
        "references": {"bound": {"native_x1_npz": str(cache_path)}},
        "target_state": "bound",
        "basins": {
            "bound": {
                "ligand_rmsd": [0.0, 0.25],
                "ligand_contacts": [8.0, 999.0],
            },
        },
        "thresholds": {"tau_rmsd_nm": 0.25},
        "budget": {"b": 3, "n_boot": 50},
        "md_reference_fes": "reference_fes.npz",
    }
    manifest_path.write_text(yaml.safe_dump(manifest), encoding="utf-8")

    x = np.linspace(0.0, 1.0, 5)
    y = np.linspace(0.0, 10.0, 5)
    xx, yy = np.meshgrid(x, y, indexing="xy")
    ref_fes = (xx - 0.2) ** 2 + (yy - 5.0) ** 2 * 0.01
    ref_fes -= ref_fes.min()
    kbt = 2.4943398
    ref_npz = tmp_path / "reference_fes.npz"
    np.savez(
        ref_npz,
        x_centres=x,
        y_centres=y,
        fes_2d=ref_fes * kbt,
        fes_x=ref_fes.min(axis=0) * kbt,
        fes_y=ref_fes.min(axis=1) * kbt,
        kbt=kbt,
        cv_x="ligand_rmsd",
        cv_y="ligand_contacts",
    )

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    n = 6
    coords = ref_coords[None] + 0.02 * np.random.default_rng(0).standard_normal((n, 4, 3))
    sample_cvs = np.column_stack(
        [
            np.linspace(0.05, 0.20, n),
            np.linspace(9.0, 12.0, n),
        ]
    )
    np.savez(
        run_dir / "tps_terminal_ensemble.npz",
        coords=coords,
        weights=np.ones(n),
        sample_cvs=sample_cvs,
        cv_names=np.array(["ligand_rmsd", "ligand_contacts"]),
    )

    model_fes = OpesKernelFesResult(
        target_name="smoke",
        cv_x="ligand_rmsd",
        cv_y="ligand_contacts",
        x_centres=x,
        y_centres=y,
        fes_2d_kbt=ref_fes + 0.05,
        fes_x_kbt=(ref_fes + 0.05).min(axis=0),
        fes_y_kbt=(ref_fes + 0.05).min(axis=1),
        kbt=kbt,
        n_kernels=4,
    )
    save_opes_kernel_fes_npz(model_fes, run_dir / "model_fes_ligand_rmsd_ligand_contacts.npz")

    metrics_path = rescore_run_dir(manifest_path, run_dir, repo_root=tmp_path)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["baseline_mode"] == "enhanced_tps"
    landscape = metrics.get("landscape")
    assert landscape is not None
    rmse = landscape.get("fes_rmse_kbt")
    assert rmse is not None
    assert np.isfinite(rmse)
    assert rmse >= 0.0

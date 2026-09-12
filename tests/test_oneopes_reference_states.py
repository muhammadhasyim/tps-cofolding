"""OneOPES dual-state ``rmsd_to_*`` reference loading via study.reference_states."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tps_cofolding.evaluation.tps.studies import _kernel_build
from tps_cofolding.physics.bias.factory import BiasConfig
from tps_cofolding.data.native_targets.bm_target_pdb import save_x1_cache


def _write_native(tmp_path: Path, stem: str, coords: np.ndarray) -> Path:
    path = tmp_path / f"{stem}_native_x1.npz"
    x1 = torch.from_numpy(np.asarray(coords, dtype=np.float64)).unsqueeze(0)
    mask = torch.ones(1, coords.shape[0], dtype=torch.float32)
    save_x1_cache(x1, mask, path, x1_source="test", target_name=stem)
    return path


def test_load_reference_states_from_stems(tmp_path: Path) -> None:
    n_atoms = 8
    coords_a = np.zeros((n_atoms, 3), dtype=np.float64)
    coords_b = np.zeros((n_atoms, 3), dtype=np.float64)
    coords_b[:, 0] = 2.0
    _write_native(tmp_path, "state_a", coords_a)
    _write_native(tmp_path, "state_b", coords_b)

    campaign = {
        "system": {"benchmark": "pilot", "boltz_yaml": "data/boltz_yamls/pilot/demo.yaml"},
        "study": {
            "native_cache_dir": str(tmp_path),
            "reference_states": {
                "a": "state_a",
                "b": "state_b",
            },
        },
    }
    refs, sources = _kernel_build._load_reference_states(
        campaign,
        ["rmsd_to_a", "rmsd_to_b"],
    )
    assert set(refs) == {"a", "b"}
    assert sources == {"a": "test", "b": "test"}
    assert refs["a"][0].shape == (n_atoms, 3)
    assert refs["b"][0].shape == (n_atoms, 3)
    assert float(torch.norm(refs["b"][0] - refs["a"][0])) > 0.0


def test_load_reference_states_from_npz_paths(tmp_path: Path) -> None:
    coords = np.arange(15, dtype=np.float64).reshape(5, 3)
    path = _write_native(tmp_path, "dfg_in", coords)
    campaign = {
        "study": {
            "reference_states": {
                "dfg_in": {"native_x1_npz": str(path)},
            },
        },
    }
    refs, sources = _kernel_build._load_reference_states(campaign, ["rmsd_to_dfg_in"])
    assert "dfg_in" in refs
    assert sources["dfg_in"] == "test"
    assert refs["dfg_in"][0].shape == (5, 3)


def test_build_study_cv_fn_dual_rmsd_to_without_topo(tmp_path: Path) -> None:
    n_atoms = 6
    rng = np.random.default_rng(0)
    coords_a = rng.normal(size=(n_atoms, 3))
    # Non-rigid deformation so Kabsch-aligned RMSD remains nonzero.
    coords_b = coords_a.copy()
    coords_b[0] += np.array([3.0, 0.0, 0.0])
    coords_b[1] += np.array([0.0, 2.5, 0.0])
    _write_native(tmp_path, "dfg_in", coords_a)
    _write_native(tmp_path, "dfg_out", coords_b)

    campaign = {
        "system": {
            "benchmark": "pilot",
            "boltz_yaml": "data/boltz_yamls/pilot/src_dfg.yaml",
        },
        "study": {
            "native_cache_dir": str(tmp_path),
            "reference_states": {
                "dfg_in": "dfg_in",
                "dfg_out": "dfg_out",
            },
        },
    }
    bias = BiasConfig(
        engine="torch",
        method="opes_explore",
        kbt=2.4943398,
        pace=10,
        cvs=("rmsd_to_dfg_in", "rmsd_to_dfg_out"),
    )
    cv_fn = _kernel_build.build_study_cv_fn_with_context(campaign, bias)
    coords = torch.as_tensor(coords_a, dtype=torch.float64)
    vals = cv_fn(coords)
    assert vals.shape == (2,)
    # Self-RMSD to dfg_in ≈ 0; RMSD to dfg_out > 0 (nm after scaling).
    assert float(vals[0]) < 1e-5
    assert float(vals[1]) > 0.05


def test_load_reference_states_missing_raises() -> None:
    campaign = {
        "study": {
            "native_cache_dir": "cache/bm_targets/pilot",
            "reference_states": {"dfg_in": "kinase_dfg_in"},
        },
    }
    with pytest.raises(ValueError, match="missing reference_states"):
        _kernel_build._load_reference_states(
            campaign,
            ["rmsd_to_dfg_in", "rmsd_to_dfg_out"],
        )


def test_pad_reference_state_matches_live_boltz_width() -> None:
    ref = torch.arange(12, dtype=torch.float64).reshape(4, 3)
    padded, mask = _kernel_build._pad_reference_state(
        ref, None, n_live=8, state="dfg_in",
    )
    assert padded.shape == (8, 3)
    assert mask.shape == (8,)
    assert bool(mask[:4].all())
    assert not bool(mask[4:].any())
    assert torch.allclose(padded[:4], ref)
    assert torch.allclose(padded[4:], torch.zeros(4, 3, dtype=torch.float64))

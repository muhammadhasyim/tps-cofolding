"""OneOPES dual-state ``rmsd_to_*`` reference loading via study.reference_states."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tps_cofolding.campaign import cvs as _kernel_build
import tps_cofolding.cvs.reference_states as cvs_reference_states
from tps_cofolding.enhanced.from_campaign import BiasConfig
from tps_cofolding.io.native_cache import save_x1_cache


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
    refs, sources = cvs_reference_states._load_reference_states(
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
    refs, sources = cvs_reference_states._load_reference_states(campaign, ["rmsd_to_dfg_in"])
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
        cvs_reference_states._load_reference_states(
            campaign,
            ["rmsd_to_dfg_in", "rmsd_to_dfg_out"],
        )


def test_pad_reference_state_matches_live_boltz_width() -> None:
    ref = torch.arange(12, dtype=torch.float64).reshape(4, 3)
    padded, mask = cvs_reference_states._pad_reference_state(
        ref, None, n_live=8, state="dfg_in",
    )
    assert padded.shape == (8, 3)
    assert mask.shape == (8,)
    assert bool(mask[:4].all())
    assert not bool(mask[4:].any())
    assert torch.allclose(padded[:4], ref)
    assert torch.allclose(padded[4:], torch.zeros(4, 3, dtype=torch.float64))


def _rotation(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _keys(n_res: int) -> list[tuple[str, int, str]]:
    keys = []
    for r in range(1, n_res + 1):
        for a in ("N", "CA", "C", "O", "CB"):
            keys.append(("A", r, a))
    return keys


def test_reference_state_align_and_measure_residues(tmp_path: Path) -> None:
    """``align_residues`` superpose the fit, ``measure_residues`` are read, both on the named atoms."""
    from types import SimpleNamespace

    n_res = 12
    keys = _keys(n_res)
    n = len(keys)
    rng = np.random.default_rng(4)
    ref = rng.normal(size=(n, 3)) * 8.0
    _write_native(tmp_path, "dfg_in", ref)
    campaign = {
        "system": {"benchmark": "pilot", "boltz_yaml": "data/boltz_yamls/pilot/src_dfg.yaml"},
        "study": {
            "native_cache_dir": str(tmp_path),
            "reference_states": {
                "dfg_in": {
                    "native_x1_npz": str(tmp_path / "dfg_in_native_x1.npz"),
                    "align_residues": [[1, 8]],
                    "measure_residues": [[9, 12]],
                    "atoms": "CA",
                },
            },
        },
    }
    bias = BiasConfig(engine="torch", method="opes_explore", kbt=2.4943398, pace=10, cvs=("rmsd_to_dfg_in",))
    session = SimpleNamespace(boltz_atom_keys=keys, n_atoms=n, bundle=None)
    cv_fn = _kernel_build.build_study_cv_fn_with_context(campaign, bias, kernel_context={"session": session})

    # The complex rigidly moved, residues 9-12 displaced by 3 A: the CA of 9-12 read 0.3 nm.
    mobile = ref @ _rotation(0.8).T + np.array([2.0, 3.0, -1.0])
    moving = np.array([k[1] >= 9 for k in keys])
    mobile[moving] += np.array([3.0, 0.0, 0.0]) @ _rotation(0.8).T
    assert float(cv_fn(torch.as_tensor(mobile))) == pytest.approx(0.3, abs=1e-6)
    # CB atoms of the measured residues moved too, but only CA are read: same value when CB moves more.
    cb = np.array([k[1] >= 9 and k[2] == "CB" for k in keys])
    mobile[cb] += np.array([0.0, 5.0, 0.0])
    assert float(cv_fn(torch.as_tensor(mobile))) == pytest.approx(0.3, abs=1e-6)


def test_reference_state_selection_names_an_unknown_residue(tmp_path: Path) -> None:
    from types import SimpleNamespace

    keys = _keys(4)
    ref = np.random.default_rng(1).normal(size=(len(keys), 3))
    _write_native(tmp_path, "dfg_in", ref)
    campaign = {
        "system": {"benchmark": "pilot", "boltz_yaml": "data/boltz_yamls/pilot/src_dfg.yaml"},
        "study": {
            "native_cache_dir": str(tmp_path),
            "reference_states": {
                "dfg_in": {
                    "native_x1_npz": str(tmp_path / "dfg_in_native_x1.npz"),
                    "align_residues": [[1, 2]],
                    "measure_residues": [[30, 40]],
                },
            },
        },
    }
    bias = BiasConfig(engine="torch", method="opes_explore", kbt=2.4943398, pace=10, cvs=("rmsd_to_dfg_in",))
    session = SimpleNamespace(boltz_atom_keys=keys, n_atoms=len(keys), bundle=None)
    with pytest.raises(ValueError, match="measure_residues"):
        _kernel_build.build_study_cv_fn_with_context(campaign, bias, kernel_context={"session": session})

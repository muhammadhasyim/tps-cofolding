"""Unit tests for scripts/extract_fes_basin_structures.py."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO / "scripts" / "extract_fes_basin_structures.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("extract_fes_basin_structures", _SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mod():
    return _load_module()


def _two_well_dump() -> dict:
    ax0 = np.linspace(0.0, 4.0, 21)
    ax1 = np.linspace(0.0, 4.0, 21)
    fes = np.ones((21, 21), dtype=np.float64) * 10.0
    fes[5, 5] = 0.0
    fes[15, 15] = 1.5
    fes[10, :] = 8.0
    samples = [
        {
            "replica_idx": 0,
            "walker_idx": 1,
            "mc_step": 250,
            "cv": [ax0[5], ax1[5]],
        },
        {
            "replica_idx": 2,
            "walker_idx": 3,
            "mc_step": 250,
            "cv": [ax0[15], ax1[15]],
        },
        {
            "replica_idx": 0,
            "walker_idx": 0,
            "mc_step": 250,
            "cv": [2.0, 2.0],
        },
    ]
    return {
        "grid0": ax0.tolist(),
        "grid1": ax1.tolist(),
        "fes_kbt": fes.tolist(),
        "dump_cvs": ["cv0", "cv1"],
        "samples": samples,
    }


def _write_snapshot(run_dir: Path, step: int, *, replica: int, walker: int) -> Path:
    dest = run_dir / "checkpoints" / f"step_{step:012d}" / "structures"
    dest.mkdir(parents=True, exist_ok=True)
    coords = np.zeros((1, 2, 3), dtype=np.float32)
    coords[0, 0] = [float(replica), float(walker), float(step)]
    np.savez_compressed(
        dest / "all_walkers.npz",
        coords=coords,
        replica_idx=np.asarray([replica], dtype=np.int32),
        walker_idx=np.asarray([walker], dtype=np.int32),
        mc_step=np.asarray([step], dtype=np.int32),
        score_scale=np.asarray([1.0], dtype=np.float64),
        log_path_weight=np.asarray([0.0], dtype=np.float64),
    )
    cif = dest / f"r{replica:03d}_w{walker:03d}.cif"
    cif.write_text(f"data_r{replica}_w{walker}_s{step}\n", encoding="utf-8")
    return dest


def test_nearest_sample_picks_closest_cv(mod):
    samples = [
        {"replica_idx": 0, "walker_idx": 0, "mc_step": 1, "cv": [0.0, 0.0]},
        {"replica_idx": 1, "walker_idx": 2, "mc_step": 1, "cv": [3.0, 4.0]},
    ]
    hit = mod.nearest_sample(samples, (3.1, 3.9))
    assert hit["replica_idx"] == 1
    assert hit["walker_idx"] == 2


def test_nearest_sample_rejects_missing_cv(mod):
    with pytest.raises(ValueError, match="cv"):
        mod.nearest_sample([{"replica_idx": 0, "walker_idx": 0, "mc_step": 1}], (0.0, 0.0))


def test_basin_minima_from_dump_two_wells(mod):
    dump = _two_well_dump()
    minima = mod.basin_minima_from_dump(dump, max_fes_kbt=12.0)
    assert len(minima) >= 2
    assert minima[0]["fes_kbt"] == pytest.approx(0.0)
    assert minima[0]["cv"][0] == pytest.approx(dump["grid0"][5])
    assert minima[0]["cv"][1] == pytest.approx(dump["grid1"][5])


def test_resolve_structure_exact_step(mod, tmp_path: Path):
    _write_snapshot(tmp_path, 250, replica=2, walker=3)
    resolved = mod.resolve_structure(tmp_path, replica_idx=2, walker_idx=3, mc_step=250)
    assert resolved.cif_path.name == "r002_w003.cif"
    assert resolved.snapshot_step == 250
    assert resolved.coords[0, 0] == pytest.approx(2.0)


def test_resolve_structure_falls_back_to_earlier_snapshot(mod, tmp_path: Path):
    _write_snapshot(tmp_path, 250, replica=0, walker=1)
    resolved = mod.resolve_structure(tmp_path, replica_idx=0, walker_idx=1, mc_step=260)
    assert resolved.snapshot_step == 250
    assert resolved.cif_path.is_file()


def test_resolve_structure_missing_snapshot(mod, tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="structures"):
        mod.resolve_structure(tmp_path, replica_idx=0, walker_idx=0, mc_step=250)


def test_extract_basin_structures_writes_manifest_and_cifs(mod, tmp_path: Path):
    dump = _two_well_dump()
    ckpt = tmp_path / "checkpoints" / "step_000000000250"
    ckpt.mkdir(parents=True)
    (ckpt / "all_replicas_cv_dump.json").write_text(json.dumps(dump), encoding="utf-8")
    _write_snapshot(tmp_path, 250, replica=0, walker=1)
    _write_snapshot(tmp_path, 250, replica=2, walker=3)
    out_dir = tmp_path / "basin_reps"
    manifest = mod.extract_basin_structures(tmp_path, out_dir, max_fes_kbt=12.0)
    assert manifest["n_basins"] >= 2
    written = list(out_dir.glob("basin_*.cif"))
    assert len(written) >= 2
    payload = json.loads((out_dir / "basin_representatives.json").read_text(encoding="utf-8"))
    assert payload["n_basins"] == manifest["n_basins"]
    first = payload["basins"][0]
    assert first["replica_idx"] == 0
    assert first["walker_idx"] == 1
    assert Path(first["cif_path"]).is_file()

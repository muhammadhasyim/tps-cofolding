"""Guards for the TM_0287v2 MSA-depth sweep (no GPU)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_SWEEP = _REPO / "scripts" / "sweep_tm0287v2_msa.py"
_PLOT = _REPO / "scripts" / "plot_tm0287v2_msa_sweep.py"
_SUBMIT = _REPO / "scripts" / "submit_tm0287v2_msa_sweep.sh"
_SLURM = _REPO / "scripts" / "slurm" / "run_tm0287v2_msa_sweep.slurm"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def sweep():
    return _load(_SWEEP, "sweep_tm0287v2_msa")


def test_msa_depths_include_default_and_shallow(sweep) -> None:
    assert sweep.MSA_DEPTHS == (1024, 256, 64, 8)


def test_decode_job_covers_baseline_and_frozen_confornet(sweep) -> None:
    assert sweep.decode_job(0) == ("baseline", 1024)
    assert sweep.decode_job(3) == ("baseline", 8)
    assert sweep.decode_job(4) == ("confornet", 1024)
    assert sweep.decode_job(7) == ("confornet", 8)
    assert sweep.n_jobs() == 8


def test_discover_trained_confornets(sweep, tmp_path: Path) -> None:
    seed = tmp_path / "seed_0"
    seed.mkdir()
    (seed / "TM_0287v2_step_20_confornet_0.pt").write_bytes(b"x")
    (seed / "TM_0287v2_step_20_confornet_1.pt").write_bytes(b"x")
    (seed / "objective.txt").write_text("coord_mse\n")
    found = sweep.discover_trained_confornets(tmp_path)
    assert [p.name for p in found] == [
        "TM_0287v2_step_20_confornet_0.pt",
        "TM_0287v2_step_20_confornet_1.pt",
    ]


def test_confornet_arm_does_not_retrain(sweep) -> None:
    src = _SWEEP.read_text(encoding="utf-8")
    assert "run_diversity_seed" not in src
    assert "KConforNetManager" not in src
    assert "subsampled_all_msa_rows" in src


def test_submit_and_slurm_array_eight_jobs() -> None:
    submit = _SUBMIT.read_text(encoding="utf-8")
    slurm = _SLURM.read_text(encoding="utf-8")
    assert "--array=0-7" in submit
    assert "h200_public" in slurm
    assert "sweep_tm0287v2_msa.py" in slurm
    assert "6QV1_B.pt" not in submit

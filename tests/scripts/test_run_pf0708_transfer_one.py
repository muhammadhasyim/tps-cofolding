"""CLI and discovery for PF0708 ConforNet transfer / IID sampling."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO / "scripts" / "run_pf0708_transfer_one.py"


def _load():
    spec = importlib.util.spec_from_file_location("run_pf0708_transfer_one", _SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_xfer_requires_confornet_glob() -> None:
    mod = _load()
    with pytest.raises(SystemExit):
        mod.parse_args(
            [
                "--arm",
                "xfer",
                "--test-case",
                "melB",
                "--checkpoint",
                "ckpt.pt",
                "--assets-dir",
                "assets",
                "--output-dir",
                "out",
            ]
        )


def test_baseline_does_not_require_confornet_glob() -> None:
    mod = _load()
    args = mod.parse_args(
        [
            "--arm",
            "baseline",
            "--test-case",
            "melB",
            "--checkpoint",
            "ckpt.pt",
            "--assets-dir",
            "assets",
            "--output-dir",
            "out",
        ]
    )
    assert args.arm == "baseline"
    assert args.confornet_glob is None


def test_discover_step20_adapters(tmp_path: Path) -> None:
    mod = _load()
    root = tmp_path / "diversity" / "membrane" / "PF0708"
    for seed in (0, 1):
        seed_dir = root / f"seed_{seed}"
        seed_dir.mkdir(parents=True)
        for idx in (0, 1):
            (seed_dir / f"PF0708_step_20_confornet_{idx}.pt").write_bytes(b"x")
            (seed_dir / f"PF0708_step_5_confornet_{idx}.pt").write_bytes(b"x")
    found = mod.discover_adapters(root, save_step=20)
    assert len(found) == 4
    assert all("step_20" in path.name for path in found)


def test_dry_run_refuses_missing_batch(tmp_path: Path) -> None:
    mod = _load()
    assets = tmp_path / "assets"
    (assets / "membrane" / "batch").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="missing batch"):
        mod.require_batch(assets, "melB")


def test_dry_run_discovers_four_step20_adapters(tmp_path: Path) -> None:
    mod = _load()
    assets = tmp_path / "assets"
    batch = assets / "membrane" / "batch"
    batch.mkdir(parents=True)
    (batch / "melB.pt").write_bytes(b"batch")
    root = tmp_path / "diversity"
    for seed in (0, 1):
        seed_dir = root / f"seed_{seed}"
        seed_dir.mkdir(parents=True)
        for idx in (0, 1):
            (seed_dir / f"PF0708_step_20_confornet_{idx}.pt").write_bytes(b"x")
    pattern = str(root / "seed_*" / "PF0708_step_20_confornet_*.pt")
    assert mod.main(
        [
            "--arm",
            "xfer",
            "--test-case",
            "melB",
            "--checkpoint",
            "ckpt.pt",
            "--assets-dir",
            str(assets),
            "--output-dir",
            str(tmp_path / "out"),
            "--confornet-glob",
            pattern,
            "--dry-run",
        ]
    ) == 0


def test_submit_and_slurm_export_root_not_all() -> None:
    submit = (_REPO / "scripts" / "submit_pf0708_transfer.sh").read_text(encoding="utf-8")
    assert "--export=ALL" not in submit
    assert "rank_membrane_vs_pf0708.py" in submit
    assert "run_pf0708_transfer.slurm" in submit
    assert "run_pf0708_transfer_eval.slurm" in submit
    assert "SKIP:" in submit
    slurm = (_REPO / "scripts" / "slurm" / "run_pf0708_transfer.slurm").read_text(
        encoding="utf-8"
    )
    eval_slurm = (
        _REPO / "scripts" / "slurm" / "run_pf0708_transfer_eval.slurm"
    ).read_text(encoding="utf-8")
    for text in (slurm, eval_slurm):
        assert "resolve_membrane_job_root.sh" in text
        assert 'ROOT="$(cd "${_SCRIPT_DIR}/../.." && pwd)"' not in text
    assert "seed_*/PF0708_step_" in slurm
    assert "h200_public" not in slurm
    assert "gpu:h200" not in slurm
    assert "l40s_public,a100_chemistry" in slurm
    assert "--gres=gpu:1" in slurm

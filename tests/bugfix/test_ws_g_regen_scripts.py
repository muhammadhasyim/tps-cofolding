"""Workstream G bugfix tests for regen_*_tps_fes_plots.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np


class _FakeNpz:
    """Minimal NpzFile stand-in without a .get() method."""

    def __init__(self, arrays: dict[str, np.ndarray]) -> None:
        self.files = list(arrays.keys())
        self._arrays = arrays

    def __getitem__(self, key: str) -> np.ndarray:
        return self._arrays[key]


def test_regen_mdd_reads_partial_from_npz_files() -> None:
    z = _FakeNpz({"coords": np.zeros((2, 3, 3)), "partial": np.array(1)})
    partial = int(z["partial"]) if "partial" in z.files else 0
    assert partial == 1

    z_no_partial = _FakeNpz({"coords": np.zeros((2, 3, 3))})
    partial_missing = (
        int(z_no_partial["partial"]) if "partial" in z_no_partial.files else 0
    )
    assert partial_missing == 0

    source = Path(__file__).resolve().parents[2] / "scripts" / "regen_mdd_tps_fes_plots.py"
    text = source.read_text(encoding="utf-8")
    assert "z.get(" not in text
    assert '"partial" in z.files' in text


def test_regen_gb99dms_defaults_to_opes_fes_npz() -> None:
    source = Path(__file__).resolve().parents[2] / "scripts" / "regen_gb99dms_tps_fes_plots.py"
    text = source.read_text(encoding="utf-8")
    assert 'f"opes_fes_{args.cv_x}_{args.cv_y}.npz"' in text
    assert 'f"model_fes_{args.cv_x}_{args.cv_y}.npz"' not in text


def test_regen_torchmd_script_exists_with_torchmd_cache_defaults() -> None:
    script = Path(__file__).resolve().parents[2] / "scripts" / "regen_torchmd_tps_fes_plots.py"
    assert script.is_file(), "regen_torchmd_tps_fes_plots.py must exist"
    text = script.read_text(encoding="utf-8")
    assert "torchmd_all_atom" in text
    assert "cache/boltz_prep/torchmd" in text
    assert "outputs/torchmd_tps_fes" in text
    assert 'f"opes_fes_{args.cv_x}_{args.cv_y}.npz"' in text

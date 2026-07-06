"""Tests for safe NPZ loading."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tps_cofolding.io.npz_safe import NpzLoadError, safe_load_npz


def test_safe_load_npz_reads_valid_archive(tmp_path: Path) -> None:
    path = tmp_path / "ok.npz"
    np.savez_compressed(path, values=np.array([1.0, 2.0]))
    with safe_load_npz(path) as data:
        assert float(data["values"][0]) == 1.0


def test_safe_load_npz_raises_on_truncated_file(tmp_path: Path) -> None:
    path = tmp_path / "bad.npz"
    path.write_bytes(b"not a zip file")
    with pytest.raises(NpzLoadError, match="not a valid npz"):
        safe_load_npz(path)

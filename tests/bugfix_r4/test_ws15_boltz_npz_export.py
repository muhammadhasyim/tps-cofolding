"""Round 4 WS15: boltz_npz_export frame indexing."""

from __future__ import annotations

import numpy as np
import pytest

from tps_cofolding.io.boltz_npz_export import coords_frame_from_npz


class _FakeNPZ:
    def __init__(self, arrays: dict[str, np.ndarray]) -> None:
        self.files = list(arrays.keys())
        self._arrays = arrays

    def __getitem__(self, key: str) -> np.ndarray:
        return self._arrays[key]


def test_coords_frame_from_npz_rejects_out_of_bounds_frame_index() -> None:
    """Bug: out-of-range frame_idx raised IndexError instead of ValueError."""
    npz = _FakeNPZ({"coords": np.zeros((5, 10, 3), dtype=np.float32)})
    with pytest.raises(ValueError, match="frame_idx"):
        coords_frame_from_npz(npz, frame_idx=99, n_struct=10)


def test_coords_frame_from_npz_rejects_negative_out_of_bounds_frame_index() -> None:
    """Bug: negative frame_idx past start raised IndexError instead of ValueError."""
    npz = _FakeNPZ({"coords": np.zeros((5, 10, 3), dtype=np.float32)})
    with pytest.raises(ValueError, match="frame_idx"):
        coords_frame_from_npz(npz, frame_idx=-99, n_struct=10)

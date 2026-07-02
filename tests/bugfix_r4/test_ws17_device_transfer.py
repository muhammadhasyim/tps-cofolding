"""Round 4 WS17: device_transfer force buffer bounds."""

from __future__ import annotations

import numpy as np

from tps_cofolding.utils.device_transfer import write_forces_into_pinned_buffer


def test_write_forces_into_pinned_buffer_ignores_extra_batch_entries() -> None:
    """Bug: len(forces_list) > batch dim raised IndexError instead of truncating."""
    buf = np.zeros((2, 3, 3), dtype=np.float32)
    forces = [
        np.full((3, 3), 1.0, dtype=np.float32),
        np.full((3, 3), 2.0, dtype=np.float32),
        np.full((3, 3), 9.0, dtype=np.float32),
    ]
    write_forces_into_pinned_buffer(buf, forces, n_real=3)
    assert buf[0, 0, 0] == 1.0
    assert buf[1, 0, 0] == 2.0

"""Round 4 WS10: snapshot cache isolation and defer_numpy_coords."""

from __future__ import annotations

import numpy as np
import torch

from tps_cofolding.backends.boltz2.snapshot import BoltzSnapshot


def test_create_reversed_does_not_share_numpy_coords_cache() -> None:
    """Bug: create_reversed aliased _numpy_coords_cache with the original snapshot."""
    snap = BoltzSnapshot.from_gpu_batch(torch.tensor([[[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]]))
    _ = snap.coordinates
    rev = snap.create_reversed()
    assert snap._numpy_coords_cache is not None
    assert rev._numpy_coords_cache is not None
    rev._numpy_coords_cache[0, 0] = 99.0
    assert snap.coordinates[0, 0] != 99.0


def test_defer_numpy_coords_without_gpu_still_exposes_coordinates() -> None:
    """Bug: defer_numpy_coords=True without GPU tensor dropped host coordinates."""
    coords = np.arange(12, dtype=np.float32).reshape(4, 3)
    snap = BoltzSnapshot(coords, defer_numpy_coords=True)
    assert snap.coordinates.shape == (4, 3)
    np.testing.assert_allclose(snap.coordinates, coords)

"""Workstream E bugfix test: snapshot.lazy_numpy_coordinates (bug 13)."""

from __future__ import annotations

import numpy as np
import torch

from tps_cofolding.backends.boltz2.snapshot import BoltzSnapshot


def test_lazy_numpy_coordinates_drops_batch_dim():
    snap = BoltzSnapshot.from_gpu_batch(torch.zeros(1, 5, 3))
    arr = snap.lazy_numpy_coordinates()
    assert arr.shape == (5, 3)


def test_lazy_numpy_coordinates_matches_coordinates_shape():
    snap = BoltzSnapshot.from_gpu_batch(torch.randn(1, 7, 3))
    assert snap.lazy_numpy_coordinates().shape == snap.coordinates.shape


def test_lazy_numpy_coordinates_numpy_fallback():
    coords = np.zeros((4, 3), dtype=np.float32)
    snap = BoltzSnapshot(coords)
    arr = snap.lazy_numpy_coordinates()
    assert arr.shape == (4, 3)

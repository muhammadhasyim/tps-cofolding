"""Round 4 WS10: collective variable reference width alignment."""

from __future__ import annotations

import numpy as np

from tps_cofolding.backends.boltz.collective_variables import compute_simple_cvs


def test_compute_simple_cvs_accepts_longer_reference_than_structures() -> None:
    """Bug: longer reference_coords raised size mismatch against snapshot width."""
    structures = np.zeros((1, 5, 3), dtype=np.float64)
    reference = np.zeros((10, 3), dtype=np.float64)
    out = compute_simple_cvs(structures, reference)
    assert out["rmsd"].shape == (1,)
    assert np.isfinite(out["rmsd"][0])

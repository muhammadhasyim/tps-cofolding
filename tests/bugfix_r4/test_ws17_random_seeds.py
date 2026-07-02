"""Round 4 WS17: random_seeds numpy modulo collision."""

from __future__ import annotations

import numpy as np

from tps_cofolding.utils.random_seeds import seed_all


def test_seed_all_maps_max_uint32_seed_without_colliding_with_zero() -> None:
    """Bug: seed % (2**32 - 1) mapped both 0 and 2**32-1 to numpy seed 0."""
    seed_all(0)
    a = np.random.rand()

    seed_all(2**32 - 1)
    b = np.random.rand()

    assert a != b

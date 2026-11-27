"""RMSD measured on one atom set after superposing on another.

A conformational-state CV superposes on the part of the protein that does
not move (a kinase domain core) and measures the part that does (the
activation segment); one mask for both would let the moving part pull the
fit and dilute the reading over atoms that never move.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tps_cofolding.cvs.alignment import kabsch_rmsd_align_measure_torch, kabsch_rmsd_aligned_torch


def _rotation(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def test_core_superposition_reads_only_the_displaced_segment() -> None:
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(60, 3)) * 8.0
    core = np.zeros(60, dtype=bool)
    core[:40] = True
    segment = ~core
    # The whole complex rigidly moved, then the segment shifted by 3 A along x.
    mobile = ref @ _rotation(0.9).T + np.array([5.0, -1.0, 2.0])
    mobile[segment] += (np.array([3.0, 0.0, 0.0]) @ _rotation(0.9).T)
    m = torch.as_tensor(mobile).unsqueeze(0)
    r = torch.as_tensor(ref).unsqueeze(0)
    value = kabsch_rmsd_align_measure_torch(
        m, r, align_mask=torch.as_tensor(core).unsqueeze(0), measure_mask=torch.as_tensor(segment).unsqueeze(0),
    )
    assert float(value[0]) == pytest.approx(3.0, abs=1e-6)
    # One mask for both lets the segment pull the fit and dilutes the reading.
    single = kabsch_rmsd_aligned_torch(m, r)
    assert float(single[0]) < 3.0


def test_same_mask_for_both_is_the_plain_masked_rmsd() -> None:
    rng = np.random.default_rng(1)
    ref = rng.normal(size=(30, 3)) * 5.0
    mobile = ref @ _rotation(0.3).T + rng.normal(size=(30, 3)) * 0.4
    mask = torch.as_tensor(rng.random(30) > 0.3).unsqueeze(0)
    m = torch.as_tensor(mobile).unsqueeze(0)
    r = torch.as_tensor(ref).unsqueeze(0)
    both = kabsch_rmsd_align_measure_torch(m, r, align_mask=mask, measure_mask=mask)
    single = kabsch_rmsd_aligned_torch(m, r, mask=mask)
    assert float(both[0]) == pytest.approx(float(single[0]), abs=1e-9)


def test_batched_walkers_are_independent() -> None:
    rng = np.random.default_rng(2)
    ref = rng.normal(size=(20, 3)) * 5.0
    core = torch.zeros(20, dtype=torch.bool)
    core[:12] = True
    walkers = np.stack([ref @ _rotation(t).T + rng.normal(size=(20, 3)) * 0.2 for t in (0.1, 1.2, 2.5)])
    m = torch.as_tensor(walkers)
    r = torch.as_tensor(ref).unsqueeze(0).expand(3, -1, -1)
    batched = kabsch_rmsd_align_measure_torch(
        m, r, align_mask=core.unsqueeze(0).expand(3, -1), measure_mask=(~core).unsqueeze(0).expand(3, -1),
    )
    for b in range(3):
        one = kabsch_rmsd_align_measure_torch(
            m[b : b + 1], r[b : b + 1], align_mask=core.unsqueeze(0), measure_mask=(~core).unsqueeze(0),
        )
        assert float(batched[b]) == pytest.approx(float(one[0]), abs=1e-9)

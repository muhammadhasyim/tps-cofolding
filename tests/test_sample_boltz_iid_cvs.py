"""Tests for resume-safe i.i.d. CV sample accumulation helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scripts.sample_boltz_iid_cvs import append_cv_samples, resolve_sample_target


def test_append_cv_samples_creates_and_resumes(tmp_path: Path) -> None:
    path = tmp_path / "cv_samples.npy"
    first = np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    stacked = append_cv_samples(path, first)
    assert stacked.shape == (2, 2)
    assert np.allclose(np.load(path), first)

    second = np.asarray([[5.0, 6.0]], dtype=np.float64)
    stacked2 = append_cv_samples(path, second)
    assert stacked2.shape == (3, 2)
    assert np.allclose(np.load(path), np.vstack([first, second]))


def test_resolve_sample_target_zero_means_unbounded() -> None:
    assert resolve_sample_target(0) is None
    assert resolve_sample_target(-1) is None
    assert resolve_sample_target(128) == 128

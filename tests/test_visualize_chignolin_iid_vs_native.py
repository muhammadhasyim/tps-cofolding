"""Tests for IID-vs-native chignolin structure selection helpers."""

from __future__ import annotations

import numpy as np

from scripts.visualize_chignolin_iid_vs_native import (
    kabsch_align_mobile_to_ref,
    load_heavy_native_from_pdb,
    pick_nearest_sample,
)


def test_pick_nearest_sample_selects_closest_cv() -> None:
    cvs = np.asarray(
        [
            [6.0, 2.0],
            [6.37, 2.77],
            [7.0, 3.0],
        ],
        dtype=np.float64,
    )
    idx, dist = pick_nearest_sample(cvs, target=(6.372, 2.774))
    assert idx == 1
    assert dist < 0.01


def test_kabsch_align_identical_zero_rmsd() -> None:
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(20, 3))
    aligned, rmsd = kabsch_align_mobile_to_ref(ref + np.array([1.0, -2.0, 0.5]), ref)
    assert rmsd < 1e-6
    assert aligned.shape == ref.shape


def test_load_heavy_native_from_pdb_matches_boltz_key_count(tmp_path) -> None:
    pdb = tmp_path / "tiny.pdb"
    pdb.write_text(
        "ATOM      1  N   ASP     3       0.000   0.000   0.000  1.00  0.00           N\n"
        "ATOM      2  CA  ASP     3       1.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      3  H   ASP     3       0.000   1.000   0.000  1.00  0.00           H\n"
        "ATOM      4  O   GLY     7       2.000   0.000   0.000  1.00  0.00           O\n",
        encoding="utf-8",
    )
    keys = [("A", 3, "N"), ("A", 3, "CA"), ("A", 7, "O")]
    xyz = load_heavy_native_from_pdb(pdb, keys)
    assert xyz.shape == (3, 3)
    assert np.allclose(xyz[0], [0.0, 0.0, 0.0])
    assert np.allclose(xyz[2], [2.0, 0.0, 0.0])

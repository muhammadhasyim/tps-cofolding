"""Tests for chignolin Hill-CV atom resolution and distance evaluation."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tps_cofolding.evaluation.chignolin_hill_cvs import (
    ASP3_N_KEY,
    CV_X,
    CV_Y,
    GLY7_O_KEY,
    THR8_O_KEY,
    atom_index_from_key,
    make_chignolin_hill_cv_fn,
    native_hill_cv,
    pair_distance_numpy,
    resolve_chignolin_hill_indices,
)
def _synthetic_chignolin_atom_keys() -> list[tuple[str, int, str]]:
    """Minimal 10-residue heavy-atom key list with Hill atoms present."""
    keys: list[tuple[str, int, str]] = []
    for resseq in range(1, 11):
        keys.append(("A", resseq, "N"))
        keys.append(("A", resseq, "CA"))
        keys.append(("A", resseq, "C"))
        keys.append(("A", resseq, "O"))
        if resseq in {2, 5, 6, 8, 9}:
            keys.append(("A", resseq, "CB"))
    return keys


def test_atom_index_from_key_roundtrip() -> None:
    keys = _synthetic_chignolin_atom_keys()
    assert atom_index_from_key(keys, *ASP3_N_KEY) == keys.index(ASP3_N_KEY)
    assert atom_index_from_key(keys, *GLY7_O_KEY) == keys.index(GLY7_O_KEY)
    assert atom_index_from_key(keys, *THR8_O_KEY) == keys.index(THR8_O_KEY)


def test_resolve_chignolin_hill_indices() -> None:
    keys = _synthetic_chignolin_atom_keys()
    idx = resolve_chignolin_hill_indices(keys)
    assert idx.asp3_n == atom_index_from_key(keys, *ASP3_N_KEY)
    assert idx.gly7_o == atom_index_from_key(keys, *GLY7_O_KEY)
    assert idx.thr8_o == atom_index_from_key(keys, *THR8_O_KEY)


def test_make_chignolin_hill_cv_fn_distances() -> None:
    keys = _synthetic_chignolin_atom_keys()
    cv_fn, names, indices = make_chignolin_hill_cv_fn(keys)
    assert names == (CV_X, CV_Y)

    n_atoms = len(keys)
    coords = torch.zeros(n_atoms, 3, dtype=torch.float64)
    coords[indices.asp3_n] = torch.tensor([0.0, 0.0, 0.0])
    coords[indices.gly7_o] = torch.tensor([3.0, 0.0, 0.0])
    coords[indices.thr8_o] = torch.tensor([0.0, 4.0, 0.0])

    out = cv_fn(coords)
    assert out.shape == (2,)
    torch.testing.assert_close(out[0], torch.tensor(3.0, dtype=torch.float64))
    torch.testing.assert_close(out[1], torch.tensor(4.0, dtype=torch.float64))


def test_make_chignolin_hill_cv_fn_with_dump_extras() -> None:
    keys = _synthetic_chignolin_atom_keys()
    n_atoms = len(keys)
    coords_np = np.zeros((n_atoms, 3), dtype=np.float64)
    for i in range(n_atoms):
        coords_np[i] = (float(i), 0.0, 0.0)
    ca_idx = np.asarray([i for i, k in enumerate(keys) if k[2] == "CA"], dtype=np.int64)
    cv_fn, names, _ = make_chignolin_hill_cv_fn(
        keys,
        cv_names=(CV_X, CV_Y, "rg", "end_to_end"),
        ca_indices=ca_idx,
    )
    assert names == (CV_X, CV_Y, "rg", "end_to_end")
    coords = torch.as_tensor(coords_np, dtype=torch.float64)
    out = cv_fn(coords)
    assert out.shape == (4,)
    assert torch.isfinite(out).all()


def test_native_hill_cv_matches_pair_distance_helper() -> None:
    keys = _synthetic_chignolin_atom_keys()
    indices = resolve_chignolin_hill_indices(keys)
    n_atoms = len(keys)
    coords = np.zeros((n_atoms, 3), dtype=np.float64)
    coords[indices.asp3_n] = (0.0, 0.0, 0.0)
    coords[indices.gly7_o] = (3.5, 0.0, 0.0)
    coords[indices.thr8_o] = (0.0, 6.5, 0.0)
    d_x, d_y = native_hill_cv(coords, indices)
    assert d_x == pytest.approx(3.5)
    assert d_y == pytest.approx(6.5)
    assert pair_distance_numpy(coords, indices.asp3_n, indices.gly7_o) == pytest.approx(d_x)

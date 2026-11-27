"""Reference-coordinate caches: what is written is read back, and the version string on disk is frozen."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from tps_cofolding.io.native_cache import (
    X1_CACHE_VERSION,
    load_native_coords_angstrom,
    load_x1_cache,
    resolve_bm_target_cache_path,
    save_x1_cache,
)


def test_version_string_on_disk_is_frozen():
    assert X1_CACHE_VERSION == "holo-v17"


def test_round_trip_with_provenance(tmp_path):
    x1 = torch.arange(15, dtype=torch.float32).reshape(1, 5, 3)
    mask = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0]])
    path = resolve_bm_target_cache_path(tmp_path / "refs", "target")
    assert path == tmp_path / "refs" / "target_native_x1.npz"

    save_x1_cache(x1, mask, path, x1_source="test", pdb_id="1ABC", target_name="target", h_provenance="none")
    x1_read, mask_read, version, provenance = load_x1_cache(path)

    assert torch.equal(x1_read, x1) and torch.equal(mask_read, mask)
    assert version == X1_CACHE_VERSION
    assert provenance == {"x1_source": "test", "pdb_id": "1ABC", "target_name": "target", "h_provenance": "none"}


def test_a_cache_without_metadata_reads_with_empty_provenance(tmp_path):
    path = tmp_path / "bare_native_x1.npz"
    np.savez(path, x1=np.zeros((1, 2, 3), dtype=np.float32), atom_mask=np.ones((1, 2), dtype=np.float32))
    _, _, version, provenance = load_x1_cache(path)
    assert version is None
    assert set(provenance.values()) == {""}


def test_native_coordinates_by_name(tmp_path):
    x1 = torch.arange(12, dtype=torch.float32).reshape(1, 4, 3)
    save_x1_cache(x1, torch.ones(1, 4), tmp_path / "refs" / "abc_native_x1.npz")
    coords = load_native_coords_angstrom("abc", cache_dir="refs", repo_root=tmp_path)
    assert coords.dtype == np.float64 and coords.shape == (4, 3)
    assert np.array_equal(coords, x1[0].numpy())
    with pytest.raises(FileNotFoundError):
        load_native_coords_angstrom("missing", cache_dir="refs", repo_root=tmp_path)

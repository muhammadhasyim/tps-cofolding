"""Tests for Boltz atom-layout fingerprinting and remapping."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tps_cofolding.backends.atom_layout import (
    LayoutRemappingKernel,
    backend_to_boltz_permutation,
    layout_fingerprint,
    permute_coords,
    read_layout_sidecar,
    write_layout_sidecar,
)
from tps_cofolding.evaluation.tps.kernel import TPSPath


def test_layout_fingerprint_stable() -> None:
    keys = [("A", 1, "N"), ("A", 1, "CA"), ("A", 1, "C")]
    assert layout_fingerprint(keys) == layout_fingerprint(list(keys))
    assert layout_fingerprint(keys) != layout_fingerprint(keys[::-1])


def test_permutation_raises_on_missing_key() -> None:
    backend = [("A", 1, "N"), ("A", 1, "CA")]
    boltz = [("A", 1, "N"), ("A", 1, "CA"), ("A", 1, "C")]
    with pytest.raises(RuntimeError, match="Missing keys"):
        backend_to_boltz_permutation(backend, boltz)


def test_permute_coords_and_kernel_remap() -> None:
    backend_keys = [("A", 1, "CA"), ("A", 1, "N"), ("A", 1, "C")]
    boltz_keys = [("A", 1, "N"), ("A", 1, "CA"), ("A", 1, "C")]
    perm = backend_to_boltz_permutation(backend_keys, boltz_keys)
    assert perm.tolist() == [1, 0, 2]

    coords = torch.tensor([[[1.0, 0, 0], [2.0, 0, 0], [3.0, 0, 0]]])  # CA,N,C
    remapped = permute_coords(coords, perm)
    assert remapped[0, 0, 0].item() == 2.0  # N
    assert remapped[0, 1, 0].item() == 1.0  # CA

    class _Inner:
        device = torch.device("cpu")
        n_steps = 1

        def generate_path(self, **kwargs):
            traj = torch.tensor(
                [[[1.0, 0, 0], [2.0, 0, 0], [3.0, 0, 0]]],  # backend order
            ).unsqueeze(0)  # (T=1, B=1, N=3, 3) — wait need T frames
            # TPSPath expects trajectory (T, B, N, 3)
            traj = torch.stack(
                [
                    torch.tensor([[[1.0, 0, 0], [2.0, 0, 0], [3.0, 0, 0]]]),
                    torch.tensor([[[1.1, 0, 0], [2.1, 0, 0], [3.1, 0, 0]]]),
                ],
                dim=0,
            )
            return TPSPath(
                trajectory=traj,
                sigmas=torch.tensor([1.0, 0.0]),
            )

        def generate_suffix(self, x_k, start_step, **kwargs):
            traj = torch.stack([x_k, x_k + 0.1], dim=0)
            return TPSPath(trajectory=traj, sigmas=torch.tensor([1.0, 0.0]))

    wrapped = LayoutRemappingKernel(inner=_Inner(), permutation=perm)
    path = wrapped.generate_path()
    # Frame 0 should be N, CA, C
    assert path.trajectory[0, 0, 0, 0].item() == pytest.approx(2.0)
    assert path.trajectory[0, 0, 1, 0].item() == pytest.approx(1.0)


def test_layout_sidecar_roundtrip(tmp_path) -> None:
    native = tmp_path / "foo_native_x1.npz"
    native.write_bytes(b"dummy")
    keys = [("A", 1, "CA"), ("A", 2, "CA")]
    side = write_layout_sidecar(native, keys, source="test")
    assert side.is_file()
    payload = read_layout_sidecar(native)
    assert payload is not None
    assert payload["fingerprint"] == layout_fingerprint(keys)
    assert payload["n_atoms"] == 2


def test_permuted_coords_change_ligand_rmsd_style_index() -> None:
    """A deliberate atom shuffle must change an index-based RMSD vs identity."""
    ref = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    mobile = ref.copy()
    # Swap atoms 0 and 1.
    perm = np.array([1, 0, 2], dtype=np.int64)
    shuffled = mobile[perm]
    rmsd_id = float(np.sqrt(((mobile - ref) ** 2).sum() / 3.0))
    rmsd_shuffled = float(np.sqrt(((shuffled - ref) ** 2).sum() / 3.0))
    assert rmsd_id == pytest.approx(0.0)
    assert rmsd_shuffled > 0.5


def test_layout_wrapper_permutes_the_prefix_velocity_but_not_the_augmentation() -> None:
    backend_keys = [("A", 1, "CA"), ("A", 1, "N"), ("A", 1, "C")]
    boltz_keys = [("A", 1, "N"), ("A", 1, "CA"), ("A", 1, "C")]
    perm = backend_to_boltz_permutation(backend_keys, boltz_keys)
    seen: dict = {}

    class _Inner:
        device = torch.device("cpu")
        n_steps = 1

        def generate_suffix(self, x_k, start_step, **kwargs):
            seen.update(kwargs)
            return TPSPath(trajectory=torch.stack([x_k, x_k], dim=0), sigmas=torch.tensor([1.0, 0.0]))

    wrapped = LayoutRemappingKernel(inner=_Inner(), permutation=perm)
    x_boltz = torch.tensor([[[2.0, 0, 0], [1.0, 0, 0], [3.0, 0, 0]]])  # N, CA, C
    velocity = torch.tensor([[[20.0, 0, 0], [10.0, 0, 0], [30.0, 0, 0]]])
    rot = torch.eye(3).unsqueeze(0)
    trans = torch.zeros(1, 1, 3)
    wrapped.generate_suffix(x_boltz, 0, prefix_velocity=velocity, step_aug_override=[(rot, trans)])
    # backend order is CA, N, C: the velocity follows the atoms, the frame does not change
    assert seen["prefix_velocity"][0, :, 0].tolist() == [10.0, 20.0, 30.0]
    assert torch.equal(seen["step_aug_override"][0][0], rot)

"""Unit tests for the on-device PLUMED-parity CV registry."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from tps_cofolding.backends.boltz.cv_geometric import (
    distance_from_coords,
    radius_of_gyration_from_coords,
)
from tps_cofolding.physics.bias.cv_registry import (
    build_cv,
    build_multi_cv,
    cv_names,
    make_gpu_cv_fn_from_specs,
)


def _square_coords(side: float = 2.0) -> torch.Tensor:
    """Four coplanar points forming a unit square in the xy plane."""
    return torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [side, 0.0, 0.0],
            [side, side, 0.0],
            [0.0, side, 0.0],
        ],
        dtype=torch.float64,
    )


def test_build_cv_rg_matches_geometric_helper() -> None:
    coords = _square_coords()
    ref = coords.clone()
    mask = torch.ones(coords.shape[0], dtype=torch.bool)
    rg_fn = build_cv("rg", reference_coords=ref, atom_mask=mask)
    expected = radius_of_gyration_from_coords(coords, mask)
    out = rg_fn(coords)
    assert out.shape == ()
    torch.testing.assert_close(out, expected)


def test_build_cv_distance() -> None:
    coords = _square_coords()
    dist_fn = build_cv({"type": "distance", "atoms": [0, 2]})
    expected = distance_from_coords(coords, 0, 2)
    out = dist_fn(coords)
    torch.testing.assert_close(out, expected)
    assert float(out.item()) == pytest.approx(math.sqrt(8.0), rel=1e-6)


def test_build_cv_torsion_right_angle() -> None:
    coords = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=torch.float64,
    )
    torsion_fn = build_cv({"type": "torsion", "atoms": [0, 1, 2, 3]})
    out = torsion_fn(coords)
    assert abs(float(out.item())) == pytest.approx(math.pi / 2.0, abs=1e-5)


def test_build_multi_cv_vector_and_names() -> None:
    coords = _square_coords()
    ref = coords.clone()
    mask = torch.ones(coords.shape[0], dtype=torch.bool)
    specs = ["rg", {"type": "distance", "name": "d02", "atoms": [0, 2]}]
    cv_fn, ndim = build_multi_cv(specs, reference_coords=ref, atom_mask=mask)
    assert ndim == 2
    assert cv_names(specs) == ["rg", "d02"]
    out = cv_fn(coords)
    assert out.shape == (2,)
    torch.testing.assert_close(out[0], radius_of_gyration_from_coords(coords, mask))
    torch.testing.assert_close(out[1], distance_from_coords(coords, 0, 2))


def test_build_multi_cv_scalar_ndim_one() -> None:
    coords = _square_coords()
    cv_fn, ndim = build_multi_cv([{"type": "distance", "atoms": [0, 1]}])
    assert ndim == 1
    out = cv_fn(coords)
    assert out.shape == ()


def test_make_gpu_cv_fn_from_specs_ca_mask_and_nm_scale() -> None:
    coords = _square_coords()
    ref = coords.numpy()
    ca_idx = np.arange(coords.shape[0], dtype=np.int64)
    cv_fn, names, ndim = make_gpu_cv_fn_from_specs(
        ["rg", "rmsd"],
        reference_coords=ref,
        ca_indices=ca_idx,
        scale_distance_to_nm=True,
    )
    assert names == ["rg", "rmsd"]
    assert ndim == 2
    out = cv_fn(coords.unsqueeze(0))
    assert out.shape == (2,)
    assert out.device == coords.device
    rg_nm = radius_of_gyration_from_coords(coords) * 0.1
    torch.testing.assert_close(out[0], rg_nm)
    assert float(out[1].item()) < 1e-4


def test_rmsd_cv_kabsch_invariant_under_rigid_rotation() -> None:
    coords = _square_coords(side=3.0)
    ref = coords.numpy()
    ca_idx = np.arange(coords.shape[0], dtype=np.int64)
    cv_fn, _, _ = make_gpu_cv_fn_from_specs(
        ["rmsd"],
        reference_coords=ref,
        ca_indices=ca_idx,
        scale_distance_to_nm=True,
    )
    theta = math.pi / 5.0
    rot = torch.tensor(
        [
            [math.cos(theta), -math.sin(theta), 0.0],
            [math.sin(theta), math.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float64,
    )
    rotated = coords @ rot.T
    out = cv_fn(rotated.unsqueeze(0))
    assert float(out.item()) < 1e-4


def test_rmsd_cv_matches_numpy_kabsch_helper() -> None:
    from tps_cofolding.evaluation.asbs_sampler_evaluator import rmsd_ca_to_reference_nm

    coords = _square_coords(side=2.5)
    ref = coords.numpy()
    ca_idx = np.arange(coords.shape[0], dtype=np.int64)
    cv_fn, _, _ = make_gpu_cv_fn_from_specs(
        ["rmsd"],
        reference_coords=ref,
        ca_indices=ca_idx,
        scale_distance_to_nm=True,
    )
    out_nm = float(cv_fn(coords.unsqueeze(0)).item())
    expected_nm = rmsd_ca_to_reference_nm(ref, ref, ca_idx)
    assert out_nm == pytest.approx(expected_nm, abs=1e-5)


def test_torsion_requires_four_atoms() -> None:
    with pytest.raises(ValueError, match="exactly 4 atom indices"):
        build_cv({"type": "torsion", "atoms": [0, 1, 2]})


def test_build_multi_cv_mixes_batch_aware_and_single_structure_cvs() -> None:
    """Regression test for the chignolin/MEK1 SLURM crashes (2026-08-18/19).

    ``end_to_end`` (routed through
    :mod:`tps_cofolding.backends.boltz.cv_factory`) only ever evaluated the
    first structure of a ``(B, N, 3)`` batch, unlike ``distance`` which is
    fully batch-vectorized in :mod:`cv_registry`. Mixing the two in one
    ``build_multi_cv`` spec list used to crash with
    ``RuntimeError: stack expects each tensor to be equal size`` (or, after
    the MEK1 ligand-pose fix, silently mismatch widths) once the batch had
    more than one replica. ``build_multi_cv`` must transparently fall back
    to a per-structure loop for the CV that can't batch, and return values
    that match serial (single-structure) evaluation for every replica.
    """
    a = _square_coords(side=2.0)
    b = _square_coords(side=5.0)
    c = _square_coords(side=8.0)
    batch = torch.stack([a, b, c], dim=0)

    cv_fn, ndim = build_multi_cv(
        [{"type": "distance", "atoms": [0, 2]}, "end_to_end"],
    )
    assert ndim == 2

    out = cv_fn(batch)
    assert out.shape == (3, 2)
    for i, coords in enumerate((a, b, c)):
        torch.testing.assert_close(out[i], cv_fn(coords))


def test_build_cv_rmsd_and_rg_return_batch_vector() -> None:
    """(B, N, 3) must return (B,), matching per-slice scalars."""
    a = _square_coords(side=2.0)
    b = _square_coords(side=4.0)
    batch = torch.stack([a, b], dim=0)
    ref = a.clone()
    mask = torch.ones(a.shape[0], dtype=torch.bool)
    rmsd_fn = build_cv("rmsd", reference_coords=ref, atom_mask=mask)
    rg_fn = build_cv("rg", reference_coords=ref, atom_mask=mask)
    rmsd_b = rmsd_fn(batch)
    rg_b = rg_fn(batch)
    assert rmsd_b.shape == (2,)
    assert rg_b.shape == (2,)
    torch.testing.assert_close(rmsd_b[0], rmsd_fn(a))
    torch.testing.assert_close(rmsd_b[1], rmsd_fn(b))
    torch.testing.assert_close(rg_b[0], rg_fn(a))
    torch.testing.assert_close(rg_b[1], rg_fn(b))
    singleton = rmsd_fn(a.unsqueeze(0))
    assert singleton.shape == ()


def test_build_cv_rmsd_to_state_returns_batch_vector() -> None:
    a = _square_coords(side=2.0)
    b = a + 1.5
    batch = torch.stack([a, b], dim=0)
    cv_fn = build_cv("rmsd_to_A", reference_states={"A": (a, None)})
    out = cv_fn(batch)
    assert out.shape == (2,)
    torch.testing.assert_close(out[0], cv_fn(a))
    torch.testing.assert_close(out[1], cv_fn(b))


def test_build_multi_cv_returns_batch_matrix() -> None:
    a = _square_coords(side=2.0)
    b = _square_coords(side=3.0)
    batch = torch.stack([a, b], dim=0)
    mask = torch.ones(a.shape[0], dtype=torch.bool)
    cv_fn, ndim = build_multi_cv(
        ["rg", "rmsd"],
        reference_coords=a.clone(),
        atom_mask=mask,
    )
    assert ndim == 2
    out = cv_fn(batch)
    assert out.shape == (2, 2)
    serial = torch.stack([cv_fn(a), cv_fn(b)], dim=0)
    torch.testing.assert_close(out, serial)


def test_cv_batch_uses_one_call_when_fn_is_batch_safe() -> None:
    from tps_cofolding.evaluation.tps.loop import _cv_batch

    a = _square_coords(side=2.0)
    b = _square_coords(side=4.0)
    terminals = torch.stack([a, b], dim=0)
    calls: list[tuple[int, ...]] = []
    rmsd_fn = build_cv("rmsd", reference_coords=a.clone())

    def wrapped(coords: torch.Tensor) -> torch.Tensor:
        calls.append(tuple(coords.shape))
        return rmsd_fn(coords)

    out = _cv_batch(wrapped, terminals)
    assert out.shape == (2, 1)
    assert calls == [(2, 4, 3)]
    torch.testing.assert_close(out[0, 0], rmsd_fn(a))
    torch.testing.assert_close(out[1, 0], rmsd_fn(b))


def test_cv_batch_falls_back_to_minibatches_after_full_oom() -> None:
    from tps_cofolding.evaluation.tps.loop import _cv_batch

    terminals = torch.arange(20, dtype=torch.float32).reshape(20, 1, 1).expand(20, 4, 3).contiguous()
    calls: list[int] = []

    def cv_fn(coords: torch.Tensor) -> torch.Tensor:
        batch = int(coords.shape[0])
        calls.append(batch)
        if batch > 8:
            raise RuntimeError("CUDA out of memory")
        return coords[:, 0, 0]

    out = _cv_batch(cv_fn, terminals)
    assert out.shape == (20, 1)
    torch.testing.assert_close(out[:, 0], terminals[:, 0, 0])
    assert calls[0] == 20
    assert 1 not in calls[1:]
    assert all(c <= 16 for c in calls[1:])
    assert sum(c for c in calls if c <= 8) == 20


def test_build_cv_rmsd_to_state_kabsch_nm_scale() -> None:
    ref = _square_coords()
    mobile = ref.clone()
    reference_states = {
        "A": (ref, None),
    }
    cv_fn, names, ndim = make_gpu_cv_fn_from_specs(
        ["rmsd_to_A"],
        reference_states=reference_states,
        scale_distance_to_nm=True,
    )
    assert names == ["rmsd_to_A"]
    assert ndim == 1
    out = cv_fn(mobile)
    assert out.shape == ()
    assert float(out.item()) < 1e-4


def test_rmsd_to_state_superposes_on_the_align_mask_and_reads_the_measure_mask() -> None:
    """A state CV can superpose on a rigid core and measure a moving segment."""
    rng = np.random.default_rng(5)
    ref = torch.as_tensor(rng.normal(size=(50, 3)) * 8.0)
    core = torch.zeros(50, dtype=torch.bool)
    core[:35] = True
    segment = ~core
    theta = 0.6
    rot = torch.tensor(
        [[np.cos(theta), -np.sin(theta), 0.0], [np.sin(theta), np.cos(theta), 0.0], [0.0, 0.0, 1.0]],
        dtype=ref.dtype,
    )
    mobile = ref @ rot.T + torch.tensor([4.0, 1.0, -2.0], dtype=ref.dtype)
    mobile[segment] += torch.tensor([2.0, 0.0, 0.0], dtype=ref.dtype) @ rot.T
    cv_fn = build_cv(
        "rmsd_to_S",
        reference_states={"S": (ref, None)},
        reference_state_selections={"S": (core, segment)},
    )
    assert float(cv_fn(mobile)) == pytest.approx(2.0, abs=1e-6)
    # Without the selection the segment pulls the fit and the reading is diluted.
    plain = build_cv("rmsd_to_S", reference_states={"S": (ref, None)})
    assert float(plain(mobile)) < 2.0


def test_rmsd_to_state_selection_respects_the_reference_resolved_mask() -> None:
    """Unresolved reference atoms stay out of both the fit and the reading."""
    rng = np.random.default_rng(6)
    ref = torch.as_tensor(rng.normal(size=(40, 3)) * 8.0)
    resolved = torch.ones(40, dtype=torch.bool)
    resolved[3] = False
    resolved[38] = False
    ref[~resolved] = 0.0
    core = torch.zeros(40, dtype=torch.bool)
    core[:30] = True
    mobile = ref.clone()
    mobile[~resolved] = 50.0  # the model puts the unresolved atoms somewhere real
    cv_fn = build_cv(
        "rmsd_to_S",
        reference_states={"S": (ref, resolved)},
        reference_state_selections={"S": (core, ~core)},
    )
    assert float(cv_fn(mobile)) < 1e-6

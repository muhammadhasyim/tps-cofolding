"""Round 4 WS6: cv_registry rmsd_to_* and nm scaling bugs."""

from __future__ import annotations

import torch

from tps_cofolding.physics.bias.cv_registry import (
    build_cv,
    is_rmsd_to_state_cv_name,
    make_gpu_cv_fn_from_specs,
    rmsd_to_state_from_cv_name,
)


def _square_coords() -> torch.Tensor:
    return torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 2.0, 0.0],
            [0.0, 2.0, 0.0],
        ],
        dtype=torch.float64,
    )


def test_rmsd_to_state_name_helpers() -> None:
    assert is_rmsd_to_state_cv_name("rmsd_to_bound")
    assert rmsd_to_state_from_cv_name("rmsd_to_bound") == "bound"


def test_build_cv_rmsd_to_state_uses_reference_states() -> None:
    """Bug: plain rmsd_to_* names fell through to cv_factory and crashed."""
    ref = _square_coords()
    cv_fn = build_cv("rmsd_to_A", reference_states={"A": (ref, None)})
    out = cv_fn(ref)
    assert out.shape == ()
    assert float(out.item()) < 1e-6


def test_make_gpu_cv_fn_scales_rmsd_to_state_to_nm() -> None:
    """Bug: rmsd_to_* was not treated as an angstrom distance CV for nm scaling."""
    ref = _square_coords()
    cv_fn, names, ndim = make_gpu_cv_fn_from_specs(
        ["rmsd_to_A"],
        reference_states={"A": (ref, None)},
        scale_distance_to_nm=True,
    )
    assert names == ["rmsd_to_A"]
    assert ndim == 1
    out = cv_fn(ref)
    assert float(out.item()) < 1e-6

"""Round 4 WS4: core/bridge.py mask broadcasting and validation bugs."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tps_cofolding.core.bridge import (
    GeometricAdjointSchedule,
    bridge_stochastic_ladder_scale,
    kabsch_rmsd_aligned_numpy,
    kabsch_rmsd_aligned_torch,
    kabsch_rotation_torch,
    recover_nabla_energy_memoryless,
    resolve_coupled_bridge_x0,
    resolve_independent_coupling_x0,
    sample_bridge_corrector_batch,
    subtract_com,
)


def _com_of_real_atoms(pos: torch.Tensor, mask_1d: torch.Tensor) -> torch.Tensor:
    m = mask_1d.bool()
    return pos[:, m].reshape(pos.shape[0], -1, 3).mean(dim=1)


def test_subtract_com_expands_1d_mask_across_batch() -> None:
    """Bug: (N,) atom_mask with B>1 must zero COM on real atoms per sample."""
    torch.manual_seed(0)
    positions = torch.randn(4, 6, 3)
    mask = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    centered = subtract_com(positions, mask)
    com = _com_of_real_atoms(centered, mask)
    assert torch.allclose(com, torch.zeros_like(com), atol=1e-5)


def test_kabsch_torch_accepts_1d_mask_with_batch() -> None:
    mobile = torch.randn(3, 8, 3)
    reference = torch.randn(3, 8, 3)
    mask = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    rot = kabsch_rotation_torch(mobile, reference, mask=mask)
    assert rot.shape == (3, 3, 3)
    rmsd = kabsch_rmsd_aligned_torch(mobile, reference, mask=mask)
    assert rmsd.shape == (3,)
    assert torch.all(rmsd >= 0.0)


def test_resolve_coupled_bridge_x0_zeros_com_with_1d_mask() -> None:
    class _Source:
        def sample(self, **kwargs: object) -> torch.Tensor:
            return torch.randn(
                kwargs["batch_size"],
                kwargs["n_atoms"],
                3,
                device=kwargs["device"],
                dtype=kwargs["dtype"],
            )

    x1 = torch.randn(2, 5, 3)
    mask = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0])
    x0 = resolve_coupled_bridge_x0(x1, source=_Source(), atom_mask=mask)
    com = _com_of_real_atoms(x0, mask)
    assert torch.allclose(com, torch.zeros_like(com), atol=1e-5)


def test_resolve_independent_coupling_x0_zeros_com_with_1d_mask() -> None:
    class _Source:
        def sample(self, **kwargs: object) -> torch.Tensor:
            return torch.randn(
                kwargs["batch_size"],
                kwargs["n_atoms"],
                3,
                device=kwargs["device"],
                dtype=kwargs["dtype"],
            )

    x1 = torch.randn(2, 5, 3)
    mask = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0])
    x0 = resolve_independent_coupling_x0(x1, source=_Source(), atom_mask=mask)
    com = _com_of_real_atoms(x0, mask)
    assert torch.allclose(com, torch.zeros_like(com), atol=1e-5)


def test_sample_bridge_corrector_batch_zeros_com_with_1d_mask() -> None:
    class _Source:
        def sample(self, **kwargs: object) -> torch.Tensor:
            return torch.randn(
                kwargs["batch_size"],
                kwargs["n_atoms"],
                3,
                device=kwargs["device"],
                dtype=kwargs["dtype"],
            )

    x1_star = torch.randn(4, 3)
    mask = torch.tensor([1.0, 1.0, 0.0, 0.0])
    x0, x1 = sample_bridge_corrector_batch(
        x1_star,
        _Source(),
        batch_size=3,
        atom_mask=mask,
    )
    for tensor in (x0, x1):
        com = _com_of_real_atoms(tensor, mask)
        assert torch.allclose(com, torch.zeros_like(com), atol=1e-5)


def test_bridge_stochastic_ladder_scale_clamps_negative_step() -> None:
    """Bug: negative step indices must not yield negative diffusion scale."""
    scale = bridge_stochastic_ladder_scale(-1, n_steps=10)
    assert scale >= 0.0
    assert scale <= 1.0


def test_kabsch_rmsd_aligned_numpy_rejects_empty_mask() -> None:
    coords_a = np.random.randn(10, 3)
    coords_b = np.random.randn(10, 3)
    with pytest.raises(ValueError, match="at least one atom"):
        kabsch_rmsd_aligned_numpy(coords_a, coords_b, mask=np.zeros(10, dtype=bool))


def test_recover_nabla_energy_memoryless_roundtrip() -> None:
    schedule = GeometricAdjointSchedule(sigma_min=0.05, sigma_max=32.0)
    x1 = torch.randn(2, 5, 3)
    nabla_e = torch.randn(2, 5, 3)
    tau = 2.5
    t1 = torch.ones((), device=x1.device, dtype=x1.dtype)
    h1_sq = schedule.h(t1).pow(2).clamp(min=1e-12)
    nabla_g = nabla_e / tau - x1 / h1_sq
    recovered = recover_nabla_energy_memoryless(nabla_g, x1, schedule, tau)
    assert torch.allclose(recovered, nabla_e, atol=1e-5)

"""The fused SE(3) augmentation must match the einsum path it replaces.

The stochastic-Heun step applies ``x @ R + t`` once per SDE step. Phase 1.3
replaces the opt_einsum contraction plus a separate add with a single
``baddbmm``, and short-circuits the identity augmentation entirely. Both are
only allowed if they reproduce the reference to tight tolerance.
"""

from __future__ import annotations

import pytest
import torch

from boltz.model.modules.utils import compute_random_augmentation

from tps_cofolding.backends.boltz.gpu_core import (
    apply_se3_augmentation,
    apply_se3_augmentation_einsum,
)

SEED = 20260724


@pytest.mark.parametrize("batch", [1, 2, 58])
@pytest.mark.parametrize("n_atoms", [1, 37, 512])
def test_fused_matches_einsum_on_haar_rotations(batch: int, n_atoms: int) -> None:
    torch.manual_seed(SEED)
    x = torch.randn(batch, n_atoms, 3, dtype=torch.float32)
    rotation, translation = compute_random_augmentation(
        batch, device=x.device, dtype=x.dtype,
    )

    reference = apply_se3_augmentation_einsum(x, rotation, translation)
    fused = apply_se3_augmentation(x, rotation, translation)

    torch.testing.assert_close(fused, reference, rtol=1e-6, atol=1e-6)


def test_fused_matches_einsum_in_double_precision() -> None:
    """Float64 removes the accumulation-order excuse: the two must agree closely."""
    torch.manual_seed(SEED)
    x = torch.randn(58, 3136, 3, dtype=torch.float64)
    rotation, translation = compute_random_augmentation(
        58, device=x.device, dtype=x.dtype,
    )

    reference = apply_se3_augmentation_einsum(x, rotation, translation)
    fused = apply_se3_augmentation(x, rotation, translation)

    torch.testing.assert_close(fused, reference, rtol=1e-12, atol=1e-12)


def test_identity_short_circuit_is_exactly_the_input() -> None:
    torch.manual_seed(SEED)
    x = torch.randn(58, 128, 3)
    eye = torch.eye(3).unsqueeze(0).expand(58, 3, 3).contiguous()
    zeros = torch.zeros(58, 1, 3)

    short_circuit = apply_se3_augmentation(x, eye, zeros, identity=True)
    assert short_circuit is x

    # And the identity really is a no-op through the reference path, to within
    # the rounding the skipped GEMM would have introduced.
    torch.testing.assert_close(
        apply_se3_augmentation_einsum(x, eye, zeros), x, rtol=1e-6, atol=1e-6,
    )


def test_translation_broadcasts_over_atoms() -> None:
    torch.manual_seed(SEED)
    x = torch.zeros(4, 7, 3)
    rotation = torch.eye(3).unsqueeze(0).expand(4, 3, 3).contiguous()
    translation = torch.randn(4, 1, 3)

    fused = apply_se3_augmentation(x, rotation, translation)
    assert fused.shape == (4, 7, 3)
    torch.testing.assert_close(fused, translation.expand(4, 7, 3))

"""Validate CV function contracts against PLUMED EXTRACV wiring."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch

from tps_cofolding.physics.bias import EnhancedSamplingBias


def validate_cv_bias_contract(
    cv_names: Sequence[str],
    bias: EnhancedSamplingBias,
    cv_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    reference_coords: torch.Tensor | None = None,
) -> None:
    """Fail fast when CV names/order disagree with the active bias engine."""
    expected = tuple(str(n).strip() for n in cv_names if str(n).strip())
    if not expected:
        raise ValueError("validate_cv_bias_contract requires at least one CV name")

    bias_cvs = tuple(getattr(bias, "cv_names", ()))
    if bias_cvs and bias_cvs != expected:
        raise ValueError(
            f"CV name/order mismatch: cv_fn={list(expected)!r} bias={list(bias_cvs)!r}"
        )
    bias_ndim = getattr(bias, "ndim", None)
    if bias_ndim is not None and int(bias_ndim) != len(expected):
        raise ValueError(
            f"CV dimension mismatch: cv_fn={len(expected)} bias.ndim={int(bias_ndim)}"
        )

    if reference_coords is not None:
        n_ref = int(reference_coords.shape[-2] if reference_coords.dim() == 3 else reference_coords.shape[0])
        probe = reference_coords.unsqueeze(0) if reference_coords.dim() == 2 else reference_coords[:1]
        out = cv_fn(probe)
        if out.ndim == 0:
            if len(expected) != 1:
                raise ValueError(
                    f"cv_fn returned scalar but {len(expected)} CV names were configured"
                )
        elif out.numel() != len(expected):
            raise ValueError(
                f"cv_fn returned {int(out.numel())} values for {len(expected)} CV names"
            )
        if n_ref != int(probe.shape[1]):
            raise ValueError(
                f"reference_coords width {n_ref} != cv_fn probe width {int(probe.shape[1])}"
            )

    for name in expected:
        if not name.replace("_", "").isalnum():
            raise ValueError(
                f"CV name {name!r} is not a valid PLUMED EXTRACV identifier "
                "(use letters, digits, underscores)"
            )


__all__ = ["validate_cv_bias_contract"]

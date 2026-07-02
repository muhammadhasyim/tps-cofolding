"""Strip router-only and trunk-recompute keys before Boltz-2 ``preconditioned_network_forward``."""

from __future__ import annotations

from typing import Any

import torch


def _copy_tensor_mapping(mapping: dict[str, Any]) -> dict[str, Any]:
    copied: dict[str, Any] = {}
    for key, value in mapping.items():
        if torch.is_tensor(value):
            copied[key] = value.clone()
        else:
            copied[key] = value
    return copied


def boltz_network_kwargs(
    network_condition_kwargs: dict[str, Any] | None,
    *,
    include_mace_node_feats: bool = False,
) -> dict[str, Any]:
    """Return kwargs safe to pass into ``AtomDiffusion.preconditioned_network_forward``.

    Parameters
    ----------
    network_condition_kwargs
        Conditioning dict from trunk or session build.
    include_mace_node_feats
        If True, keep ``mace_node_feats`` (rare); default strips it for diffusion forward.
    """
    out = dict(network_condition_kwargs or {})
    feats = out.get("feats")
    if isinstance(feats, dict):
        out["feats"] = _copy_tensor_mapping(feats)
    diffusion_conditioning = out.get("diffusion_conditioning")
    if isinstance(diffusion_conditioning, dict):
        out["diffusion_conditioning"] = _copy_tensor_mapping(diffusion_conditioning)
    out.pop("steering_args", None)
    out.pop("s_atom", None)
    # Adapter-only rollout state; must not reach DiffusionModule.forward().
    out.pop("x1_hat_prev", None)
    # z_trunk / relative_position_encoding are consumed by recompute_diffusion_conditioning_for_all_atom
    # before any forward pass; stripping here prevents them reaching DiffusionModule.forward().
    out.pop("z_trunk", None)
    out.pop("relative_position_encoding", None)
    if not include_mace_node_feats:
        out.pop("mace_node_feats", None)
    return out


__all__ = ["boltz_network_kwargs"]

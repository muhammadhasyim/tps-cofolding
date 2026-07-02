"""Boltz1 trunk conditioning for DeCAF ``network_condition_kwargs``."""

from __future__ import annotations

from typing import Any

import torch

__all__ = ["boltz1_trunk_to_network_kwargs"]


def boltz1_trunk_to_network_kwargs(
    model: Any,
    feats: dict[str, torch.Tensor],
    *,
    recycling_steps: int = 0,
    multiplicity: int = 1,
) -> dict[str, Any]:
    """Run Boltz1 pairformer trunk and build DeCAF conditioning kwargs."""
    with torch.no_grad():
        s_inputs = model.input_embedder(feats)
        s_init = model.s_init(s_inputs)
        z_init = model.z_init_1(s_inputs)[:, :, None] + model.z_init_2(s_inputs)[:, None, :]
        relative_position_encoding = model.rel_pos(feats)
        z_init = z_init + relative_position_encoding
        z_init = z_init + model.token_bonds(feats["token_bonds"].float())

        s = torch.zeros_like(s_init)
        z = torch.zeros_like(z_init)
        mask = feats["token_pad_mask"].float()
        pair_mask = mask[:, :, None] * mask[:, None, :]

        for i in range(recycling_steps + 1):
            s = s_init + model.s_recycle(model.s_norm(s))
            z = z_init + model.z_recycle(model.z_norm(z))
            if not model.no_msa:
                z = z + model.msa_module(z, s_inputs, feats, use_kernels=model.use_kernels)
            pairformer_module = model.pairformer_module
            if model.is_pairformer_compiled and not model.training:
                pairformer_module = model.pairformer_module._orig_mod  # noqa: SLF001
            s, z = pairformer_module(
                s,
                z,
                mask=mask,
                pair_mask=pair_mask,
                use_kernels=model.use_kernels,
            )

    return {
        "s_inputs": s_inputs,
        "s_trunk": s,
        "z_trunk": z,
        "relative_position_encoding": relative_position_encoding,
        "feats": feats,
        "multiplicity": int(multiplicity),
    }

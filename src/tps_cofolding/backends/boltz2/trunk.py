"""The Boltz-2 trunk and the diffusion conditioning a sampler core needs."""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor

from tps_cofolding.backends.boltz2.network_kwargs import build_network_condition_kwargs

# Modules belonging to the trunk + structure pipeline that should be set to
# train() mode when joint Boltz finetuning is enabled.  These names come from
# Boltz2.configure_optimizers for structure_prediction_training=True and cover
# every submodule whose parameters are updated by Boltz-2's own training loop.
_BOLTZ_STRUCTURE_SUBMODULE_NAMES: tuple[str, ...] = (
    "input_embedder",
    "s_init",
    "z_init_1",
    "z_init_2",
    "rel_pos",
    "token_bonds",
    "token_bonds_type",
    "contact_conditioning",
    "s_recycle",
    "s_norm",
    "z_recycle",
    "z_norm",
    "template_module",
    "msa_module",
    "pairformer_module",
    "diffusion_conditioning",
    "structure_module",
)

# Modules excluded from the default preset (e.g. confidence / affinity heads
# that Boltz-2 trains with separate loss terms we do not use here).
_BOLTZ_EXCLUDE_SUBMODULE_NAMES: tuple[str, ...] = (
    "confidence_module",
    "affinity_module",
    "affinity_module1",
    "affinity_module2",
    "distogram_module",
)

_BOLTZ_MODE_SUBMODULE_NAMES: tuple[str, ...] = (
    _BOLTZ_STRUCTURE_SUBMODULE_NAMES + _BOLTZ_EXCLUDE_SUBMODULE_NAMES
)


def transfer_inference_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Match ``Boltz2InferenceDataModule.transfer_batch_to_device``."""
    skip = {
        "all_coords",
        "all_resolved_mask",
        "crop_to_all_atom_map",
        "chain_symmetries",
        "amino_acids_symmetries",
        "ligand_symmetries",
        "record",
        "affinity_mw",
    }
    out: dict[str, Any] = {}
    for key, val in batch.items():
        if key in skip:
            out[key] = val
        elif torch.is_tensor(val):
            out[key] = val.to(device)
        else:
            out[key] = val
    return out


@torch.no_grad()
def boltz2_trunk_to_network_kwargs(
    model: Any,
    feats: dict[str, Any],
    *,
    recycling_steps: int = 3,
    feats_perturbation: Any | None = None,
    z_affine_fn: Callable[[Tensor], Tensor] | None = None,
) -> tuple[Tensor, dict[str, Any]]:
    """Pairformer + ``diffusion_conditioning`` only (mirrors ``Boltz2.forward`` before ``sample``).

    Parameters
    ----------
    feats_perturbation
        Optional :class:`~tps_cofolding.backends.boltz2.conditioning.ConditioningPerturbation`
        applied to ``feats`` **before** the trunk (MSA / Pairformer). Required for
        shallow-MSA and AFsample3-style models so the trunk sees the perturbed
        conditioning rather than a silent post-hoc no-op.
    z_affine_fn
        Optional ``z -> z'`` applied after the MSA module and before Pairformer
        (a channel affine, for example). Called once per recycling step on the current ``z``.

    Returns
    -------
    atom_mask
        ``feats[\"atom_pad_mask\"].float()`` on the model device.
    network_kwargs
        Argument for :class:`~tps_cofolding.backends.boltz2.sampler_core.BoltzSamplerCore` via
        :func:`~tps_cofolding.backends.boltz2.network_kwargs.build_network_condition_kwargs`.
    """
    if feats_perturbation is not None:
        from tps_cofolding.backends.boltz2.conditioning import apply_feats_perturbation

        feats = apply_feats_perturbation(feats, feats_perturbation)

    model.eval()
    device = next(model.parameters()).device
    feats = transfer_inference_batch_to_device(feats, device)

    _autocast_off: contextlib.AbstractContextManager[Any] = contextlib.nullcontext()
    if device.type == "cuda":
        _autocast_off = torch.amp.autocast("cuda", enabled=False)

    with _autocast_off:
        s_inputs = model.input_embedder(feats)
        s_init = model.s_init(s_inputs)
        z_init = model.z_init_1(s_inputs)[:, :, None] + model.z_init_2(s_inputs)[:, None, :]
        relative_position_encoding = model.rel_pos(feats)
        z_init = z_init + relative_position_encoding
        z_init = z_init + model.token_bonds(feats["token_bonds"].float())
        if model.bond_type_feature:
            z_init = z_init + model.token_bonds_type(feats["type_bonds"].long())
        z_init = z_init + model.contact_conditioning(feats)

        s = torch.zeros_like(s_init)
        z = torch.zeros_like(z_init)
        mask = feats["token_pad_mask"].float()
        pair_mask = mask[:, :, None] * mask[:, None, :]

        if model.run_trunk_and_structure:
            for _ in range(recycling_steps + 1):
                s = s_init + model.s_recycle(model.s_norm(s))
                z = z_init + model.z_recycle(model.z_norm(z))
                if model.use_templates:
                    tmpl = (
                        model.template_module._orig_mod
                        if model.is_template_compiled and not model.training
                        else model.template_module
                    )
                    z = z + tmpl(z, feats, pair_mask, use_kernels=model.use_kernels)
                msa_m = (
                    model.msa_module._orig_mod
                    if model.is_msa_compiled and not model.training
                    else model.msa_module
                )
                z = z + msa_m(z, s_inputs, feats, use_kernels=model.use_kernels)
                if z_affine_fn is not None:
                    # Pair-embedding hook after MSA, before Pairformer.
                    z = z_affine_fn(z)
                pf = (
                    model.pairformer_module._orig_mod
                    if model.is_pairformer_compiled and not model.training
                    else model.pairformer_module
                )
                s, z = pf(s, z, mask=mask, pair_mask=pair_mask, use_kernels=model.use_kernels)

        q, c, to_keys, atom_enc_bias, atom_dec_bias, token_trans_bias = model.diffusion_conditioning(
            s_trunk=s,
            z_trunk=z,
            relative_position_encoding=relative_position_encoding,
            feats=feats,
        )
        diffusion_conditioning = {
            "q": q,
            "c": c,
            "to_keys": to_keys,
            "atom_enc_bias": atom_enc_bias,
            "atom_dec_bias": atom_dec_bias,
            "token_trans_bias": token_trans_bias,
        }
        pdistogram = model.distogram_module(z) if hasattr(model, "distogram_module") else None
        bundle: dict[str, Any] = {
            "s_trunk": s,
            "s_inputs": s_inputs,
            "feats": feats,
            "diffusion_conditioning": diffusion_conditioning,
            # Stored so recompute_diffusion_conditioning_for_all_atom and confidence /
            # distogram heads can reuse them without re-running the trunk.
            # boltz_network_kwargs strips them before any DiffusionModule forward.
            "z_trunk": z,
            "relative_position_encoding": relative_position_encoding,
        }
        if pdistogram is not None:
            bundle["pdistogram"] = pdistogram
            bundle["pred_distogram_logits"] = pdistogram[:, :, :, 0]
        kwargs = build_network_condition_kwargs(bundle)

        # Expose atom-level conditioning `q` as a top-level key so the
        # LatentFusionRouter can access it without residue-to-atom mapping.
        # q has shape (B, N_atoms, d_atom) and is already at atom resolution.
        kwargs["s_atom"] = q

        atom_mask = feats["atom_pad_mask"].float()
        return atom_mask, kwargs


def build_diffusion_conditioning_dict(
    conditioning_module: Any,
    *,
    s_trunk: Tensor,
    z_trunk: Tensor,
    relative_position_encoding: Tensor,
    feats: dict[str, Any],
) -> dict[str, Any]:
    """Run ``DiffusionConditioning`` and return the score-model conditioning bundle."""
    q, c, to_keys, atom_enc_bias, atom_dec_bias, token_trans_bias = conditioning_module(
        s_trunk=s_trunk,
        z_trunk=z_trunk,
        relative_position_encoding=relative_position_encoding,
        feats=feats,
    )
    return {
        "q": q,
        "c": c,
        "to_keys": to_keys,
        "atom_enc_bias": atom_enc_bias,
        "atom_dec_bias": atom_dec_bias,
        "token_trans_bias": token_trans_bias,
    }


def recompute_diffusion_conditioning_for_all_atom(
    model: Any,
    network_kwargs: dict[str, Any],
    expanded_feats: dict[str, Any],
) -> dict[str, Any]:
    """Recompute ``diffusion_conditioning`` after expanding to all-atom feats.

    After :func:`expand_network_kwargs_for_all_atom` widens the atom dimension,
    the cached ``atom_enc_bias``, ``atom_dec_bias``, and ``to_keys`` from the
    original (heavy-only) forward are stale.  This function re-runs only
    ``model.diffusion_conditioning`` — the cheap atom-level projection step —
    reusing the existing token-level ``s_trunk``, ``z_trunk``, and
    ``relative_position_encoding`` (none of which change when atoms are added).

    Parameters
    ----------
    model:
        Full Boltz2 ``LightningModule``.
    network_kwargs:
        Dict produced by ``boltz2_trunk_to_network_kwargs``; must contain
        ``z_trunk`` and ``relative_position_encoding`` (stored there since the
        all-atom path was introduced).
    expanded_feats:
        All-atom-expanded feature dict (output of ``expand_boltz_batch_for_all_atom``
        or similar).  Only the atom-level sub-tensors differ from the original.

    Returns
    -------
    dict[str, Any]
        Updated ``network_kwargs`` with fresh ``diffusion_conditioning``,
        ``feats``, and ``s_atom``.
    """
    s_trunk = network_kwargs["s_trunk"]
    z_trunk = network_kwargs.get("z_trunk")
    rpe = network_kwargs.get("relative_position_encoding")

    if z_trunk is None or rpe is None:
        raise ValueError(
            "recompute_diffusion_conditioning_for_all_atom requires 'z_trunk' and "
            "'relative_position_encoding' in network_kwargs.  Ensure "
            "boltz2_trunk_to_network_kwargs is called before all-atom expansion."
        )

    device = s_trunk.device
    expanded_feats = transfer_inference_batch_to_device(expanded_feats, device)

    _autocast_off: contextlib.AbstractContextManager[Any] = contextlib.nullcontext()
    if device.type == "cuda":
        _autocast_off = torch.amp.autocast("cuda", enabled=False)

    with torch.no_grad(), _autocast_off:
        diffusion_conditioning = build_diffusion_conditioning_dict(
            model.diffusion_conditioning,
            s_trunk=s_trunk,
            z_trunk=z_trunk,
            relative_position_encoding=rpe,
            feats=expanded_feats,
        )
    updated = dict(network_kwargs)
    updated["diffusion_conditioning"] = diffusion_conditioning
    updated["feats"] = expanded_feats
    updated["s_atom"] = diffusion_conditioning["q"]
    return updated



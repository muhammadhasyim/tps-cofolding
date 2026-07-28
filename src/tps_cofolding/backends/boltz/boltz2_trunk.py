"""Run Boltz-2 trunk + diffusion conditioning for :class:`BoltzSamplerCore` (no ``sample`` call)."""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor

from tps_cofolding.backends.boltz.utils import build_network_condition_kwargs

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


def snapshot_boltz_submodule_training(model: Any) -> dict[str, bool]:
    """Record ``.training`` flags for Boltz submodules we toggle."""
    states: dict[str, bool] = {}
    for name in _BOLTZ_MODE_SUBMODULE_NAMES:
        sub = getattr(model, name, None)
        if sub is not None and hasattr(sub, "training"):
            states[name] = bool(sub.training)
    return states


def restore_boltz_submodule_training(model: Any, states: dict[str, bool]) -> None:
    """Restore ``.training`` flags saved by :func:`snapshot_boltz_submodule_training`."""
    for name, was_training in states.items():
        sub = getattr(model, name, None)
        if sub is not None and hasattr(sub, "train"):
            sub.train(was_training)


def apply_boltz_structure_train_modes(model: Any) -> None:
    """Set train/eval on Boltz submodules for a differentiable trunk forward."""
    for name in _BOLTZ_STRUCTURE_SUBMODULE_NAMES:
        sub = getattr(model, name, None)
        if sub is not None and hasattr(sub, "train"):
            if any(p.requires_grad for p in sub.parameters()):
                sub.train()
            else:
                sub.eval()
    for name in _BOLTZ_EXCLUDE_SUBMODULE_NAMES:
        sub = getattr(model, name, None)
        if sub is not None and hasattr(sub, "eval"):
            sub.eval()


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


def expand_boltz_feats_batch_dim(feats: dict[str, Any], B: int) -> dict[str, Any]:
    """Expand a Boltz inference ``feats`` dict from batch 1 to batch ``B`` (contiguous copies).

    Cached session ``feats`` have leading dimension 1 (single molecule).  When the
    trainable-trunk path runs on a mini-batch of ``B`` bridge samples, every tensor in
    ``feats`` must share that same leading dimension, otherwise CUDA embedding / indexing
    kernels go out of bounds.  Tensors are expanded then ``.contiguous()`` so Boltz trunk
    modules (``AtomEncoder`` etc.) can safely use ``.view()`` — stride-0 ``expand`` views
    break those kernels.

    **Multiplicity contract:** After calling this function the resulting ``feats`` are
    already batched to ``B``.  The conditioning dict that wraps these feats must therefore
    carry ``multiplicity=1`` (not ``B``) when passed to ``DiffusionModule``/
    ``preconditioned_network_forward``.  Setting ``multiplicity=B`` on top of an already-
    expanded batch causes a ``B²`` vs ``B`` shape mismatch in ``single_conditioner``
    (``fourier_to_single`` shape ``(B, 1, d)`` added to ``s`` shape ``(B², N, 2ts)``).

    Only tensor fields with ``shape[0] in {1, B}`` are handled.  Scalar (0-d) tensors
    and non-tensor values are forwarded unchanged.  Any tensor with a different leading
    dimension raises ``ValueError`` immediately so shape bugs are caught early.
    """
    if B <= 1:
        return feats
    ref = feats.get("token_pad_mask")
    if ref is None or not torch.is_tensor(ref):
        raise ValueError("expand_boltz_feats_batch_dim requires feats['token_pad_mask'] to be a tensor")
    b_cur = int(ref.shape[0])
    if b_cur == B:
        return feats
    if b_cur != 1:
        raise ValueError(
            f"expand_boltz_feats_batch_dim: token_pad_mask batch is {b_cur}, expected 1 or {B}"
        )

    out: dict[str, Any] = {}
    for k, v in feats.items():
        if not torch.is_tensor(v):
            out[k] = v
            continue
        if v.dim() == 0:
            out[k] = v
            continue
        if v.shape[0] == B:
            out[k] = v
        elif v.shape[0] == 1:
            out[k] = v.expand(B, *v.shape[1:]).contiguous()
        else:
            raise ValueError(
                f"expand_boltz_feats_batch_dim: feats[{k!r}] has shape {tuple(v.shape)}, "
                f"expected leading dimension 1 or {B}"
            )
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
        Optional :class:`~tps_cofolding.backends.conditioning.ConditioningPerturbation`
        applied to ``feats`` **before** the trunk (MSA / Pairformer). Required for
        shallow-MSA and AFsample3-style models so the trunk sees the perturbed
        conditioning rather than a silent post-hoc no-op.
    z_affine_fn
        Optional ``z -> z'`` applied after the MSA module and before Pairformer
        (ConforNet channel affine). Called once per recycling step on the current ``z``.

    Returns
    -------
    atom_mask
        ``feats[\"atom_pad_mask\"].float()`` on the model device.
    network_kwargs
        Argument for :class:`~tps_cofolding.backends.boltz.gpu_core.BoltzSamplerCore` via
        :func:`~tps_cofolding.backends.boltz.utils.build_network_condition_kwargs`.
    """
    if feats_perturbation is not None:
        from tps_cofolding.backends.conditioning import apply_feats_perturbation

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
                    # ConforNet-style channel affine after MSA, before Pairformer.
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
        bundle = {
            "s_trunk": s,
            "s_inputs": s_inputs,
            "feats": feats,
            "diffusion_conditioning": diffusion_conditioning,
            # Stored so recompute_diffusion_conditioning_for_all_atom can reuse them
            # without re-running the trunk.  boltz_network_kwargs strips them before
            # any DiffusionModule forward so they never reach score_model.
            "z_trunk": z,
            "relative_position_encoding": relative_position_encoding,
        }
        kwargs = build_network_condition_kwargs(bundle)

        # Expose atom-level conditioning `q` as a top-level key so the
        # LatentFusionRouter can access it without residue-to-atom mapping.
        # q has shape (B, N_atoms, d_atom) and is already at atom resolution.
        kwargs["s_atom"] = q

        atom_mask = feats["atom_pad_mask"].float()
        return atom_mask, kwargs


def boltz2_trunk_to_network_kwargs_train(
    model: Any,
    feats: dict[str, Any],
    *,
    recycling_steps: int = 3,
) -> tuple[Tensor, dict[str, Any]]:
    """Differentiable trunk + conditioning forward — preserves the gradient graph.

    Identical computation to :func:`boltz2_trunk_to_network_kwargs` but:

    * **No** ``@torch.no_grad()`` wrapper.
    * Calls ``model.train()`` only for the submodules in
      :data:`_BOLTZ_STRUCTURE_SUBMODULE_NAMES`; excluded heads
      (:data:`_BOLTZ_EXCLUDE_SUBMODULE_NAMES`) are left in ``eval()`` mode.
    * Caller is responsible for wrapping in ``torch.enable_grad()`` when needed.

    This function is used inside the adjoint-MoE inner training loop when
    ``train_boltz_trunk=True`` so that the trunk and structure module parameters
    receive gradients through the RAM bridge loss.
    """
    device = next(model.parameters()).device
    feats = transfer_inference_batch_to_device(feats, device)

    prior_modes = snapshot_boltz_submodule_training(model)
    apply_boltz_structure_train_modes(model)
    try:
        return _boltz2_trunk_to_network_kwargs_train_body(
            model, feats, recycling_steps=recycling_steps,
        )
    finally:
        restore_boltz_submodule_training(model, prior_modes)


def _boltz2_trunk_to_network_kwargs_train_body(
    model: Any,
    feats: dict[str, Any],
    *,
    recycling_steps: int,
) -> tuple[Tensor, dict[str, Any]]:
    """Core differentiable trunk forward (caller manages submodule modes)."""
    device = next(model.parameters()).device

    # Inner RAM loss runs under bf16 autocast; running the full Boltz trunk in lower
    # precision can trigger device-side gather/embedding failures that disappear when
    # the same feats are exercised in isolation (no outer autocast).  Disable autocast
    # for the entire differentiable trunk pass so numerically-sensitive ops stay in fp32.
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
                    # Use the non-compiled module during training to allow gradients.
                    tmpl = getattr(model.template_module, "_orig_mod", model.template_module)
                    z = z + tmpl(z, feats, pair_mask, use_kernels=False)
                msa_m = getattr(model.msa_module, "_orig_mod", model.msa_module)
                z = z + msa_m(z, s_inputs, feats, use_kernels=False)
                pf = getattr(model.pairformer_module, "_orig_mod", model.pairformer_module)
                s, z = pf(s, z, mask=mask, pair_mask=pair_mask, use_kernels=False)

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
        bundle = {
            "s_trunk": s,
            "s_inputs": s_inputs,
            "feats": feats,
            "diffusion_conditioning": diffusion_conditioning,
            "z_trunk": z,
            "relative_position_encoding": relative_position_encoding,
        }
        kwargs = build_network_condition_kwargs(bundle)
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


def boltz2_trainable_parameters(
    model: Any,
    *,
    include_patterns: list[str] | None = None,
    exclude_patterns: list[str] | None = None,
    preset: str = "boltz2_structure_prediction",
) -> list[torch.nn.Parameter]:
    """Return Boltz-2 parameters for joint trunk+structure finetuning.

    Parameters
    ----------
    model:
        Full Boltz2 ``LightningModule``.
    include_patterns:
        Optional list of ``str`` prefixes / substrings; when set, only
        parameters whose qualified name contains at least one pattern are
        included (after preset filtering).
    exclude_patterns:
        Optional list of ``str`` prefixes; parameters whose name contains any
        of these are excluded (applied after include_patterns).
    preset:
        ``"boltz2_structure_prediction"`` (default) follows the same scope
        as Boltz-2's own ``configure_optimizers`` for
        ``structure_prediction_training=True``: all ``requires_grad``
        parameters excluding confidence/affinity heads.
        Pass ``"all"`` to include everything with ``requires_grad=True``.

    Returns
    -------
    list[nn.Parameter]
        Non-empty list; caller should assert length > 0.
    """
    import re  # noqa: PLC0415

    excluded_names: set[str] = set()
    if preset == "boltz2_structure_prediction":
        for excl in _BOLTZ_EXCLUDE_SUBMODULE_NAMES:
            sub = getattr(model, excl, None)
            if sub is None:
                continue
            for pname, _ in sub.named_parameters(prefix=excl):
                excluded_names.add(pname)
    elif preset != "all":
        raise ValueError(
            f"Unknown boltz_finetune preset {preset!r}; "
            "use 'boltz2_structure_prediction' or 'all'."
        )

    params: list[torch.nn.Parameter] = []
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if pname in excluded_names:
            continue
        if include_patterns and not any(
            re.search(pat, pname) for pat in include_patterns
        ):
            continue
        if exclude_patterns and any(
            re.search(pat, pname) for pat in exclude_patterns
        ):
            continue
        params.append(p)
    return params


def apply_boltz2_requires_grad_mask(
    model: Any,
    trainable_params: list[torch.nn.Parameter],
) -> None:
    """Set ``requires_grad`` on every parameter of *model* from a trainable allow-list.

    Parameters in *trainable_params* are left trainable; all others are frozen.
    Used when building the Adam param groups so excluded heads (confidence,
    affinity, etc.) do not accumulate ``.grad`` or optimizer state during RAM
    fine-tuning.
    """
    trainable_ids = {id(p) for p in trainable_params}
    for p in model.parameters():
        p.requires_grad_(id(p) in trainable_ids)

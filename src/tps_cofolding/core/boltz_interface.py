"""Boltz trunk conditioning helpers shared by adjoint SDE and bridge matching."""

from __future__ import annotations

from typing import Any

import torch


def assert_boltz_batch_contract(nck: dict[str, Any], coords: torch.Tensor) -> None:
    """Debug assertion (enabled by ``GENAI_TPS_DEBUG_BOLTZ_BATCH=1``) for the Boltz multiplicity contract.

    Boltz's ``DiffusionModule`` does ``s_trunk.repeat_interleave(multiplicity, 0)``.
    Two valid layouts are accepted:

    * **Session style:** ``s_trunk.shape[0] == 1``, ``multiplicity == B`` where ``B = coords.shape[0]``.
    * **True micro-batch:** ``s_trunk.shape[0] == B``, ``multiplicity == 1``.

    Any other combination produces ``s_trunk`` batch ``!= coords`` batch after expansion
    (e.g. batch 8 trunk × multiplicity 8 = 64 vs coords batch 8).
    """
    B = int(coords.shape[0])
    multiplicity = int(nck.get("multiplicity", 1))
    s_trunk = nck.get("s_trunk")
    feats = nck.get("feats")
    mask = feats.get("token_pad_mask") if isinstance(feats, dict) else None

    if s_trunk is not None and torch.is_tensor(s_trunk):
        s_trunk_b = int(s_trunk.shape[0])
        effective = s_trunk_b * multiplicity
        assert effective == B, (
            f"GENAI_TPS_DEBUG_BOLTZ_BATCH: s_trunk.shape[0]={s_trunk_b} × multiplicity={multiplicity} = {effective}"
            f" but coords.shape[0]={B}.  "
            "Either expand feats to B and set multiplicity=1, or keep feats at batch-1 and set multiplicity=B."
        )

    if mask is not None and torch.is_tensor(mask):
        mask_b = int(mask.shape[0])
        effective_mask = mask_b * multiplicity
        assert effective_mask == B, (
            f"GENAI_TPS_DEBUG_BOLTZ_BATCH: feats['token_pad_mask'].shape[0]={mask_b} × multiplicity={multiplicity}"
            f" = {effective_mask} but coords.shape[0]={B}."
        )


def network_condition_kwargs_for_batch(
    network_condition_kwargs: dict[str, Any] | None,
    x_batch: torch.Tensor,
) -> dict[str, Any] | None:
    """Copy Boltz conditioning kwargs and set ``multiplicity`` from the actual coordinate batch size.

    **Invariant:** The conditioning dict returned here is suitable for the
    "one trunk graph, many noise draws" pattern: ``s_trunk`` / ``feats`` retain
    their *session* leading dimension (1), and Boltz's ``DiffusionModule`` expands
    them via ``repeat_interleave(multiplicity, 0)`` to match the coordinate batch.

    **Do NOT** use this helper when the trunk tensors have already been explicitly
    expanded to batch ``B`` (e.g. via
    :func:`~tps_cofolding.backends.boltz.boltz2_trunk.expand_boltz_feats_batch_dim`).
    In that case ``multiplicity`` must be 1, or ``DiffusionModule`` will further
    expand to ``B²``, causing shape mismatches in ``single_conditioner`` and
    ``atom_attention_encoder``.  The trainable-trunk path sets
    ``fresh_nck["multiplicity"] = 1`` after ``expand_boltz_feats_batch_dim``.
    """
    if network_condition_kwargs is None:
        return None
    multiplicity = int(x_batch.shape[0])
    s_trunk = network_condition_kwargs.get("s_trunk")
    if s_trunk is not None and torch.is_tensor(s_trunk):
        trunk_batch = int(s_trunk.shape[0])
        if trunk_batch > 1 and trunk_batch != multiplicity:
            raise RuntimeError(
                f"network_condition_kwargs_for_batch: s_trunk batch dim "
                f"({trunk_batch}) != coordinate batch ({multiplicity}). "
                "Use expand_boltz_feats_batch_dim + multiplicity=1 for the "
                "trainable-trunk path, or keep s_trunk with batch=1 for the "
                "frozen-trunk path."
            )
        if trunk_batch == multiplicity:
            multiplicity = 1
    return {**network_condition_kwargs, "multiplicity": multiplicity}


def _slice_nck_tensor_batch(val: Any, batch_size: int) -> Any:
    if val is None or not torch.is_tensor(val):
        return val
    if val.dim() == 0 or int(val.shape[0]) <= batch_size:
        return val
    return val[:batch_size]


def _slice_nck_mapping_batch(mapping: dict[str, Any] | None, batch_size: int) -> dict[str, Any] | None:
    if not isinstance(mapping, dict):
        return mapping
    return {
        key: _slice_nck_tensor_batch(value, batch_size)
        for key, value in mapping.items()
    }


def network_condition_kwargs_for_rollout_eval(
    network_condition_kwargs: dict[str, Any] | None,
    x_batch: torch.Tensor,
) -> dict[str, Any] | None:
    """Align Boltz conditioning with the batch-1 rollout eval coordinate tensor.

    Training inner loops often pass micro-batched ``network_condition_kwargs`` whose
    trunk/feats leading dimension matches ``inner_batch_size`` (e.g. 8). Rollout
    eval always integrates a single structure (``x_batch.shape[0] == 1``); slice
    expanded trunk tensors before applying the standard multiplicity contract.
    """
    if network_condition_kwargs is None:
        return None
    batch_size = int(x_batch.shape[0])
    sliced = dict(network_condition_kwargs)
    for key in ("s_trunk", "s_inputs", "s_atom"):
        sliced[key] = _slice_nck_tensor_batch(sliced.get(key), batch_size)
    sliced["feats"] = _slice_nck_mapping_batch(sliced.get("feats"), batch_size)
    sliced["diffusion_conditioning"] = _slice_nck_mapping_batch(
        sliced.get("diffusion_conditioning"),
        batch_size,
    )
    return network_condition_kwargs_for_batch(sliced, x_batch)


__all__ = [
    "assert_boltz_batch_contract",
    "network_condition_kwargs_for_batch",
    "network_condition_kwargs_for_rollout_eval",
]

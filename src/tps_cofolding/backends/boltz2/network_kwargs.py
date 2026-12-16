"""Arguments of the Boltz-2 denoiser call, and the steering defaults."""

from __future__ import annotations

from typing import Any

import torch
from dataclasses import asdict
import numpy as np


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
    out.pop("pdistogram", None)
    out.pop("pred_distogram_logits", None)
    if not include_mace_node_feats:
        out.pop("mace_node_feats", None)
    return out


__all__ = ["boltz_network_kwargs"]


def default_steering_args() -> dict[str, Any]:
    """Steering config with potentials disabled (suitable for path sampling)."""
    from boltz.main import BoltzSteeringParams  # noqa: PLC0415 — defer heavy boltz/lightning import

    d = asdict(BoltzSteeringParams())
    d["fk_steering"] = False
    d["physical_guidance_update"] = False
    d["contact_guidance_update"] = False
    return d


def build_network_condition_kwargs(bundle: dict[str, Any]) -> dict[str, Any]:
    """Merge bundle tensors with default steering for ``AtomDiffusion.sample``."""
    # Do not use ``.get(k, default())`` — the default is evaluated eagerly in Python.
    raw_steering = bundle.get("steering_args")
    steering = default_steering_args() if raw_steering is None else raw_steering
    out = {
        "s_trunk": bundle["s_trunk"],
        "s_inputs": bundle["s_inputs"],
        "feats": bundle["feats"],
        "diffusion_conditioning": bundle["diffusion_conditioning"],
        "steering_args": steering,
    }
    # Propagate trunk-level tensors needed by recompute_diffusion_conditioning_for_all_atom.
    # boltz_network_kwargs strips these before any DiffusionModule forward pass.
    if "z_trunk" in bundle:
        out["z_trunk"] = bundle["z_trunk"]
    if "relative_position_encoding" in bundle:
        out["relative_position_encoding"] = bundle["relative_position_encoding"]
    if "pdistogram" in bundle:
        out["pdistogram"] = bundle["pdistogram"]
    if "pred_distogram_logits" in bundle:
        out["pred_distogram_logits"] = bundle["pred_distogram_logits"]
    return out


def atomic_numbers_from_boltz_batch(batch: dict[str, Any]) -> np.ndarray:
    """Extract nuclear charges Z from a preprocessed Boltz-2 batch dict.

    Reads ``batch["ref_element"]`` (one-hot or index tensor) and zeroes out
    padded atom positions using ``batch["atom_pad_mask"]``.

    Parameters
    ----------
    batch:
        The featurised batch returned by ``Boltz2InferenceDataModule`` and
        moved to device via ``transfer_batch_to_device``.

    Returns
    -------
    numpy.ndarray
        Shape ``(N_atoms,)``, dtype ``int64``.  Padded slots are 0.
    """
    ref_el = batch["ref_element"]
    if not torch.is_tensor(ref_el):
        raise TypeError("batch['ref_element'] must be a torch.Tensor")
    ref_el = ref_el[0]
    if ref_el.dim() == 2 and ref_el.shape[-1] > 1:
        z = ref_el.argmax(dim=-1).detach().cpu().numpy().astype(np.int64)
    elif ref_el.dim() == 1:
        z = ref_el.detach().cpu().numpy().astype(np.int64)
    else:
        raise ValueError(f"Unexpected ref_element shape {tuple(ref_el.shape)}")
    pad = batch["atom_pad_mask"].float()[0].detach().cpu().numpy()
    z = z * (pad > 0).astype(np.int64)
    return z

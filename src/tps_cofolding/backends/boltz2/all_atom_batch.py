"""Heavy-atom Boltz-2 batches expanded to all atoms (hydrogen slots added)."""

from __future__ import annotations

from typing import Any

import torch

from tps_cofolding.io.all_atom_topology import AllAtomTopology
import logging

logger = logging.getLogger(__name__)

# Boltz-2 AtomTransformer requires N_atoms % ATOMS_PER_WINDOW == 0.
# This mirrors the invariant enforced by the Boltz featurizer.
ATOMS_PER_WINDOW: int = 32


def _ceil_to_window(n: int) -> int:
    """Return the smallest multiple of ATOMS_PER_WINDOW that is >= n."""
    return ((n - 1) // ATOMS_PER_WINDOW + 1) * ATOMS_PER_WINDOW


def _expand_atom_dim_tensor(
    t: torch.Tensor,
    heavy_to_all: torch.Tensor,
    parent_heavy: torch.Tensor,
    *,
    n_all: int,
    fill_value: float = 0.0,
) -> torch.Tensor:
    """Insert H rows after heavy atoms; H rows copy parent heavy row where applicable.

    Expanded batch atom order follows ``AllAtomTopology.atom_keys`` (CCD path:
    block layout with heavies then residue-grouped H — see ``parent_heavy_index``).
    """
    if t.dim() < 2 or t.shape[1] != heavy_to_all.shape[0]:
        return t
    b, n_heavy = t.shape[0], t.shape[1]
    out_shape = list(t.shape)
    out_shape[1] = n_all
    out = t.new_full(out_shape, fill_value)
    out[:, heavy_to_all, ...] = t
    h_mask = parent_heavy >= 0
    if h_mask.any():
        h_idx = torch.nonzero(h_mask, as_tuple=False).squeeze(-1)
        parent_idx = parent_heavy[h_mask]
        out[:, h_idx, ...] = out[:, parent_idx, ...]
    return out


def _slice_to_n_heavy(t: torch.Tensor, n_heavy: int) -> torch.Tensor:
    """Drop Boltz padding slots so atom dim equals real heavy count."""
    if t.dim() >= 2 and t.shape[1] > n_heavy:
        return t[:, :n_heavy, ...]
    return t


def expand_atom_tensor_from_heavy(
    heavy_tensor: torch.Tensor,
    topo: AllAtomTopology,
    *,
    device: torch.device | None = None,
    target_pad: int | None = None,
) -> torch.Tensor:
    """Map ``(B, N_heavy, ...)`` or padded heavy ``(B, N_pad, ...)`` → ``(B, N_all_pad, ...)``."""
    dev = device or heavy_tensor.device
    n_batch = topo.n_batch_slots
    heavy_to_all = torch.as_tensor(topo.heavy_to_all_index, device=dev, dtype=torch.long)
    parent = torch.as_tensor(topo.parent_heavy_index, device=dev, dtype=torch.long)
    sliced = _slice_to_n_heavy(heavy_tensor, n_batch)
    if sliced.dim() < 2 or sliced.shape[1] != n_batch:
        return heavy_tensor
    expanded = _expand_atom_dim_tensor(
        sliced,
        heavy_to_all,
        parent,
        n_all=topo.n_all,
    )
    n_out = target_pad if target_pad is not None else _ceil_to_window(topo.n_all)
    if expanded.shape[1] < n_out:
        pad_shape = list(expanded.shape)
        pad_shape[1] = n_out
        padded = expanded.new_zeros(pad_shape)
        padded[:, : topo.n_all, ...] = expanded
        expanded = padded
    return expanded


def expand_boltz_batch_for_all_atom(
    batch: dict[str, Any],
    topo: AllAtomTopology,
    *,
    device: torch.device | None = None,
    structure: Any | None = None,
) -> dict[str, Any]:
    """Expand featurized batch atom dimension from heavy-only to all-atom.

    The output atom dimension is padded to the next multiple of
    ``ATOMS_PER_WINDOW`` (32) so that Boltz-2's windowed AtomTransformer
    (which requires ``N % 32 == 0``) remains valid.
    """
    ref = batch.get("atom_pad_mask")
    if ref is None or not torch.is_tensor(ref):
        raise ValueError("batch must contain atom_pad_mask tensor")
    dev = device or ref.device
    n_batch = int((ref[0] > 0).sum().item())
    if n_batch != topo.n_batch_slots:
        n_struct = None
        if structure is not None:
            from tps_cofolding.io.all_atom_topology import boltz_atom_keys_from_structure

            n_struct = len(boltz_atom_keys_from_structure(structure))
        struct_msg = f", structure={n_struct}" if n_struct is not None else ""
        raise ValueError(
            f"batch has {n_batch} structure-walk atom slots but topology expects "
            f"{topo.n_batch_slots}{struct_msg}. Likely causes: H-prefixed ligand heavy slots "
            "(e.g. H10), structure/batch drift, or stale boltz_prep cache."
        )

    n_heavy = n_batch

    heavy_to_all = torch.as_tensor(topo.heavy_to_all_index, device=dev, dtype=torch.long)
    parent = torch.as_tensor(topo.parent_heavy_index, device=dev, dtype=torch.long)
    n_all = topo.n_all
    # Always pad to next multiple of 32 (window-alignment invariant)
    n_pad = _ceil_to_window(n_all)

    out: dict[str, Any] = dict(batch)
    z_np = topo.atomic_numbers  # integer atomic numbers for all-atom (incl. H)
    B = ref.shape[0]

    # Build ref_element in the same format as the original heavy-only batch.
    # Boltz featurizer produces one-hot (B, N, num_elements) — we must match that.
    # Content is identical across batch elements (same topology), so build once
    # and expand.
    orig_ref_el = batch.get("ref_element")
    if orig_ref_el is not None and torch.is_tensor(orig_ref_el) and orig_ref_el.dim() == 3:
        num_classes = orig_ref_el.shape[-1]
        ref_el_single = torch.zeros(1, n_pad, num_classes, dtype=orig_ref_el.dtype, device=dev)
        for i, z_val in enumerate(z_np):
            if i < n_pad and int(z_val) < num_classes:
                ref_el_single[0, i, int(z_val)] = 1.0
        ref_el = ref_el_single.expand(B, -1, -1).contiguous()
    else:
        # Fallback: integer-index format
        ref_el_single = torch.zeros(1, n_pad, dtype=torch.long, device=dev)
        for i, z_val in enumerate(z_np):
            if i < n_pad:
                ref_el_single[0, i] = int(z_val)
        ref_el = ref_el_single.expand(B, -1).contiguous()

    pad_mask_single = torch.zeros(1, n_pad, dtype=ref.dtype, device=dev)
    pad_mask_single[0, :n_all] = 1.0
    pad_mask = pad_mask_single.expand(B, -1).contiguous()

    out["ref_element"] = ref_el
    out["atom_pad_mask"] = pad_mask

    # Flat atom-dim keys: expand heavy → all-atom then zero-pad to n_pad.
    # atom_to_token: H inherits same token (residue) as parent heavy atom.
    # ref_space_uid: H inherits parent's space UID (same chain/residue group).
    # ref_atom_name_chars: set to zero for H (character encoding not used for H).
    atom_dim_keys = (
        "ref_pos",
        "ref_charge",
        "ref_chirality",
        "resolved_mask",
        "bfactor",
        "plddt",
        "coords",
        "atom_to_token",
        "ref_space_uid",
        "ref_atom_name_chars",
        "atom_backbone_feat",
    )
    for key in atom_dim_keys:
        val = batch.get(key)
        if val is None or not torch.is_tensor(val):
            continue
        if val.dim() >= 2 and val.shape[1] >= n_heavy:
            heavy_val = _slice_to_n_heavy(val, n_heavy)
            if heavy_val.shape[1] == n_heavy:
                expanded = _expand_atom_dim_tensor(
                    heavy_val, heavy_to_all, parent, n_all=n_all,
                )
                if expanded.shape[1] < n_pad:
                    pad_shape = list(expanded.shape)
                    pad_shape[1] = n_pad
                    padded = expanded.new_zeros(pad_shape)
                    padded[:, :n_all, ...] = expanded
                    expanded = padded
                out[key] = expanded

    return out


def expand_network_kwargs_for_all_atom(
    network_kwargs: dict[str, Any],
    topo: AllAtomTopology,
    *,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Expand ``s_atom`` and ``feats`` flat atom-dim tensors to all-atom width.

    ``diffusion_conditioning`` is NOT expanded here because ``atom_enc_bias``,
    ``atom_dec_bias``, and ``to_keys`` are in **windowed form** — they must be
    recomputed by running ``model.diffusion_conditioning`` on the expanded feats.
    Call ``recompute_diffusion_conditioning_for_all_atom`` in
    ``boltz2_trunk.py`` after this function.
    """
    nk = dict(network_kwargs)

    feats = nk.get("feats")
    if isinstance(feats, dict):
        nk["feats"] = expand_boltz_batch_for_all_atom(feats, topo, device=device)

    target_pad: int | None = None
    pad_mask = nk["feats"].get("atom_pad_mask") if isinstance(nk.get("feats"), dict) else None
    if pad_mask is not None and torch.is_tensor(pad_mask):
        target_pad = int(pad_mask.shape[1])

    def _expand_flat(t: Any) -> Any:
        if t is None or not torch.is_tensor(t):
            return t
        dev = device or t.device
        return expand_atom_tensor_from_heavy(t, topo, device=dev, target_pad=target_pad)

    s_atom = nk.get("s_atom")
    if s_atom is not None:
        nk["s_atom"] = _expand_flat(s_atom)

    # Intentionally do NOT touch diffusion_conditioning here.
    # atom_enc_bias / atom_dec_bias are (B, K, W, H, d) windowed tensors;
    # to_keys is a functools.partial — neither can be expanded atom-by-atom.
    # They will be regenerated by recompute_diffusion_conditioning_for_all_atom.

    return nk


__all__ = [
    "ATOMS_PER_WINDOW",
    "expand_atom_tensor_from_heavy",
    "expand_boltz_batch_for_all_atom",
    "expand_network_kwargs_for_all_atom",
    "log_all_atom_topology_counts",
]


def log_all_atom_topology_counts(
    *,
    target_label: str,
    aa_topo: Any,
) -> None:
    """Log fixed all-atom inventory sizes after a target swap."""
    logger.info(
        "All-atom inventory [%s]: n_heavy=%d n_h=%d n_all=%d",
        target_label,
        int(aa_topo.n_heavy),
        int(aa_topo.n_h),
        int(aa_topo.n_all),
    )

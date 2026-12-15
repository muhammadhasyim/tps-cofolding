"""Rigid superposition of coordinate sets: Kabsch rotation and the RMSD after it, with atom masks."""

from __future__ import annotations

from typing import Any

import torch

__all__ = [
    "apply_atom_mask_3d",
    "kabsch_rmsd_align_measure_torch",
    "kabsch_rmsd_aligned_numpy",
    "kabsch_rmsd_aligned_torch",
    "kabsch_rotation_torch",
    "mask_weighted_centroid",
]


def _expand_atom_mask(
    atom_mask: torch.Tensor | None,
    batch_size: int,
) -> torch.Tensor | None:
    """Broadcast *atom_mask* to batch dimension *batch_size*.

    Parameters
    ----------
    atom_mask
        Per-atom mask ``(N,)`` or ``(1, N)`` or ``(B, N)``.
    batch_size
        Target batch size.

    Returns
    -------
    torch.Tensor | None
        Mask with leading dimension *batch_size*, or ``None`` if input is ``None``.
    """
    if atom_mask is None:
        return None
    if atom_mask.dim() == 1:
        return atom_mask.unsqueeze(0).expand(batch_size, -1).contiguous()
    if atom_mask.shape[0] == batch_size:
        return atom_mask
    if atom_mask.shape[0] == 1:
        return atom_mask.expand(batch_size, -1).contiguous()
    raise ValueError(
        f"atom_mask batch dim {atom_mask.shape[0]} incompatible with batch_size {batch_size}"
    )


def _expand_atom_mask_for_coords(
    atom_mask: torch.Tensor | None,
    coords: torch.Tensor,
) -> torch.Tensor | None:
    """Broadcast ``(N,)`` / ``(1, N)`` masks to ``coords.shape[0]``."""
    if atom_mask is None:
        return None
    return _expand_atom_mask(atom_mask, coords.shape[0])


def mask_weighted_centroid(
    coords: torch.Tensor,
    mask: torch.Tensor | None,
) -> torch.Tensor:
    """Per-batch centroid ``(B, 1, 3)`` using only real atoms when *mask* is set."""
    if mask is None:
        return coords.mean(dim=1, keepdim=True)
    m_bn = _expand_atom_mask_for_coords(mask, coords)
    m = m_bn.unsqueeze(-1).to(coords.dtype)
    n_valid = m.sum(dim=1, keepdim=True).clamp(min=1.0)
    return (coords * m).sum(dim=1, keepdim=True) / n_valid


def apply_atom_mask_3d(
    coords: torch.Tensor,
    mask: torch.Tensor | None,
) -> torch.Tensor:
    if mask is None:
        return coords
    m_bn = _expand_atom_mask_for_coords(mask, coords)
    m = m_bn.unsqueeze(-1).to(coords.dtype)
    return coords * m


def kabsch_rotation_torch(
    mobile: torch.Tensor,
    reference: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Optimal rotation (B, 3, 3) aligning ``mobile`` onto ``reference``."""
    if mobile.shape != reference.shape or mobile.ndim != 3 or mobile.shape[-1] != 3:
        raise ValueError(
            f"mobile and reference must be (B, N, 3); got {mobile.shape}, {reference.shape}"
        )
    if mask is not None:
        mobile = apply_atom_mask_3d(mobile, mask)
        reference = apply_atom_mask_3d(reference, mask)
    mobile_c = mobile - mask_weighted_centroid(mobile, mask)
    ref_c = reference - mask_weighted_centroid(reference, mask)
    if mask is not None:
        mobile_c = apply_atom_mask_3d(mobile_c, mask)
        ref_c = apply_atom_mask_3d(ref_c, mask)
    h_mat = torch.einsum("bni,bnj->bij", mobile_c, ref_c)
    u_mat, _, v_h = torch.linalg.svd(h_mat)
    d_sign = torch.sign(torch.linalg.det(v_h.transpose(-1, -2) @ u_mat.transpose(-1, -2)))
    correction = torch.diag_embed(
        torch.stack(
            [torch.ones_like(d_sign), torch.ones_like(d_sign), d_sign],
            dim=-1,
        )
    )
    return v_h.transpose(-1, -2) @ correction @ u_mat.transpose(-1, -2)


def _safe_sqrt(msd: torch.Tensor) -> torch.Tensor:
    """Exact ``0`` at ``msd <= 0`` with finite zero autograd derivative."""
    clamped = msd.clamp(min=0.0)
    if not clamped.requires_grad:
        return clamped.sqrt()
    eps = 1e-30 if clamped.dtype == torch.float64 else 1e-24
    return torch.where(clamped > 0.0, clamped.clamp(min=eps).sqrt(), torch.zeros_like(clamped))


def kabsch_rmsd_aligned_torch(
    mobile: torch.Tensor,
    reference: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Kabsch-superposed per-batch RMSD, shape ``(B,)``."""
    rot = kabsch_rotation_torch(mobile, reference, mask=mask)
    if mask is not None:
        mobile = apply_atom_mask_3d(mobile, mask)
        reference = apply_atom_mask_3d(reference, mask)
    mobile_c = mobile - mask_weighted_centroid(mobile, mask)
    ref_c = reference - mask_weighted_centroid(reference, mask)
    if mask is not None:
        mobile_c = apply_atom_mask_3d(mobile_c, mask)
        ref_c = apply_atom_mask_3d(ref_c, mask)
    aligned = torch.einsum("bij,bnj->bni", rot, mobile_c)
    diff_sq = (aligned - ref_c).pow(2).sum(dim=-1)
    if mask is not None:
        m2 = mask.float()
        if m2.dim() == 3:
            m2 = m2.squeeze(-1)
        denom = m2.sum(dim=-1).clamp(min=1.0)
        return _safe_sqrt((diff_sq * m2).sum(dim=-1).div(denom))
    return _safe_sqrt(diff_sq.mean(dim=-1))


def kabsch_rmsd_align_measure_torch(
    mobile: torch.Tensor,
    reference: torch.Tensor,
    *,
    align_mask: torch.Tensor,
    measure_mask: torch.Tensor,
) -> torch.Tensor:
    """RMSD over ``measure_mask`` after superposing on ``align_mask``, shape ``(B,)``.

    A conformational-state CV superposes on the part of the protein that
    does not move and measures the part that does; one mask for both would
    let the moving part pull the fit and dilute the reading over atoms that
    never move. With equal masks this is :func:`kabsch_rmsd_aligned_torch`.
    """
    rot = kabsch_rotation_torch(mobile, reference, mask=align_mask)
    centre_m = mask_weighted_centroid(mobile, align_mask)
    centre_r = mask_weighted_centroid(reference, align_mask)
    aligned = torch.einsum("bij,bnj->bni", rot, mobile - centre_m) + centre_r
    diff_sq = (aligned - reference).pow(2).sum(dim=-1)
    m2 = measure_mask.to(diff_sq.dtype)
    if m2.dim() == 3:
        m2 = m2.squeeze(-1)
    denom = m2.sum(dim=-1).clamp(min=1.0)
    return _safe_sqrt((diff_sq * m2).sum(dim=-1).div(denom))


def kabsch_rmsd_aligned_numpy(
    coords_a: "Any",
    coords_b: "Any",
    *,
    mask: "Any | None" = None,
) -> float:
    """NumPy Kabsch RMSD wrapper around :func:`cv_geometric.kabsch_rmsd_aligned`."""
    import numpy as np

    from tps_cofolding.cvs.rmsd import kabsch_rmsd_aligned

    a = np.asarray(coords_a, dtype=np.float64)
    b = np.asarray(coords_b, dtype=np.float64)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.size == 0 or not m.any():
            raise ValueError("atom mask must select at least one atom")
        return kabsch_rmsd_aligned(a[m], b[m])
    return kabsch_rmsd_aligned(a, b)

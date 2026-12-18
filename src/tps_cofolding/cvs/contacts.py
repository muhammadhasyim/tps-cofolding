"""Contact counts, contact order, clashes, native contacts."""

from __future__ import annotations

import torch

from tps_cofolding.cvs.snapshot_coords import _coords_torch

__all__ = [
    "clash_count",
    "contact_order",
    "coordination_number_from_coords",
    "native_contacts_q_from_coords",
    "q_native_contact_switch",
]


def _residue_index_for_masked_points(
    n: int,
    atom_mask: torch.Tensor | None,
    residue_index: torch.Tensor | None,
    *,
    device: torch.device,
) -> torch.Tensor | None:
    """Align per-point ``residue_index`` with a masked coordinate selection."""
    if residue_index is None:
        return None
    idx = residue_index.to(device=device).reshape(-1).long()
    if atom_mask is not None:
        m = atom_mask[0] if atom_mask.dim() > 1 else atom_mask
        idx = idx[m.bool()]
    if idx.shape[0] != n:
        raise ValueError(
            f"residue_index length {idx.shape[0]} does not match the number "
            f"of (masked) points {n}."
        )
    return idx


def _sequence_separation_matrix(
    n: int,
    device: torch.device,
    residue_index: torch.Tensor | None,
    atom_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pairwise sequence separation ``|res_i - res_j|`` for ``n`` points.

    When ``residue_index`` is ``None`` the row order is assumed to be the
    residue order (one ordered Cα per residue), so positional index differences
    equal sequence separation.  Otherwise the provided per-point residue indices
    are used, which is required whenever the points are not exactly one ordered
    Cα per residue (e.g. all-atom coordinates or a masked subset).
    """
    aligned = _residue_index_for_masked_points(
        n,
        atom_mask,
        residue_index,
        device=device,
    )
    if aligned is None:
        idx = torch.arange(n, device=device)
    else:
        idx = aligned
    return (idx.unsqueeze(1) - idx.unsqueeze(0)).abs()


def contact_order(
    snapshot,
    seq_sep: int = 6,
    dist_threshold: float = 8.0,
    atom_mask: torch.Tensor | None = None,
    residue_index: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fraction of Cα pairs with sequence separation >= ``seq_sep`` and distance < ``dist_threshold``.

    Returns a 0-dimensional tensor on the coordinate device (use ``float(t)`` for JSON).

    Sequence separation is measured by row position, which assumes the (masked)
    coordinates are **one ordered Cα per residue**.  For non-ordered-Cα inputs,
    pass ``residue_index`` (per-point residue indices of length ``n``) so
    ``seq_sep`` reflects true residue separation.
    """
    x = _coords_torch(snapshot)[0]  # (N, 3)
    if atom_mask is not None:
        m = atom_mask[0] if atom_mask.dim() > 1 else atom_mask
        x = x[m.bool()]
    n = x.shape[0]
    if n < 2:
        return torch.zeros((), device=x.device, dtype=x.dtype)
    with torch.no_grad():
        dists = torch.cdist(x.unsqueeze(0), x.unsqueeze(0))[0]  # (N, N)
        sep = _sequence_separation_matrix(n, x.device, residue_index, atom_mask)
        eligible = sep >= seq_sep
        n_eligible = eligible.sum().to(dists.dtype)
        zero = torch.zeros((), device=x.device, dtype=dists.dtype)
        contacts = (dists < dist_threshold) & eligible
        return torch.where(
            n_eligible > 0,
            contacts.sum().to(dists.dtype) / n_eligible.clamp(min=1.0),
            zero,
        )


def clash_count(
    snapshot,
    min_dist: float = 3.0,
    min_seq_sep: int = 3,
    atom_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Number of clashing pairs; scalar tensor (divide by 2 for unordered Cα pairs)."""
    x = _coords_torch(snapshot)[0]  # (N, 3)
    if atom_mask is not None:
        m = atom_mask[0] if atom_mask.dim() > 1 else atom_mask
        x = x[m.bool()]
    n = x.shape[0]
    if n < 2:
        return torch.zeros((), device=x.device, dtype=torch.float32)
    with torch.no_grad():
        dists = torch.cdist(x.unsqueeze(0), x.unsqueeze(0))[0]
        idx = torch.arange(n, device=x.device)
        sep = (idx.unsqueeze(1) - idx.unsqueeze(0)).abs()
        clashes = (dists < min_dist) & (sep >= min_seq_sep)
        return (clashes.sum() // 2).to(dtype=torch.float32)


@torch.no_grad()
def clash_count_batch(
    coords: torch.Tensor,
    *,
    min_dist: float = 3.0,
    min_seq_sep: int = 3,
    atom_mask: torch.Tensor | None = None,
    chunk_size: int = 16,
) -> list[float]:
    """Batched ``clash_count`` on ``coords`` (``[B, N, 3]``) on its native device (GPU or CPU).

    Matches scalar :func:`clash_count` integer counts identically while evaluating in
    device chunks of ``chunk_size`` walkers to bound ``(chunk_size, N, N)`` workspace VRAM.
    """
    x = coords.detach()
    if x.ndim == 2:
        x = x.unsqueeze(0)
    if atom_mask is not None:
        m = atom_mask[0] if atom_mask.ndim > 1 else atom_mask
        x = x[:, m.bool(), :]
    b_tot, n, _ = x.shape
    if b_tot == 0:
        return []
    if n < 2:
        return [0.0] * b_tot
    idx = torch.arange(n, device=x.device)
    sep_mask = (idx.unsqueeze(1) - idx.unsqueeze(0)).abs() >= int(min_seq_sep)
    counts: list[float] = []
    step = max(1, int(chunk_size))
    x_f = x.float() if not x.is_floating_point() else x
    for c0 in range(0, b_tot, step):
        xb = x_f[c0 : c0 + step]
        dists = torch.cdist(xb, xb)
        clashes = (dists < float(min_dist)) & sep_mask.unsqueeze(0)
        batch_counts = torch.div(clashes.sum(dim=(-2, -1)), 2, rounding_mode="floor")
        counts.extend(float(int(v)) for v in batch_counts.detach().cpu().tolist())
    return counts


def coordination_number_from_coords(
    coords: torch.Tensor,
    group_a: torch.Tensor,
    group_b: torch.Tensor,
    *,
    r0: float = 3.5,
    nn: int = 6,
    mm: int = 12,
) -> torch.Tensor:
    """Rational-switch coordination number between two atom groups.

    Matches PLUMED's ``COORDINATION GROUPA=... GROUPB=... R_0=r0 NN=nn MM=mm``
    default switching function ``s(r) = (1-(r/r0)^nn) / (1-(r/r0)^mm)``.
    ``group_a``/``group_b`` are 1-D long tensors of atom indices into
    ``coords``; self-pairs (shared indices) are excluded. Supports ``(N, 3)``,
    ``(1, N, 3)`` (returning a scalar ``()`` tensor), and batched ``(B, N, 3)``
    with ``B > 1`` (returning shape ``(B,)``).
    """
    batched = coords.dim() == 3 and int(coords.shape[0]) > 1
    x = coords if batched else (coords[0] if coords.dim() == 3 else coords)
    a_idx = torch.as_tensor(group_a, device=x.device, dtype=torch.long)
    b_idx = torch.as_tensor(group_b, device=x.device, dtype=torch.long)
    if a_idx.numel() == 0 or b_idx.numel() == 0:
        out_shape = (int(x.shape[0]),) if batched else ()
        return torch.zeros(out_shape, device=x.device, dtype=x.dtype)
    if batched:
        a = x[:, a_idx]  # (B, Na, 3)
        b = x[:, b_idx]  # (B, Nb, 3)
        dists = torch.cdist(a, b)  # (B, Na, Nb)
    else:
        a = x[a_idx]  # (Na, 3)
        b = x[b_idx]  # (Nb, 3)
        dists = torch.cdist(a.unsqueeze(0), b.unsqueeze(0))[0]  # (Na, Nb)
    same = a_idx.unsqueeze(1) == b_idx.unsqueeze(0)  # exclude self-pairs
    n_exp = int(nn)
    m_exp = int(mm)
    u = dists.clamp(min=1e-12) / float(r0)
    near_one = (u - 1.0).abs() < 1e-4
    far = u > 1.0
    # For u <= 1: (1 - u^n) / (1 - u^m).
    # For u > 1: rewrite in v = 1/u < 1 as v^(m - n) * (1 - v^n) / (1 - v^m)
    # so large distances never overflow u^m in float32.
    u_small = torch.where(far | near_one, torch.zeros_like(u), u)
    denom_small = 1.0 - (u_small ** m_exp)
    sw_small = (1.0 - (u_small ** n_exp)) / denom_small

    v = torch.where(far & ~near_one, 1.0 / u.clamp(min=1.0), torch.zeros_like(u))
    denom_far = 1.0 - (v ** m_exp)
    sw_far = (v ** (m_exp - n_exp)) * (1.0 - (v ** n_exp)) / denom_far

    switch = torch.where(far, sw_far, sw_small)
    switch = torch.where(near_one, torch.full_like(switch, float(n_exp) / float(m_exp)), switch)
    switch = torch.where(dists < 1e-9, torch.ones_like(switch), switch)
    switch = torch.where(same, torch.zeros_like(switch), switch)
    return switch.sum(dim=(-2, -1)) if batched else switch.sum()


def q_native_contact_switch(
    distance: torch.Tensor,
    ref: torch.Tensor,
    *,
    beta: float = 5.0,
    lambda_val: float = 1.5,
    d0: float = 0.0,
) -> torch.Tensor:
    """PLUMED ``Q`` native-contact switch (coordinates in Å, *beta* in Å⁻¹).

    Matches :class:`nativeqSwitch` in PLUMED when distances and ``REF`` are in
    the same length unit (nm in MD inputs; Å here).
    """
    return torch.where(
        distance <= d0,
        torch.ones_like(distance),
        1.0 / (1.0 + torch.exp(beta * (distance - lambda_val * ref))),
    )


def native_contacts_q_from_coords(
    coords: torch.Tensor,
    reference: torch.Tensor,
    *,
    seq_sep: int = 6,
    beta: float = 5.0,
    lambda_val: float = 1.5,
    atom_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fraction of native Cα contacts :math:`Q \\in [0, 1]` vs a reference structure.

    For each pair with sequence separation ``>= seq_sep``, applies the PLUMED
    ``Q`` switching function using the reference pair distance as ``REF``.
    Returns the unweighted mean over eligible upper-triangle pairs.
    """
    x = coords[0] if coords.dim() == 3 else coords
    ref = reference.to(device=x.device, dtype=x.dtype)
    if ref.dim() == 3:
        ref = ref[0]
    if atom_mask is not None:
        m = atom_mask[0] if atom_mask.dim() > 1 else atom_mask
        sel = m.bool()
        x = x[sel]
        ref = ref[sel]
    n = x.shape[0]
    if n < 2:
        return torch.zeros((), device=x.device, dtype=x.dtype)
    with torch.no_grad():
        dists = torch.cdist(x.unsqueeze(0), x.unsqueeze(0))[0]
        ref_dists = torch.cdist(ref.unsqueeze(0), ref.unsqueeze(0))[0]
        idx = torch.arange(n, device=x.device)
        sep = (idx.unsqueeze(1) - idx.unsqueeze(0)).abs()
        upper = torch.triu(sep >= seq_sep, diagonal=1)
        if not upper.any():
            return torch.zeros((), device=x.device, dtype=x.dtype)
        switches = q_native_contact_switch(
            dists[upper],
            ref_dists[upper],
            beta=beta,
            lambda_val=lambda_val,
        )
        return switches.mean()

"""GPU-friendly geometric collective variables on coordinate tensors and snapshots.

Scalar functions on coordinate tensors / snapshots used for diagnostics and
TPS+OPES collective variables.  The ``make_*_cv`` factories return plain
``Callable[[torch.Tensor], torch.Tensor]`` objects — no OpenPathSampling
dependency.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

__all__ = [
    "ca_contact_count",
    "clash_count",
    "contact_order",
    "coordination_number_from_coords",
    "diffusion_step_index_cv",
    "distance_from_coords",
    "end_to_end_distance",
    "kabsch_rmsd_aligned",
    "lddt_to_reference",
    "make_boltz_plddt_predictor",
    "make_plddt_proxy_cv",
    "make_rg_cv",
    "make_rmsd_cv",
    "make_sigma_cv",
    "native_contacts_q_from_coords",
    "q_native_contact_switch",
    "radius_of_gyration",
    "radius_of_gyration_from_coords",
    "ramachandran_outlier_fraction",
    "rmsd_to_reference",
    "rmsd_to_reference_from_coords",
    "shape_acylindricity",
    "shape_kappa2",
    "torsion_from_coords",
]


def _coords_torch(snapshot) -> torch.Tensor:
    if getattr(snapshot, "_tensor_coords_gpu", None) is not None:
        return snapshot._tensor_coords_gpu
    tc = getattr(snapshot, "tensor_coords", None)
    if tc is not None:
        c = tc
        if c.dim() == 2:
            c = c.unsqueeze(0)
        return c
    c = torch.as_tensor(snapshot.coordinates, dtype=torch.float32)
    if c.dim() == 2:
        c = c.unsqueeze(0)
    return c


def radius_of_gyration(snapshot, atom_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Mass-unweighted :math:`R_g` for the first batch element (Angstrom units).

    Returns a scalar ``torch.Tensor`` on the same device as the snapshot's
    coordinate tensor (no ``.cpu()`` / ``.item()`` conversion).
    """
    x = _coords_torch(snapshot)[0]
    if atom_mask is not None:
        m = atom_mask[0] if atom_mask.dim() > 1 else atom_mask
        sel = m.bool()
        pts = x[sel]
    else:
        pts = x
    c = pts.mean(dim=0)
    return torch.sqrt(((pts - c) ** 2).sum(dim=-1).mean() + 1e-12)


def radius_of_gyration_from_coords(coords: torch.Tensor, atom_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Rg from a ``(B, M, 3)`` or ``(M, 3)`` coordinate tensor (first batch elem).

    Returns a scalar tensor on the same device as *coords*.
    """
    x = coords[0] if coords.dim() == 3 else coords
    if atom_mask is not None:
        m = atom_mask[0] if atom_mask.dim() > 1 else atom_mask
        x = x[m.bool()]
    c = x.mean(dim=0)
    return torch.sqrt(((x - c) ** 2).sum(dim=-1).mean() + 1e-12)


def _masked_points(snapshot, atom_mask: torch.Tensor | None) -> torch.Tensor:
    """First-batch coordinates, optionally filtered by ``atom_mask``.

    Parameters
    ----------
    snapshot:
        Object with ``tensor_coords`` / ``coordinates`` (see :func:`_coords_torch`).
    atom_mask:
        Boolean mask ``(N,)`` or ``(1, N)``; same convention as :func:`radius_of_gyration`.

    Returns
    -------
    torch.Tensor
        Shape ``(n, 3)``, dtype and device from the snapshot.
    """
    x = _coords_torch(snapshot)[0]
    if atom_mask is not None:
        m = atom_mask[0] if atom_mask.dim() > 1 else atom_mask
        return x[m.bool()]
    return x


def end_to_end_distance(snapshot, atom_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Distance between the first and last points after masking (Å).

    Returns a scalar tensor on the same device as the snapshot coords.
    Returns a zero tensor if fewer than two points remain.
    """
    pts = _masked_points(snapshot, atom_mask)
    n = pts.shape[0]
    if n < 2:
        return torch.zeros((), device=pts.device, dtype=pts.dtype)
    with torch.no_grad():
        return torch.linalg.norm(pts[0] - pts[n - 1])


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


def ca_contact_count(
    snapshot,
    *,
    seq_sep: int = 6,
    dist_threshold: float = 8.0,
    atom_mask: torch.Tensor | None = None,
    residue_index: torch.Tensor | None = None,
) -> torch.Tensor:
    """Number of long-range contacts (unordered pairs); scalar tensor on the coord device.

    Sequence separation is measured by row position and therefore assumes the
    (masked) coordinates are **one ordered Cα per residue**.  If the coordinates
    are not ordered Cα (e.g. all-atom or reordered), pass ``residue_index`` (a
    per-point residue index tensor of length ``n``) so ``seq_sep`` is computed
    from residue numbers rather than array position.
    """
    x = _masked_points(snapshot, atom_mask)
    n = x.shape[0]
    if n < 2:
        return torch.zeros((), device=x.device, dtype=torch.float32)
    with torch.no_grad():
        dists = torch.cdist(x.unsqueeze(0), x.unsqueeze(0))[0]
        sep = _sequence_separation_matrix(n, x.device, residue_index, atom_mask)
        upper = torch.triu(
            (sep >= seq_sep) & (dists < dist_threshold), diagonal=1
        )
        return upper.sum().to(dtype=torch.float32)


def _gyration_eigenvalues_descending(pts: torch.Tensor) -> torch.Tensor:
    r"""Eigenvalues of the unweighted centroid gyration tensor, largest first (Å²).

    Uses :math:`\mathbf{S} = n^{-1} \sum_i (\mathbf{r}_i - \mathbf{r}_{\mathrm{cm}})
    (\mathbf{r}_i - \mathbf{r}_{\mathrm{cm}})^{\mathsf T}` with eigenvalues
    :math:`\lambda_1 \geq \lambda_2 \geq \lambda_3`.
    """
    n = pts.shape[0]
    if n < 1:
        return torch.zeros(3, device=pts.device, dtype=pts.dtype)
    r = pts - pts.mean(dim=0, keepdim=True)
    s = (r.T @ r) / float(n)
    w = torch.linalg.eigvalsh(s)
    return w.flip(0)


def shape_kappa2(snapshot, atom_mask: torch.Tensor | None = None) -> torch.Tensor:
    r"""Relative shape anisotropy :math:`\kappa^2` (dimensionless scalar tensor).

    Returns a zero tensor if fewer than two points remain or trace is negligible.
    """
    pts = _masked_points(snapshot, atom_mask)
    n = pts.shape[0]
    if n < 2:
        return torch.zeros((), device=pts.device, dtype=pts.dtype)
    with torch.no_grad():
        lam = _gyration_eigenvalues_descending(pts)
        t = lam.sum()
        i2 = lam[0] * lam[1] + lam[1] * lam[2] + lam[2] * lam[0]
        k2 = 1.0 - 3.0 * (i2 / (t * t).clamp(min=1e-24))
        k2c = torch.clamp(k2, 0.0, 1.0)
        return torch.where(t < 1e-12, torch.zeros((), device=pts.device, dtype=pts.dtype), k2c)


def shape_acylindricity(snapshot, atom_mask: torch.Tensor | None = None) -> torch.Tensor:
    r"""Triaxial acylindricity :math:`\lambda_2 - \lambda_3` in Å².

    Returns a scalar tensor; 0-tensor if fewer than two points remain.
    """
    pts = _masked_points(snapshot, atom_mask)
    n = pts.shape[0]
    if n < 2:
        return torch.zeros((), device=pts.device, dtype=pts.dtype)
    with torch.no_grad():
        lam = _gyration_eigenvalues_descending(pts)
        return lam[1] - lam[2]


def rmsd_to_reference(
    snapshot,
    reference: torch.Tensor,
    atom_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """RMSD (no alignment) between snapshot coords and ``reference`` (M, 3).

    Returns a scalar tensor on the snapshot's device.
    """
    x = _coords_torch(snapshot)[0]
    ref = reference.to(device=x.device, dtype=x.dtype)
    if atom_mask is not None:
        m = atom_mask[0] if atom_mask.dim() > 1 else atom_mask
        sel = m.bool()
        d = (x[sel] - ref[sel]).pow(2).sum(dim=-1).mean()
    else:
        d = (x - ref).pow(2).sum(dim=-1).mean()
    return torch.sqrt(d + 1e-12)


def rmsd_to_reference_from_coords(
    coords: torch.Tensor,
    reference: torch.Tensor,
    atom_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """RMSD (no alignment) from a ``(B, M, 3)`` or ``(M, 3)`` coordinate tensor.

    Returns a scalar tensor on the same device as *coords*.
    """
    x = coords[0] if coords.dim() == 3 else coords
    ref = reference.to(device=x.device, dtype=x.dtype)
    if atom_mask is not None:
        m = atom_mask[0] if atom_mask.dim() > 1 else atom_mask
        sel = m.bool()
        d = (x[sel] - ref[sel]).pow(2).sum(dim=-1).mean()
    else:
        d = (x - ref).pow(2).sum(dim=-1).mean()
    return torch.sqrt(d + 1e-12)


def kabsch_rmsd_aligned(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
) -> float:
    """Kabsch-superposed RMSD between two coordinate sets (N, 3) in any consistent unit.

    Optimally superimposes ``coords_a`` onto ``coords_b`` via a proper rotation
    (det R = +1) and then computes the root-mean-square deviation.

    Algorithm (Kabsch 1976):
      1. Centre both sets at the origin.
      2. Compute the cross-covariance matrix H = P^T Q.
      3. SVD: H = U S V^T.
      4. Correct for reflections: d = sign(det(V U^T)).
      5. Optimal rotation: R = V diag(1, 1, d) U^T.
      6. RMSD = sqrt(mean ||R P_i - Q_i||^2).

    Args:
        coords_a: (N, 3) array — coordinates to rotate (e.g. pre-minimization Cα).
        coords_b: (N, 3) array — reference coordinates (e.g. post-minimization Cα).

    Returns:
        RMSD in the same units as the input coordinates.
    """
    coords_a = np.asarray(coords_a, dtype=np.float64)
    coords_b = np.asarray(coords_b, dtype=np.float64)
    if coords_a.shape != coords_b.shape or coords_a.ndim != 2 or coords_a.shape[1] != 3:
        raise ValueError(
            f"Both arrays must have shape (N, 3); got {coords_a.shape} and {coords_b.shape}"
        )
    P = coords_a - coords_a.mean(axis=0)
    Q = coords_b - coords_b.mean(axis=0)
    H = P.T @ Q
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    correction = np.diag([1.0, 1.0, d])
    R = Vt.T @ correction @ U.T
    P_rot = P @ R.T
    return float(np.sqrt(((P_rot - Q) ** 2).sum(axis=-1).mean()))


def diffusion_step_index_cv(snapshot) -> float:
    return float(getattr(snapshot, "step_index", 0))


def make_rg_cv(
    name: str = "Rg",
    atom_mask: torch.Tensor | None = None,
) -> Callable:
    """Return a CV callable ``(coords: Tensor) -> Tensor`` for radius of gyration.

    The returned function accepts either a ``(B, M, 3)`` coordinate tensor
    (uses first batch element) or a snapshot object.
    """
    def _cv(inp, _atom_mask: torch.Tensor | None = atom_mask) -> torch.Tensor:
        if isinstance(inp, torch.Tensor):
            return radius_of_gyration_from_coords(inp, _atom_mask)
        return radius_of_gyration(inp, _atom_mask)

    _cv.__name__ = name
    return _cv


def make_rmsd_cv(
    name: str,
    reference: np.ndarray | torch.Tensor,
    atom_mask: torch.Tensor | None = None,
) -> Callable:
    """Return a CV callable ``(coords: Tensor) -> Tensor`` for RMSD to reference."""
    ref = torch.as_tensor(reference, dtype=torch.float32)

    def _cv(inp, _ref: torch.Tensor = ref, _atom_mask: torch.Tensor | None = atom_mask) -> torch.Tensor:
        if isinstance(inp, torch.Tensor):
            return rmsd_to_reference_from_coords(inp, _ref, _atom_mask)
        return rmsd_to_reference(inp, _ref, _atom_mask)

    _cv.__name__ = name
    return _cv


def make_sigma_cv(name: str = "sigma") -> Callable:
    """Return a CV callable that extracts the ``sigma`` attribute from a frame."""
    def _cv(inp) -> torch.Tensor:
        sigma = getattr(inp, "sigma", None)
        val = float(sigma) if sigma is not None else 0.0
        # Prefer the frame's coordinate tensor for device placement.  Both
        # ``TrajFrame`` (``coords``) and ``BoltzSnapshot`` (``tensor_coords``)
        # store their GPU coordinates as a tensor; the numpy ``coordinates``
        # attribute is not a tensor and must not be used for ``.device``.
        device = torch.device("cpu")
        for attr in ("tensor_coords", "coords"):
            t = getattr(inp, attr, None)
            if isinstance(t, torch.Tensor):
                device = t.device
                break
        return torch.tensor(val, device=device, dtype=torch.float32)

    _cv.__name__ = name
    return _cv


def make_plddt_proxy_cv(
    name: str = "pLDDT_proxy",
    predictor: "Callable[[torch.Tensor], torch.Tensor] | None" = None,
) -> Callable:
    """Return a CV callable ``(coords: Tensor) -> Tensor`` for Boltz pLDDT.

    Parameters
    ----------
    name:
        Callable ``__name__`` attribute (for logging).
    predictor:
        Callable that takes ``(B, N, 3)`` coordinates and returns a scalar
        pLDDT tensor.  Use :func:`make_boltz_plddt_predictor` to build one.

    Raises
    ------
    ValueError
        If ``predictor`` is ``None``.
    """
    if predictor is None:
        raise ValueError(
            "make_plddt_proxy_cv requires a real predictor callable. "
            "Use make_boltz_plddt_predictor() to create one from a loaded Boltz2 model."
        )

    def _cv(inp, _predictor=predictor) -> torch.Tensor:
        if isinstance(inp, torch.Tensor):
            x = inp if inp.dim() == 3 else inp.unsqueeze(0)
        else:
            x = _coords_torch(inp)
        with torch.no_grad():
            out = _predictor(x)
        return out.reshape(()).to(x.dtype)

    _cv.__name__ = name
    return _cv


def make_boltz_plddt_predictor(
    model: "Any",
    network_condition_kwargs: "dict[str, Any]",
) -> "Callable[[torch.Tensor], torch.Tensor]":
    """Create a pLDDT predictor callable from a loaded Boltz2 model.

    Extracts the confidence module (``model.confidence_module``) and returns a
    callable that runs a forward pass on denoised coordinates to obtain the
    mean per-residue pLDDT (0–100 scale).

    The confidence module follows Algorithm 31 of the Boltz-2 paper:
    it requires trunk single representations (s, s_inputs), pair
    representations (z), predicted coordinates (x_pred), features dict (feats),
    and predicted distogram logits — NOT raw coordinates alone.

    Parameters
    ----------
    model:
        A loaded ``Boltz2`` model instance (from ``Boltz2.load_from_checkpoint``).
        Must have a ``confidence_module`` attribute.
    network_condition_kwargs:
        The same kwargs dict used for the score network.  Must contain:
        ``s_inputs``, ``s``, ``z``, ``feats``, ``pred_distogram_logits``, and
        ``multiplicity``.

    Returns
    -------
    Callable[[torch.Tensor], torch.Tensor]
        A function that takes ``(B, N, 3)`` coords and returns a scalar pLDDT
        float in [0, 100].

    Raises
    ------
    AttributeError
        If the model does not have a ``confidence_module``.
    KeyError
        If ``network_condition_kwargs`` is missing required keys for the
        confidence forward pass.
    """
    if not hasattr(model, "confidence_module"):
        raise AttributeError(
            "make_boltz_plddt_predictor: model has no 'confidence_module'. "
            "Ensure the Boltz2 checkpoint was loaded with confidence_prediction=True."
        )
    confidence_module = model.confidence_module

    # The trunk forward (``boltz2_trunk_to_network_kwargs``) exposes the single
    # and pair representations under ``s_trunk`` / ``z_trunk`` (Boltz naming),
    # while the confidence module expects ``s`` / ``z``.  Accept either spelling
    # so a predictor can be built directly from the sampler's network kwargs.
    s_repr = network_condition_kwargs.get("s", network_condition_kwargs.get("s_trunk"))
    z_repr = network_condition_kwargs.get("z", network_condition_kwargs.get("z_trunk"))
    resolved: dict[str, Any] = {
        "s_inputs": network_condition_kwargs.get("s_inputs"),
        "s": s_repr,
        "z": z_repr,
        "feats": network_condition_kwargs.get("feats"),
        "pred_distogram_logits": network_condition_kwargs.get("pred_distogram_logits"),
        # Sampling kwargs typically omit multiplicity (single sample); default 1.
        "multiplicity": network_condition_kwargs.get("multiplicity", 1),
    }
    missing = [k for k in ("s_inputs", "s", "z", "feats", "pred_distogram_logits") if resolved[k] is None]
    if missing:
        raise KeyError(
            f"make_boltz_plddt_predictor: network_condition_kwargs missing keys "
            f"required by the Boltz2 confidence module: {sorted(missing)} "
            f"(note: 's'/'z' may be provided as 's_trunk'/'z_trunk'). "
            f"These are produced by the trunk forward pass (Boltz2.forward)."
        )

    from boltz.model.layers.confidence_utils import compute_aggregated_metric  # noqa: PLC0415

    def _predictor(coords: torch.Tensor) -> torch.Tensor:
        """Run Boltz2 confidence module on denoised coords -> mean pLDDT."""
        with torch.no_grad():
            out = confidence_module(
                s_inputs=resolved["s_inputs"].detach(),
                s=resolved["s"].detach(),
                z=resolved["z"].detach(),
                x_pred=coords.detach(),
                feats=resolved["feats"],
                pred_distogram_logits=resolved["pred_distogram_logits"].detach(),
                multiplicity=resolved["multiplicity"],
            )

        plddt_logits = out.get("plddt", None)
        if plddt_logits is None:
            raise RuntimeError(
                "Boltz2 confidence module returned no 'plddt' key. "
                "Available keys: " + str(list(out.keys()))
            )
        plddt = compute_aggregated_metric(plddt_logits)
        return plddt.mean()

    return _predictor


# ---------------------------------------------------------------------------
# Diagnostic CVs: contact order, clash count, lDDT, Ramachandran outliers
# ---------------------------------------------------------------------------


def _dihedral_deg_batch(x: torch.Tensor, quads: torch.Tensor) -> torch.Tensor:
    """Dihedral angles (degrees) for atom quadruples. ``quads`` is (K, 4) long indices into ``x``."""
    p = x[quads.long()]  # (K, 4, 3)
    b1 = p[:, 1] - p[:, 0]
    b2 = p[:, 2] - p[:, 1]
    b3 = p[:, 3] - p[:, 2]
    n1 = torch.linalg.cross(b1, b2, dim=-1)
    n2 = torch.linalg.cross(b2, b3, dim=-1)
    b2n = b2 / (b2.norm(dim=-1, keepdim=True) + 1e-10)
    m1 = torch.linalg.cross(n1, b2n, dim=-1)
    x_ = (n1 * n2).sum(dim=-1)
    y_ = (m1 * n2).sum(dim=-1)
    return torch.atan2(y_, x_) * (180.0 / torch.pi)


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


def lddt_to_reference(
    snapshot,
    reference: torch.Tensor,
    inclusion_radius: float = 15.0,
    thresholds: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
    atom_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Alignment-free lDDT to reference; scalar tensor in ``[0, 1]``."""
    x = _coords_torch(snapshot)[0]  # (N, 3)
    ref = reference.to(device=x.device, dtype=x.dtype)
    if ref.dim() == 3:
        ref = ref[0]
    if atom_mask is not None:
        m = atom_mask[0] if atom_mask.dim() > 1 else atom_mask
        m_bool = m.bool()
        x = x[m_bool]
        ref = ref[m_bool]
    n = x.shape[0]
    if n < 2:
        return torch.zeros((), device=x.device, dtype=x.dtype)
    with torch.no_grad():
        d_query = torch.cdist(x.unsqueeze(0), x.unsqueeze(0))[0]
        d_ref = torch.cdist(ref.unsqueeze(0), ref.unsqueeze(0))[0]
        eye = torch.eye(n, device=x.device, dtype=torch.bool)
        pair_mask = (d_ref < inclusion_radius) & (~eye)
        if pair_mask.sum().item() == 0:  # explicit .item() sync to avoid tensor-in-if
            return torch.zeros((), device=x.device, dtype=x.dtype)
        diff = (d_query - d_ref).abs()
        scores: list[torch.Tensor] = []
        for t in thresholds:
            scores.append((diff[pair_mask] < t).float().mean())
        return torch.stack(scores).mean()


def ramachandran_outlier_fraction(
    snapshot,
    backbone_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fraction of residues with (phi, psi) outside simplified allowed regions; scalar tensor."""
    if backbone_indices is None:
        x0 = _coords_torch(snapshot)[0]
        return torch.zeros((), device=x0.device, dtype=torch.float32)
    x = _coords_torch(snapshot)[0]  # (N_atoms, 3)
    n_res = backbone_indices.shape[0]
    if n_res < 2:
        return torch.zeros((), device=x.device, dtype=torch.float32)
    idx = backbone_indices.long()
    k = n_res - 2  # residues with both phi and psi: i = 1 .. n_res-2
    if k <= 0:
        return torch.zeros((), device=x.device, dtype=torch.float32)
    device = x.device
    rows = torch.arange(1, n_res - 1, device=device)
    phi_quads = torch.stack(
        [
            idx[rows - 1, 2],
            idx[rows, 0],
            idx[rows, 1],
            idx[rows, 2],
        ],
        dim=1,
    )
    psi_quads = torch.stack(
        [
            idx[rows, 0],
            idx[rows, 1],
            idx[rows, 2],
            idx[rows + 1, 0],
        ],
        dim=1,
    )
    phi = _dihedral_deg_batch(x, phi_quads)
    psi = _dihedral_deg_batch(x, psi_quads)
    finite = torch.isfinite(phi) & torch.isfinite(psi)
    alpha = (phi >= -160.0) & (phi <= -20.0) & (psi >= -120.0) & (psi <= 50.0)
    beta = (phi >= -160.0) & (phi <= -40.0) & (
        ((psi >= 90.0) & (psi <= 180.0)) | ((psi >= -180.0) & (psi <= -150.0))
    )
    lhelix = (phi >= 40.0) & (phi <= 100.0) & (psi >= 20.0) & (psi <= 100.0)
    allowed = alpha | beta | lhelix
    classified = finite
    n_classified = classified.sum().to(dtype=torch.float32)
    outliers = classified & ~allowed
    n_out = outliers.sum().to(dtype=torch.float32)
    return torch.where(
        n_classified > 0,
        n_out / n_classified.clamp(min=1.0),
        torch.zeros((), device=device, dtype=torch.float32),
    )


# ---------------------------------------------------------------------------
# PLUMED-parity generic CVs: DISTANCE, COORDINATION, TORSION
#
# These operate directly on ``(M, 3)`` / ``(B, M, 3)`` coordinate tensors with
# explicit atom indices, mirroring PLUMED's DISTANCE / COORDINATION / TORSION
# actions so a PLUMED-config CV list (see physics/bias/cv_registry.py) can
# describe the same collective variable whether it is computed by PLUMED on
# real atoms or on-device here and passed through EXTRACV.
# ---------------------------------------------------------------------------


def distance_from_coords(coords: torch.Tensor, atom_i: int, atom_j: int) -> torch.Tensor:
    """Euclidean distance between two atoms (PLUMED ``DISTANCE ATOMS=i,j``).

    ``coords`` is ``(M, 3)`` or ``(B, M, 3)``; returns a 0-dim tensor (uses
    the first batch element for batched input, matching the other CVs here).
    """
    x = coords[0] if coords.dim() == 3 else coords
    return torch.linalg.norm(x[int(atom_i)] - x[int(atom_j)])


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
    ``coords``; self-pairs (shared indices) are excluded.
    """
    x = coords[0] if coords.dim() == 3 else coords
    a_idx = torch.as_tensor(group_a, device=x.device, dtype=torch.long)
    b_idx = torch.as_tensor(group_b, device=x.device, dtype=torch.long)
    if a_idx.numel() == 0 or b_idx.numel() == 0:
        return torch.zeros((), device=x.device, dtype=x.dtype)
    a = x[a_idx]  # (Na, 3)
    b = x[b_idx]  # (Nb, 3)
    dists = torch.cdist(a.unsqueeze(0), b.unsqueeze(0))[0]  # (Na, Nb)
    same = a_idx.unsqueeze(1) == b_idx.unsqueeze(0)  # exclude self-pairs
    ratio = (dists.clamp(min=1e-12) / float(r0)) ** nn
    ratio_m = (dists.clamp(min=1e-12) / float(r0)) ** mm
    switch = (1.0 - ratio) / (1.0 - ratio_m).clamp(min=1e-300)
    # r == 0 (or same-index) limit of the switching function is 1.
    switch = torch.where(dists < 1e-9, torch.ones_like(switch), switch)
    switch = torch.where(same, torch.zeros_like(switch), switch)
    return switch.sum()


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


def torsion_from_coords(coords: torch.Tensor, atoms: "torch.Tensor | list[int]") -> torch.Tensor:
    """Dihedral angle in radians for 4 atom indices (PLUMED ``TORSION ATOMS=i,j,k,l``).

    ``atoms`` is a length-4 sequence of indices into ``coords``. Returns a
    0-dim tensor in ``(-pi, pi]``, matching PLUMED's TORSION convention
    (this module's :func:`_dihedral_deg_batch` returns degrees instead).
    """
    x = coords[0] if coords.dim() == 3 else coords
    quad = torch.as_tensor(atoms, device=x.device, dtype=torch.long).reshape(1, 4)
    deg = _dihedral_deg_batch(x, quad)[0]
    return deg * (torch.pi / 180.0)


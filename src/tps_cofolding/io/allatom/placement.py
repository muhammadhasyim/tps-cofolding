"""Template-superposition hydrogen placement (Kabsch local-frame transfer).

Places hydrogen coordinates by aligning each residue/ligand CCD template heavy-atom
neighborhood onto observed heavy atoms, then transferring H positions from the
template frame.  Does not depend on global structure quality (unlike OpenMM
``addHydrogens``).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from tps_cofolding.io.allatom.ccd_templates import CCDTemplate

logger = logging.getLogger(__name__)

_MIN_ALIGN_ATOMS = 3
_MIN_SPREAD_ANGSTROM = 0.1
_BOND_LENGTH_TOL = 0.35
_ANGLE_TOL_DEG = 25.0


class PlacementError(RuntimeError):
    """Raised when template hydrogen placement cannot proceed safely."""


@dataclass(frozen=True)
class PlacementResult:
    """Hydrogen coordinates keyed by atom name for one residue."""

    hydrogen_coords: dict[str, np.ndarray]
    rmsd_angstrom: float
    n_aligned_heavy: int


def kabsch_align(
    template_coords: np.ndarray,
    observed_coords: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Return 4x4 rigid transform mapping template -> observed frame.

    Parameters
    ----------
    template_coords, observed_coords:
        Arrays of shape ``(n, 3)`` in Angstrom.

    Returns
    -------
    transform : ndarray, shape (4, 4)
        Homogeneous transform matrix.
    rmsd : float
        RMSD after alignment (Angstrom).
    """
    src = np.asarray(template_coords, dtype=np.float64)
    dst = np.asarray(observed_coords, dtype=np.float64)
    if src.shape != dst.shape or src.shape[0] < _MIN_ALIGN_ATOMS:
        raise PlacementError(
            f"Kabsch alignment needs >= {_MIN_ALIGN_ATOMS} matched atoms; got {src.shape}"
        )
    if not np.isfinite(src).all() or not np.isfinite(dst).all():
        raise PlacementError("Non-finite coordinates in Kabsch alignment")

    src_cent = src.mean(axis=0)
    dst_cent = dst.mean(axis=0)
    src_c = src - src_cent
    dst_c = dst - dst_cent

    spread_src = float(np.linalg.norm(src_c.max(axis=0) - src_c.min(axis=0)))
    spread_dst = float(np.linalg.norm(dst_c.max(axis=0) - dst_c.min(axis=0)))
    if spread_src < _MIN_SPREAD_ANGSTROM:
        raise PlacementError(
            f"Degenerate template geometry (spread={spread_src:.4f} A); "
            "cannot align safely."
        )
    if spread_dst < _MIN_SPREAD_ANGSTROM:
        raise PlacementError(
            f"Degenerate observed geometry (spread={spread_dst:.4f} A); "
            "cannot align safely."
        )

    h = src_c.T @ dst_c
    u, _s, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1, :] *= -1
        r = vt.T @ u.T

    t = dst_cent - r @ src_cent
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = r
    transform[:3, 3] = t

    aligned = (r @ src.T).T + t
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - dst) ** 2, axis=1))))
    return transform, rmsd


def apply_transform(coords: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """Apply a 4x4 homogeneous transform to Nx3 coordinates."""
    pts = np.asarray(coords, dtype=np.float64)
    ones = np.ones((pts.shape[0], 1), dtype=np.float64)
    homog = np.hstack([pts, ones])
    out = (transform @ homog.T).T[:, :3]
    return out


def _match_heavy_by_name(
    template: CCDTemplate,
    observed_names: Sequence[str],
    observed_coords: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Collect matched template/observed heavy-atom coord pairs by atom name."""
    obs_name_to_coord = {
        str(n).strip().upper(): np.asarray(observed_coords[i], dtype=np.float64)
        for i, n in enumerate(observed_names)
    }
    tmpl_pts: list[np.ndarray] = []
    obs_pts: list[np.ndarray] = []
    matched_names: list[str] = []
    for i, name in enumerate(template.atom_names):
        if not template.heavy_mask[i]:
            continue
        if name not in obs_name_to_coord:
            continue
        if not template.coord_mask[i]:
            continue
        tmpl_pts.append(template.ideal_coords[i])
        obs_pts.append(obs_name_to_coord[name])
        matched_names.append(name)
    return (
        np.asarray(tmpl_pts, dtype=np.float64),
        np.asarray(obs_pts, dtype=np.float64),
        matched_names,
    )


def place_hydrogens_kabsch(
    template: CCDTemplate,
    observed_heavy_names: Sequence[str],
    observed_heavy_coords: np.ndarray,
    *,
    min_coverage: float = 0.5,
    require_all_h: bool = False,
) -> PlacementResult:
    """Place all template hydrogens via Kabsch alignment on matched heavy atoms.

    Parameters
    ----------
    template:
        CCD template with ideal coords and H-parent bonds.
    observed_heavy_names, observed_heavy_coords:
        Deposited or model heavy-atom names/coords for this residue.
    min_coverage:
        Minimum fraction of template heavy atoms that must match by name.
    require_all_h:
        When True, raise if any template H lacks a valid parent in the match set.

    Returns
    -------
    PlacementResult
        Hydrogen coords keyed by atom name (upper-case).
    """
    tmpl_pts, obs_pts, matched = _match_heavy_by_name(
        template,
        observed_heavy_names,
        observed_heavy_coords,
    )
    n_tmpl_heavy = template.n_heavy
    if n_tmpl_heavy == 0:
        raise PlacementError(f"Template {template.ccd_code} has no heavy atoms")
    coverage = len(matched) / n_tmpl_heavy
    if coverage < min_coverage:
        raise PlacementError(
            f"Template {template.ccd_code}: heavy-atom coverage {coverage:.1%} "
            f"({len(matched)}/{n_tmpl_heavy}) below minimum {min_coverage:.1%}"
        )
    if len(matched) < _MIN_ALIGN_ATOMS:
        raise PlacementError(
            f"Template {template.ccd_code}: only {len(matched)} heavy atoms matched "
            f"(need >= {_MIN_ALIGN_ATOMS})"
        )

    transform, rmsd = kabsch_align(tmpl_pts, obs_pts)
    matched_set = set(matched)
    name_to_tmpl_idx = {n: i for i, n in enumerate(template.atom_names)}

    h_coords: dict[str, np.ndarray] = {}
    for i, name in enumerate(template.atom_names):
        if template.heavy_mask[i]:
            continue
        parent_idx = template.hydrogen_parent_indices[i]
        if parent_idx < 0:
            if require_all_h:
                raise PlacementError(
                    f"Template {template.ccd_code}: H {name} has no parent bond"
                )
            continue
        parent_name = template.atom_names[parent_idx]
        if parent_name not in matched_set:
            if require_all_h:
                raise PlacementError(
                    f"Template {template.ccd_code}: parent {parent_name} of H {name} "
                    "not in observed heavy atoms"
                )
            continue
        if not template.coord_mask[i]:
            continue
        xyz = apply_transform(template.ideal_coords[i : i + 1], transform)[0]
        h_coords[name] = xyz

    return PlacementResult(
        hydrogen_coords=h_coords,
        rmsd_angstrom=rmsd,
        n_aligned_heavy=len(matched),
    )


def place_residue_hydrogens(
    template: CCDTemplate,
    residue_atom_names: Sequence[str],
    residue_coords: np.ndarray,
    *,
    min_coverage: float = 0.5,
) -> dict[str, np.ndarray]:
    """Place H for one residue given full (heavy+H) atom name list and coords.

    Only heavy atoms from *residue_coords* are used for alignment; hydrogens
    in the input are ignored.
    """
    coords = np.asarray(residue_coords, dtype=np.float64)
    heavy_names: list[str] = []
    heavy_coords: list[np.ndarray] = []
    for i, name in enumerate(residue_atom_names):
        aname = str(name).strip().upper()
        if aname.startswith("H") or aname.startswith("D"):
            # Could be H or a heavy atom like HG, HD — use template Z when possible.
            if aname in template.atom_names:
                idx = template.atom_names.index(aname)
                if template.atomic_numbers[idx] <= 1:
                    continue
        # Fallback: treat as heavy if not in template as H
        if aname in template.atom_names:
            idx = template.atom_names.index(aname)
            if template.atomic_numbers[idx] <= 1:
                continue
        heavy_names.append(aname)
        heavy_coords.append(coords[i])

    if not heavy_names:
        raise PlacementError(
            f"No heavy atoms to align for template {template.ccd_code}"
        )

    result = place_hydrogens_kabsch(
        template,
        heavy_names,
        np.asarray(heavy_coords, dtype=np.float64),
        min_coverage=min_coverage,
    )
    return result.hydrogen_coords


def validate_bond_lengths(
    template: CCDTemplate,
    coords_by_name: dict[str, np.ndarray],
    *,
    tol_angstrom: float = _BOND_LENGTH_TOL,
) -> list[str]:
    """Return human-readable warnings for H-parent bond length deviations."""
    warnings: list[str] = []
    for i, name in enumerate(template.atom_names):
        if template.heavy_mask[i]:
            continue
        parent_idx = template.hydrogen_parent_indices[i]
        if parent_idx < 0:
            continue
        parent_name = template.atom_names[parent_idx]
        if name not in coords_by_name or parent_name not in coords_by_name:
            continue
        h_xyz = coords_by_name[name]
        p_xyz = coords_by_name[parent_name]
        dist = float(np.linalg.norm(h_xyz - p_xyz))
        ideal_dist = float(
            np.linalg.norm(
                template.ideal_coords[i] - template.ideal_coords[parent_idx]
            )
        )
        if ideal_dist < 0.5:
            ideal_dist = 1.0
        if abs(dist - ideal_dist) > tol_angstrom:
            warnings.append(
                f"{template.ccd_code} {name}-{parent_name}: "
                f"bond {dist:.2f} A (ideal {ideal_dist:.2f} A)"
            )
    return warnings


__all__ = [
    "PlacementError",
    "PlacementResult",
    "apply_transform",
    "kabsch_align",
    "place_hydrogens_kabsch",
    "place_residue_hydrogens",
    "validate_bond_lengths",
]

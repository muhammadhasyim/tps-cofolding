"""Alanine dipeptide φ/ψ Ramachandran CVs for OneOPES Boltz benchmarks."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tps_cofolding.physics.bias.cv_registry import make_gpu_cv_fn_from_specs

CV_PHI = "phi"
CV_PSI = "psi"
CV_D1 = "d1"
CV_D2 = "d2"
CV_D3 = "d3"
ALANINE_CV_NAMES = (CV_PHI, CV_PSI)
# Paper OneOPES MultiCV distances (0-based atom indices from plumed.dat ATOMS=).
DEFAULT_D1_ATOMS = (1, 18)   # PLUMED 2,19
DEFAULT_D2_ATOMS = (5, 16)   # PLUMED 6,17
DEFAULT_D3_ATOMS = (6, 15)   # PLUMED 7,16

__all__ = [
    "ALANINE_CV_NAMES",
    "CV_D1",
    "CV_D2",
    "CV_D3",
    "CV_PHI",
    "CV_PSI",
    "AlanineTorsionIndices",
    "alanine_cv_specs",
    "alanine_oneopes_cv_specs",
    "make_alanine_oneopes_cv_fn",
    "make_alanine_ramachandran_cv_fn",
    "native_ramachandran_cv",
    "resolve_alanine_torsion_indices",
]


# Paper ACE-ALA-NME atom indices (0-based) from input.ala2.pdb heavy atoms.
DEFAULT_PHI_ATOMS = (4, 6, 8, 14)  # ACE-C, ALA-N, ALA-CA, ALA-C
DEFAULT_PSI_ATOMS = (6, 8, 14, 16)  # ALA-N, ALA-CA, ALA-C, NME-N


@dataclass(frozen=True)
class AlanineTorsionIndices:
    phi_atoms: tuple[int, int, int, int]
    psi_atoms: tuple[int, int, int, int]


def _normalize_atom_name(name: str) -> str:
    return str(name).strip().upper()


def atom_index_from_key(
    atom_keys: Sequence[tuple[str, int, str]],
    chain: str,
    resseq: int,
    atom_name: str,
) -> int:
    target = (str(chain), int(resseq), _normalize_atom_name(atom_name))
    for i, key in enumerate(atom_keys):
        if len(key) < 3:
            continue
        candidate = (str(key[0]), int(key[1]), _normalize_atom_name(key[2]))
        if candidate == target:
            return int(i)
    raise KeyError(f"atom key not found in topology: {target!r}")


def resolve_alanine_torsion_indices(
    atom_keys: Sequence[tuple[str, int, str]],
) -> AlanineTorsionIndices:
    """Resolve φ/ψ atom indices for ACE-ALA-NME (residue 2 = ALA)."""
    chain = "A"
    try:
        phi = (
            atom_index_from_key(atom_keys, chain, 1, "C"),
            atom_index_from_key(atom_keys, chain, 2, "N"),
            atom_index_from_key(atom_keys, chain, 2, "CA"),
            atom_index_from_key(atom_keys, chain, 2, "C"),
        )
        psi = (
            atom_index_from_key(atom_keys, chain, 2, "N"),
            atom_index_from_key(atom_keys, chain, 2, "CA"),
            atom_index_from_key(atom_keys, chain, 2, "C"),
            atom_index_from_key(atom_keys, chain, 3, "N"),
        )
        return AlanineTorsionIndices(phi_atoms=phi, psi_atoms=psi)
    except KeyError:
        return AlanineTorsionIndices(
            phi_atoms=DEFAULT_PHI_ATOMS,
            psi_atoms=DEFAULT_PSI_ATOMS,
        )


def alanine_cv_specs(indices: AlanineTorsionIndices) -> list[dict[str, Any]]:
    return [
        {"name": CV_PHI, "type": "torsion", "atoms": list(indices.phi_atoms)},
        {"name": CV_PSI, "type": "torsion", "atoms": list(indices.psi_atoms)},
    ]


def alanine_oneopes_cv_specs(
    indices: AlanineTorsionIndices | None = None,
    *,
    aux_cvs: Sequence[str] = (CV_D1, CV_D2, CV_D3),
) -> list[dict[str, Any]]:
    """φ/ψ plus optional paper MultiCV distance auxiliaries."""
    specs = alanine_cv_specs(indices or AlanineTorsionIndices(DEFAULT_PHI_ATOMS, DEFAULT_PSI_ATOMS))
    aux_map = {
        CV_D1: DEFAULT_D1_ATOMS,
        CV_D2: DEFAULT_D2_ATOMS,
        CV_D3: DEFAULT_D3_ATOMS,
    }
    for name in aux_cvs:
        atoms = aux_map.get(str(name))
        if atoms is not None:
            specs.append({"name": str(name), "type": "distance", "atoms": list(atoms)})
    return specs


def make_alanine_oneopes_cv_fn(
    atom_keys: Sequence[tuple[str, int, str]],
    *,
    aux_cvs: Sequence[str] = (CV_D1, CV_D2, CV_D3),
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return ``coords -> (phi, psi, d1, d2, d3, ...)`` in radians / Å."""
    specs = alanine_oneopes_cv_specs(
        resolve_alanine_torsion_indices(atom_keys),
        aux_cvs=aux_cvs,
    )
    cv_fn, _, _ = make_gpu_cv_fn_from_specs(specs, scale_distance_to_nm=False)
    return cv_fn


def make_alanine_ramachandran_cv_fn(
    atom_keys: Sequence[tuple[str, int, str]],
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return ``coords -> (phi, psi)`` in radians."""
    specs = alanine_cv_specs(resolve_alanine_torsion_indices(atom_keys))
    cv_fn, _, _ = make_gpu_cv_fn_from_specs(specs, scale_distance_to_nm=False)
    return cv_fn


def native_ramachandran_cv(
    native_ang: np.ndarray,
    atom_keys: Sequence[tuple[str, int, str]],
) -> tuple[float, float]:
    """Native φ/ψ from reference coordinates (Å)."""
    specs = alanine_cv_specs(resolve_alanine_torsion_indices(atom_keys))
    cv_fn, _, _ = make_gpu_cv_fn_from_specs(
        specs,
        reference_coords=native_ang,
        scale_distance_to_nm=False,
    )
    ref = torch.as_tensor(native_ang, dtype=torch.float64)
    cv = cv_fn(ref.unsqueeze(0) if ref.ndim == 2 else ref)
    vals = cv.detach().cpu().reshape(-1).tolist()
    return float(vals[0]), float(vals[1])

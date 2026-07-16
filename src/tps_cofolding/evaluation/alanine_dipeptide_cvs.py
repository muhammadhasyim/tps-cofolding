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
CHAIN_ID = "A"

# Legacy paper PDB (22 atoms incl. H) indices — tests only with allow_paper_index_fallback.
DEFAULT_PHI_ATOMS = (4, 6, 8, 14)
DEFAULT_PSI_ATOMS = (6, 8, 14, 16)
DEFAULT_D1_ATOMS = (1, 18)
DEFAULT_D2_ATOMS = (5, 16)
DEFAULT_D3_ATOMS = (6, 15)

__all__ = [
    "ALANINE_CV_NAMES",
    "CHAIN_ID",
    "CV_D1",
    "CV_D2",
    "CV_D3",
    "CV_PHI",
    "CV_PSI",
    "AlanineTorsionIndices",
    "alanine_cv_specs",
    "alanine_oneopes_cv_specs",
    "atom_keys_from_boltz_bundle",
    "format_alanine_torsion_atom_names",
    "make_alanine_oneopes_cv_fn",
    "make_alanine_ramachandran_cv_fn",
    "native_ramachandran_cv",
    "resolve_alanine_aux_distance_indices",
    "resolve_alanine_torsion_indices",
]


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


def atom_keys_from_boltz_bundle(bundle: Any) -> list[tuple[str, int, str]]:
    """Load ordered heavy-atom keys from a vanilla Boltz eval bundle."""
    aa_topo = getattr(bundle, "all_atom_topology", None)
    if aa_topo is not None and hasattr(aa_topo, "atom_keys"):
        return list(aa_topo.atom_keys)
    topo_npz = getattr(bundle, "topo_npz", None)
    if topo_npz is not None:
        from tps_cofolding.io.all_atom_topology import boltz_atom_keys_from_structure
        from tps_cofolding.io.boltz_npz_export import load_topo

        structure, _ = load_topo(Path(topo_npz))
        return boltz_atom_keys_from_structure(structure)
    raise ValueError(
        "alanine CV build requires bundle.topo_npz or all_atom_topology with atom_keys",
    )


def resolve_alanine_torsion_indices(
    atom_keys: Sequence[tuple[str, int, str]],
    *,
    allow_paper_index_fallback: bool = False,
) -> AlanineTorsionIndices:
    """Resolve φ/ψ heavy-atom indices for ACE-ALA-NME (residue 2 = ALA)."""
    if not atom_keys:
        if allow_paper_index_fallback:
            return AlanineTorsionIndices(
                phi_atoms=DEFAULT_PHI_ATOMS,
                psi_atoms=DEFAULT_PSI_ATOMS,
            )
        raise ValueError(
            "alanine φ/ψ requires ACE-ALA-NME atom_keys from bundle.topo_npz; got empty keys",
        )
    chain = CHAIN_ID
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
    except KeyError as exc:
        if allow_paper_index_fallback:
            return AlanineTorsionIndices(
                phi_atoms=DEFAULT_PHI_ATOMS,
                psi_atoms=DEFAULT_PSI_ATOMS,
            )
        inventory = ", ".join(f"{k[0]}:{k[1]}:{k[2]}" for k in atom_keys)
        raise ValueError(
            "failed to resolve ACE-ALA-NME φ/ψ on Boltz heavy-atom keys; "
            f"inventory=[{inventory}]",
        ) from exc


def resolve_alanine_aux_distance_indices(
    atom_keys: Sequence[tuple[str, int, str]],
) -> dict[str, tuple[int, int]]:
    """Heavy-atom analogues of paper MultiCV distances (d1–d3)."""
    return {
        CV_D1: (
            atom_index_from_key(atom_keys, CHAIN_ID, 1, "CH3"),
            atom_index_from_key(atom_keys, CHAIN_ID, 3, "C"),
        ),
        CV_D2: (
            atom_index_from_key(atom_keys, CHAIN_ID, 1, "O"),
            atom_index_from_key(atom_keys, CHAIN_ID, 3, "N"),
        ),
        CV_D3: (
            atom_index_from_key(atom_keys, CHAIN_ID, 2, "CA"),
            atom_index_from_key(atom_keys, CHAIN_ID, 2, "O"),
        ),
    }


def format_alanine_torsion_atom_names(
    atom_keys: Sequence[tuple[str, int, str]],
    indices: AlanineTorsionIndices,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return human-readable atom names for φ and ψ quadruplets."""
    phi_names = tuple(
        f"{atom_keys[i][0]}:{atom_keys[i][1]}:{atom_keys[i][2]}" for i in indices.phi_atoms
    )
    psi_names = tuple(
        f"{atom_keys[i][0]}:{atom_keys[i][1]}:{atom_keys[i][2]}" for i in indices.psi_atoms
    )
    return phi_names, psi_names


def alanine_cv_specs(indices: AlanineTorsionIndices) -> list[dict[str, Any]]:
    return [
        {"name": CV_PHI, "type": "torsion", "atoms": list(indices.phi_atoms)},
        {"name": CV_PSI, "type": "torsion", "atoms": list(indices.psi_atoms)},
    ]


def alanine_oneopes_cv_specs(
    indices: AlanineTorsionIndices | None = None,
    *,
    atom_keys: Sequence[tuple[str, int, str]] | None = None,
    aux_cvs: Sequence[str] = (CV_D1, CV_D2, CV_D3),
    allow_paper_index_fallback: bool = False,
) -> list[dict[str, Any]]:
    """φ/ψ plus optional paper MultiCV distance auxiliaries."""
    if indices is None:
        if atom_keys is None:
            raise ValueError("alanine_oneopes_cv_specs requires indices or atom_keys")
        indices = resolve_alanine_torsion_indices(
            atom_keys,
            allow_paper_index_fallback=allow_paper_index_fallback,
        )
    specs = alanine_cv_specs(indices)
    if not aux_cvs:
        return specs
    if atom_keys is None:
        raise ValueError("aux_cvs require atom_keys for heavy-atom distance resolution")
    aux_map = resolve_alanine_aux_distance_indices(atom_keys)
    for name in aux_cvs:
        atoms = aux_map.get(str(name))
        if atoms is None:
            raise ValueError(f"unknown aux CV {name!r}")
        specs.append({"name": str(name), "type": "distance", "atoms": list(atoms)})
    return specs


def make_alanine_oneopes_cv_fn(
    atom_keys: Sequence[tuple[str, int, str]],
    *,
    aux_cvs: Sequence[str] = (CV_D1, CV_D2, CV_D3),
    allow_paper_index_fallback: bool = False,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return ``coords -> (phi, psi, d1, d2, d3, ...)`` in radians / Å."""
    specs = alanine_oneopes_cv_specs(
        atom_keys=atom_keys,
        aux_cvs=aux_cvs,
        allow_paper_index_fallback=allow_paper_index_fallback,
    )
    cv_fn, _, _ = make_gpu_cv_fn_from_specs(specs, scale_distance_to_nm=False)
    return cv_fn


def make_alanine_ramachandran_cv_fn(
    atom_keys: Sequence[tuple[str, int, str]],
    *,
    allow_paper_index_fallback: bool = False,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return ``coords -> (phi, psi)`` in radians."""
    specs = alanine_cv_specs(
        resolve_alanine_torsion_indices(
            atom_keys,
            allow_paper_index_fallback=allow_paper_index_fallback,
        ),
    )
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

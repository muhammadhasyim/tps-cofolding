"""Tests for ACE-ALA-NME φ/ψ index resolution on vanilla Boltz heavy atoms."""

from __future__ import annotations

import pytest

from tps_cofolding.evaluation.alanine_dipeptide_cvs import (
    resolve_alanine_aux_distance_indices,
    resolve_alanine_torsion_indices,
)

# Boltz heavy-atom walk order for capped ACE-ALA-NME (example inventory).
CAPPED_HEAVY_KEYS = [
    ("A", 1, "C"),
    ("A", 1, "O"),
    ("A", 1, "CH3"),
    ("A", 2, "N"),
    ("A", 2, "CA"),
    ("A", 2, "C"),
    ("A", 2, "O"),
    ("A", 2, "CB"),
    ("A", 3, "N"),
    ("A", 3, "C"),
]

UNCAPPED_AA_KEYS = [
    ("A", 1, "N"),
    ("A", 1, "CA"),
    ("A", 1, "C"),
    ("A", 1, "O"),
    ("A", 1, "CB"),
    ("A", 2, "N"),
    ("A", 2, "CA"),
    ("A", 2, "C"),
    ("A", 2, "O"),
    ("A", 2, "CB"),
]


def test_resolve_capped_phi_psi_indices() -> None:
    indices = resolve_alanine_torsion_indices(CAPPED_HEAVY_KEYS)
    assert indices.phi_atoms == (0, 3, 4, 5)
    assert indices.psi_atoms == (3, 4, 5, 8)


def test_resolve_capped_aux_distances() -> None:
    aux = resolve_alanine_aux_distance_indices(CAPPED_HEAVY_KEYS)
    assert aux["d1"] == (2, 9)
    assert aux["d2"] == (1, 8)
    assert aux["d3"] == (4, 6)


def test_empty_keys_raise_without_fallback() -> None:
    with pytest.raises(ValueError, match="empty keys"):
        resolve_alanine_torsion_indices([])


def test_uncapped_aa_keys_raise_without_fallback() -> None:
    with pytest.raises(ValueError, match="failed to resolve ACE-ALA-NME"):
        resolve_alanine_torsion_indices(UNCAPPED_AA_KEYS)


def test_paper_fallback_only_when_explicit() -> None:
    indices = resolve_alanine_torsion_indices([], allow_paper_index_fallback=True)
    assert indices.phi_atoms == (4, 6, 8, 14)
    assert indices.psi_atoms == (6, 8, 14, 16)

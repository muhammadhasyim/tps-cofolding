"""Tests for cofolding backend abstraction and generic sampler kernels."""

from __future__ import annotations

from tps_cofolding.backends.base import CofoldBackendCapability


def test_cofold_backend_capability_flags() -> None:
    cap_h = CofoldBackendCapability(name="boltz2", n_atoms=10, has_explicit_hydrogens=True)
    cap_heavy = CofoldBackendCapability(name="heavy", n_atoms=8, has_explicit_hydrogens=False)
    assert cap_h.heavy_atom_only is False
    assert cap_heavy.heavy_atom_only is True


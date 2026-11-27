"""Chignolin OPES CVs must work with OF3p/Protenix/DeCAF sessions (no Boltz bundle)."""

from __future__ import annotations

from dataclasses import dataclass




@dataclass
class _FakeNonBoltzSession:
    boltz_atom_keys: list[tuple[str, int, str]]
    backend_atom_keys: list[tuple[str, int, str]] | None = None


def test_resolve_numeric_bias_sigma_skips_adaptive() -> None:
    from tps_cofolding.campaign.schema import resolve_numeric_bias_sigma

    assert resolve_numeric_bias_sigma("ADAPTIVE", fallback=0.12) == 0.12
    assert resolve_numeric_bias_sigma([0.2, 0.3], cv_index=1, fallback=0.1) == 0.3
    assert resolve_numeric_bias_sigma(0.25, fallback=0.1) == 0.25

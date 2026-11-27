"""Tests for Boltz atom-layout fingerprinting and remapping."""

from __future__ import annotations


from tps_cofolding.io.atom_layout import layout_fingerprint


def test_layout_fingerprint_stable() -> None:
    keys = [("A", 1, "N"), ("A", 1, "CA"), ("A", 1, "C")]
    assert layout_fingerprint(keys) == layout_fingerprint(list(keys))
    assert layout_fingerprint(keys) != layout_fingerprint(keys[::-1])



"""ASBS OPES integration tests — skipped in tps-cofolding v1 (training pool not included)."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.skip(
    reason="Training replay pool tests not included in tps-cofolding v1"
)


def test_asbs_opes_placeholder() -> None:
    pass

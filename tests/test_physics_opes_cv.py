"""Physics OPES CV tests — skipped in tps-cofolding v1 (requires OpenMM CV stack)."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.skip(
    reason="OpenMM CV factory tests require physics.openmm (not in tps-cofolding v1)"
)


def test_physics_opes_cv_placeholder() -> None:
    pass

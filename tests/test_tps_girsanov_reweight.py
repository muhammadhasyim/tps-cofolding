"""Training-only Girsanov reweight test — skipped in tps-cofolding v1."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.skip(
    reason="Training-only rollout (AMSDEForwardEngine) not included in tps-cofolding v1"
)


def test_girsanov_placeholder() -> None:
    """Placeholder so pytest collects this module cleanly."""
    pass
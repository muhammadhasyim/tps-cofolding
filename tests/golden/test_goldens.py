"""Each golden run must reproduce its stored digest (see ``harness.py``)."""
from __future__ import annotations

import json

import pytest

from tests.golden import harness


@pytest.mark.slow
@pytest.mark.parametrize("method", harness.METHODS)
def test_golden_run_is_unchanged(method: str) -> None:
    want = json.loads((harness.EXPECTED / f"{method}.json").read_text())
    got = harness._spawn(method)
    changed = sorted(k for k in set(want["files"]) | set(got["files"]) if want["files"].get(k) != got["files"].get(k))
    assert got["state"] == want["state"], "the checkpoint state changed"
    assert not changed, f"files changed: {changed}"
    assert got == want

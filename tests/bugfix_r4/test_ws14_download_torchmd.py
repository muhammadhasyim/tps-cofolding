"""Round 4 WS14: download_torchmd queue filtering."""

from __future__ import annotations

from tps_cofolding.data.prep.download_torchmd import _build_queue


def test_build_queue_excludes_entries_without_protein_when_filtering() -> None:
    """Bug: --proteins filter still queued entries with no protein field."""
    url_data = {
        "training_npy": [
            {"protein": "chignolin", "filename": "a.npy", "url": "http://a"},
            {"filename": "b.npy", "url": "http://b"},
            {"protein": "bba", "filename": "c.npy", "url": "http://c"},
        ]
    }
    queue = _build_queue(url_data, ["training_npy"], {"chignolin"})
    assert [e.get("protein") for e in queue] == ["chignolin"]

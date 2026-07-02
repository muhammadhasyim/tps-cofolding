"""Workstream F: download_torchmd HTTP 416 validation."""

from __future__ import annotations

import importlib.util
import urllib.error
from pathlib import Path
from unittest.mock import patch

import pytest

_REPO = Path(__file__).resolve().parents[2]
_DL_SPEC = importlib.util.spec_from_file_location(
    "download_torchmd",
    _REPO / "src/tps_cofolding/data/prep/download_torchmd.py",
)
assert _DL_SPEC and _DL_SPEC.loader
dl = importlib.util.module_from_spec(_DL_SPEC)
_DL_SPEC.loader.exec_module(dl)


def test_http_416_refuses_rename_when_part_truncated(tmp_path: Path) -> None:
    dest = tmp_path / "file.dat"
    part = dest.with_suffix(dest.suffix + ".part")
    part.write_bytes(b"partial")
    url = "http://example.com/file.dat"

    def fake_urlopen(req, timeout=0):
        raise urllib.error.HTTPError(url, 416, "Range Not Satisfiable", {}, None)

    with patch.object(dl.urllib.request, "urlopen", side_effect=fake_urlopen):
        with patch.object(dl, "_head_content_length", return_value=1000):
            with pytest.raises(RuntimeError, match="416"):
                dl._download_with_resume(url, dest)
    assert part.exists()
    assert not dest.exists()


def test_http_416_renames_when_part_complete(tmp_path: Path) -> None:
    dest = tmp_path / "file.dat"
    part = dest.with_suffix(dest.suffix + ".part")
    data = b"x" * 100
    part.write_bytes(data)
    url = "http://example.com/file.dat"

    def fake_urlopen(req, timeout=0):
        raise urllib.error.HTTPError(url, 416, "Range Not Satisfiable", {}, None)

    with patch.object(dl.urllib.request, "urlopen", side_effect=fake_urlopen):
        with patch.object(dl, "_head_content_length", return_value=len(data)):
            action = dl._download_with_resume(url, dest)
    assert action == "skipped"
    assert dest.read_bytes() == data
    assert not part.exists()

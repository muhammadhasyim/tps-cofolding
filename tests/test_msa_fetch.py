"""Tests for MSA stub detection / validation helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from tps_cofolding.data.msa_fetch import (
    count_a3m_sequences,
    is_stub_msa,
    require_real_msa,
)


def test_count_and_stub_detection(tmp_path: Path) -> None:
    stub = tmp_path / "stub.a3m"
    stub.write_text(">query\nACDE\n", encoding="utf-8")
    assert count_a3m_sequences(stub) == 1
    assert is_stub_msa(stub)

    real = tmp_path / "real.a3m"
    lines = [f">s{i}\nACDE\n" for i in range(12)]
    real.write_text("".join(lines), encoding="utf-8")
    assert count_a3m_sequences(real) == 12
    assert not is_stub_msa(real)
    assert require_real_msa(real) == 12


def test_require_real_msa_rejects_stub(tmp_path: Path) -> None:
    stub = tmp_path / "stub.a3m"
    stub.write_text(">query\nACDE\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="stub"):
        require_real_msa(stub)

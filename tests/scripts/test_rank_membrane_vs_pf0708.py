"""Tests for ranking membrane cases against PF0708."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO / "scripts" / "rank_membrane_vs_pf0708.py"


def _load():
    spec = importlib.util.spec_from_file_location("rank_membrane_vs_pf0708", _SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_identical_sequences_have_unit_identity() -> None:
    mod = _load()
    seq = "ACDEFGHIKLMNPQRSTVWY"
    assert mod.global_identity(seq, seq) == pytest.approx(1.0)


def test_near_sequence_ranks_above_far() -> None:
    mod = _load()
    src = "ACDEFGHIKLMNPQRSTVWYACDE"
    near = "ACDEFGHIKLMNPQRSTVWYAAAA"
    far = "WWWWWWWWWWWWWWWWWWWWWWWW"
    assert mod.global_identity(src, near) > mod.global_identity(src, far)


def test_drop_tm0287_when_v2_present() -> None:
    mod = _load()
    names = ["PF0708", "melB", "TM_0287", "TM_0287v2", "AAC3_out"]
    assert mod.drop_redundant_tm0287(names) == ["PF0708", "melB", "TM_0287v2", "AAC3_out"]


def test_select_targets_is_self_two_near_two_far() -> None:
    mod = _load()
    ranked = [
        {"test_case": "near_a", "identity": 0.40},
        {"test_case": "near_b", "identity": 0.30},
        {"test_case": "mid", "identity": 0.20},
        {"test_case": "far_a", "identity": 0.05},
        {"test_case": "far_b", "identity": 0.02},
    ]
    selected = mod.select_targets(ranked, source="PF0708", n_near=2, n_far=2)
    assert selected == ["PF0708", "near_a", "near_b", "far_a", "far_b"]


def test_rank_writes_five_targets(tmp_path: Path) -> None:
    mod = _load()
    cases = tmp_path / "test_cases"
    refs = tmp_path / "references.csv"
    seqs = {
        "PF0708": "ACDEFGHIKLMNPQRSTVWY" * 8,
        "near_hi": "ACDEFGHIKLMNPQRSTVWY" * 7 + "ACDEAAAAAAACDEAAAA",
        "near_lo": "ACDEFGHIKLMNPQRSTVWY" * 6 + "A" * 40,
        "mid": "ACDEFG" * 20 + "HIKLMN" * 10,
        "TM_0287": "W" * 160,
        "TM_0287v2": "Y" * 160,
        "far_lo": "W" * 80,
    }
    with refs.open("w", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["test_case", "pdbidchain_i", "pdbidchain_j"]
        )
        writer.writeheader()
        for name in seqs:
            writer.writerow(
                {"test_case": name, "pdbidchain_i": "AAAA_A", "pdbidchain_j": "BBBB_A"}
            )
            qdir = cases / name / "query"
            qdir.mkdir(parents=True)
            (qdir / f"{name}.json").write_text(
                json.dumps({"chains": [{"sequence": seqs[name]}]}),
                encoding="utf-8",
            )
    out = tmp_path / "target_rank.json"
    payload = mod.rank_membrane_cases(
        assets_root=tmp_path,
        source="PF0708",
        n_near=2,
        n_far=2,
        output=out,
    )
    assert payload["source"] == "PF0708"
    assert payload["selected"][0] == "PF0708"
    assert len(payload["selected"]) == 5
    assert "TM_0287" not in payload["selected"]
    assert out.is_file()

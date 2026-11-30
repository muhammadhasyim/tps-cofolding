"""PF0708 transfer-ladder homologs: queries, template refs, submit hook."""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest
from tests.local_data import needs_local

_REPO = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO / "scripts" / "pf0708_transfer_ladder.py"
_RANK = _REPO / "scripts" / "rank_membrane_vs_pf0708.py"
_SUBMIT = _REPO / "scripts" / "submit_pf0708_transfer.sh"
_OFFICIAL_CSV = (
    _REPO / "third_party" / "confornets" / "assets" / "membrane" / "references.csv"
)
RANK3 = 0.3068391866913124  # melB
MDFA = 0.3138401559454191


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def ladder():
    return _load(_SCRIPT, "pf0708_transfer_ladder")


@pytest.fixture(scope="module")
def rank():
    return _load(_RANK, "rank_membrane_vs_pf0708")


@pytest.fixture(scope="module")
def pf0708_seq(rank):
    assets = _REPO / "third_party" / "confornets" / "assets" / "membrane"
    return rank.load_query_sequence(assets, "PF0708")


@needs_local("third_party/confornets/assets/membrane/references.csv")
def test_official_references_stay_fifteen() -> None:
    names = []
    with _OFFICIAL_CSV.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            names.append(row["test_case"])
    assert len(names) == 15
    assert "OCC_13226" not in names
    assert "TSIB_1728" not in names
    assert "TM_1701" not in names


def test_ladder_has_three_named_homologs(ladder) -> None:
    names = [row.test_case for row in ladder.LADDER]
    assert names == ["OCC_13226", "TSIB_1728", "TM_1701"]
    uniprots = {row.uniprot for row in ladder.LADDER}
    assert uniprots == {"H3ZRN0", "C6A584", "Q9X227"}


@needs_local("third_party/confornets/assets/membrane/test_cases/PF0708/query/PF0708.json")
def test_ladder_identities_beat_rank3_and_mdfa(ladder, rank, pf0708_seq) -> None:
    for row in ladder.LADDER:
        ident = rank.global_identity(pf0708_seq, row.sequence)
        assert ident > MDFA
        assert ident >= RANK3
        assert abs(ident - row.identity_vs_pf0708) < 1e-6


_CANONICAL_AA3 = frozenset(
    {
        "ALA",
        "CYS",
        "ASP",
        "GLU",
        "PHE",
        "GLY",
        "HIS",
        "ILE",
        "LYS",
        "LEU",
        "MET",
        "ASN",
        "PRO",
        "GLN",
        "ARG",
        "SER",
        "THR",
        "VAL",
        "TRP",
        "TYR",
    }
)


def _ca_atom_lines(text: str) -> list[str]:
    return [
        line
        for line in text.splitlines()
        if line.startswith("ATOM") and line[12:16].strip() == "CA"
    ]


def test_homology_model_copies_aligned_ca(ladder, tmp_path: Path) -> None:
    pdb = tmp_path / "tmpl.pdb"
    pdb.write_text(
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00103.86           N\n"
        "ATOM      2  CA  ALA A   1       1.000   0.000   0.000  1.00103.86           C\n"
        "ATOM      3  C   ALA A   1       2.000   0.000   0.000  1.00103.86           C\n"
        "ATOM      4  O   ALA A   1       3.000   0.000   0.000  1.00103.86           O\n"
        "ATOM      5  N   ALA A   2       0.000   1.000   0.000  1.00 20.00           N\n"
        "ATOM      6  CA  ALA A   2       1.000   1.000   0.000  1.00 20.00           C\n"
        "ATOM      7  C   ALA A   2       2.000   1.000   0.000  1.00 20.00           C\n"
        "ATOM      8  O   ALA A   2       3.000   1.000   0.000  1.00 20.00           O\n",
        encoding="utf-8",
    )
    out = tmp_path / "model.pdb"
    n = ladder.write_homology_pdb(
        template_pdb=pdb,
        template_seq="AA",
        target_seq="SA",
        output=out,
        remark="unit-test",
    )
    assert n == 2
    text = out.read_text(encoding="utf-8")
    assert "SER A   1" in text
    assert "ALA A   2" in text
    assert "  1.000   0.000   0.000" in text
    ca_lines = _ca_atom_lines(text)
    assert len(ca_lines) == 2
    ser_ca, ala_ca = ca_lines
    assert ser_ca[16] == " "
    assert ser_ca[17:20] == "SER"
    assert ala_ca[16] == " "
    assert ala_ca[17:20] == "ALA"
    occ = float(ser_ca[54:60])
    bfac = float(ser_ca[60:66])
    assert occ == pytest.approx(1.0)
    assert bfac <= 99.99
    assert ser_ca[54:66] == f"{occ:6.2f}{bfac:6.2f}"


def test_write_ladder_assets_refs_have_canonical_resnames(ladder, tmp_path: Path) -> None:
    src = _REPO / "third_party" / "confornets" / "assets" / "membrane"
    if not (src / "test_cases" / "PF0708" / "reference" / "6FHZ_A.pdb").is_file():
        pytest.skip("PF0708 template PDBs not checked out")
    dest = tmp_path / "membrane"
    written = ladder.write_ladder_assets(src, dest)
    rows = list(csv.DictReader((dest / "transfer_ladder.csv").open(encoding="utf-8")))
    for name, row in zip(written, rows, strict=True):
        for key in ("pdbidchain_i", "pdbidchain_j"):
            path = dest / "test_cases" / name / "reference" / f"{row[key]}.pdb"
            names = {line[17:20] for line in _ca_atom_lines(path.read_text(encoding="utf-8"))}
            assert names, f"{path} has no CA atoms"
            assert names <= _CANONICAL_AA3, f"{path} non-canonical CA names {names - _CANONICAL_AA3}"


def test_eval_wrapper_passes_n_jobs() -> None:
    text = (_REPO / "scripts" / "run_pf0708_transfer_eval.sh").read_text(encoding="utf-8")
    assert '--n-jobs "${N_JOBS:-8}"' in text


@needs_local("third_party/confornets/assets/membrane/references.csv")
def test_state_refs_resolves_ladder_without_changing_official_fifteen() -> None:
    targets = _load(_REPO / "scripts" / "membrane_targets.py", "membrane_targets")
    assert len(targets.membrane_test_cases(_REPO)) == 15
    assert "OCC_13226" not in targets.membrane_test_cases(_REPO)
    inward, outward = targets.state_refs("OCC_13226", _REPO)
    assert inward == "PF0708IF_A"
    assert outward == "PF0708OF_A"
    inward, outward = targets.state_refs("TM_1701", _REPO)
    assert inward == "PF0708IF_A"
    assert outward == "PF0708OF_A"


def test_write_ladder_assets_query_and_two_refs(ladder, tmp_path: Path) -> None:
    src = _REPO / "third_party" / "confornets" / "assets" / "membrane"
    if not (src / "test_cases" / "PF0708" / "reference" / "6FHZ_A.pdb").is_file():
        pytest.skip("PF0708 template PDBs not checked out")
    dest = tmp_path / "membrane"
    written = ladder.write_ladder_assets(src, dest)
    assert written == ["OCC_13226", "TSIB_1728", "TM_1701"]
    csv_path = dest / "transfer_ladder.csv"
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    assert [r["test_case"] for r in rows] == written
    for name, row in zip(written, rows, strict=True):
        q = dest / "test_cases" / name / "query" / f"{name}.json"
        payload = json.loads(q.read_text(encoding="utf-8"))
        assert payload["chains"][0]["sequence"]
        if_ref = dest / "test_cases" / name / "reference" / f"{row['pdbidchain_i']}.pdb"
        of_ref = dest / "test_cases" / name / "reference" / f"{row['pdbidchain_j']}.pdb"
        assert if_ref.is_file() and if_ref.stat().st_size > 200
        assert of_ref.is_file() and of_ref.stat().st_size > 200
        assert if_ref.read_text(encoding="utf-8") != of_ref.read_text(encoding="utf-8")


def test_merge_ladder_does_not_drop_official(ladder, tmp_path: Path) -> None:
    refs = tmp_path / "references.csv"
    refs.write_text(
        "test_case,pdbidchain_i,pdbidchain_j\nPF0708,6FHZ_A,3VVS_A\nmdfA,6VS1_A,6GV1_A\n",
        encoding="utf-8",
    )
    extra = tmp_path / "transfer_ladder.csv"
    extra.write_text(
        "test_case,pdbidchain_i,pdbidchain_j\nOCC_13226,PF0708IF_A,PF0708OF_A\n",
        encoding="utf-8",
    )
    merged = ladder.merge_ladder_references(refs, extra)
    names = [row["test_case"] for row in csv.DictReader(merged.open(encoding="utf-8"))]
    assert names == ["PF0708", "mdfA", "OCC_13226"]


def test_git_ladder_assets_match_catalog(ladder) -> None:
    src = _REPO / "third_party" / "confornets" / "assets" / "membrane"
    csv_path = src / "transfer_ladder.csv"
    if not csv_path.is_file():
        pytest.skip("transfer_ladder.csv not written yet")
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    assert [r["test_case"] for r in rows] == [row.test_case for row in ladder.LADDER]
    for row in ladder.LADDER:
        q = src / "test_cases" / row.test_case / "query" / f"{row.test_case}.json"
        payload = json.loads(q.read_text(encoding="utf-8"))
        assert payload["chains"][0]["sequence"] == row.sequence
        for ref in (rows[0]["pdbidchain_i"], rows[0]["pdbidchain_j"]):
            path = src / "test_cases" / row.test_case / "reference" / f"{ref}.pdb"
            assert path.is_file()


def test_submit_includes_ladder_without_breaking_official_five() -> None:
    text = _SUBMIT.read_text(encoding="utf-8")
    assert "expected 5 selected targets" in text
    assert "OCC_13226" in text
    assert "TSIB_1728" in text
    assert "TM_1701" in text
    assert "INCLUDE_LADDER" in text
    assert "LADDER_ONLY" in text
    assert "TEST_CASES" in text

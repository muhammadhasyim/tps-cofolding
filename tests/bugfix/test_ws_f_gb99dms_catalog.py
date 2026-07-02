"""Workstream F: gb99dms_catalog extract_chain_sequences fix."""

from __future__ import annotations

from pathlib import Path

from tps_cofolding.data.gb99dms_catalog import extract_chain_sequences


def test_extract_chain_sequences_ignores_hetatm(tmp_path: Path) -> None:
    pdb = tmp_path / "mixed.pdb"
    pdb.write_text(
        "\n".join(
            [
                "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N",
                "ATOM      2  CA  ALA A   1       1.000   0.000   0.000  1.00  0.00           C",
                "HETATM    3 CL   CL  A   2       2.000   0.000   0.000  1.00  0.00          CL",
                "END",
            ]
        )
        + "\n"
    )
    seqs = extract_chain_sequences(pdb)
    assert seqs == {"A": "A"}

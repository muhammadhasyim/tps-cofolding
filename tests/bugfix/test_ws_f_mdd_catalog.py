"""Workstream F: mdd_catalog gro_to_pdb and _parse_gro fixes."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from tps_cofolding.data.mdd_catalog import _parse_gro, gro_to_pdb


def _write_gro(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n")


def _gro_atom_line(
    resseq: int,
    resname: str,
    atomname: str,
    atomnum: int,
    x: float,
    y: float,
    z: float,
) -> str:
    return (
        f"{resseq:5d}{resname:<5}{atomname:>5}{atomnum:5d}"
        f"{x:8.3f}{y:8.3f}{z:8.3f}"
    )


def _minimal_gro(
    *,
    protein_resseq: int = 1,
    lig_resname: str = "LIG",
    coords_nm: tuple[float, float, float] = (0.1, 0.2, 0.3),
) -> list[str]:
    x, y, z = coords_nm
    return [
        "MDD test",
        "    3",
        _gro_atom_line(protein_resseq, "ALA", "N", 1, x, y, z),
        _gro_atom_line(protein_resseq, "ALA", "CA", 2, x + 0.01, y + 0.01, z + 0.01),
        _gro_atom_line(2, lig_resname, "C1", 3, x + 0.4, y + 0.4, z + 0.4),
        "   1.0   1.0   1.0",
    ]


def test_gro_to_pdb_converts_nm_to_angstrom(tmp_path: Path) -> None:
    gro = tmp_path / "test.gro"
    _write_gro(gro, _minimal_gro(coords_nm=(1.0, 2.0, 3.0)))
    pdb = tmp_path / "test.pdb"
    gro_to_pdb(gro, pdb)
    lines = pdb.read_text().splitlines()
    atom_lines = [ln for ln in lines if ln.startswith(("ATOM", "HETATM"))]
    assert atom_lines, "expected atom records"
    # First protein N at 1.0 nm -> 10.0 Å
    assert "  10.000  20.000  30.000" in atom_lines[0]


def test_gro_to_pdb_ligands_on_chains_b_c_not_a(tmp_path: Path) -> None:
    gro = tmp_path / "dual_lig.gro"
    lines = [
        "MDD dual ligand",
        "    4",
        _gro_atom_line(1, "ALA", "N", 1, 0.1, 0.2, 0.3),
        _gro_atom_line(1, "ALA", "CA", 2, 0.11, 0.21, 0.31),
        _gro_atom_line(2, "AAA", "C", 3, 0.4, 0.4, 0.4),
        _gro_atom_line(3, "BBB", "C", 4, 0.5, 0.5, 0.5),
        "   1.0   1.0   1.0",
    ]
    _write_gro(gro, lines)
    pdb = tmp_path / "dual_lig.pdb"
    gro_to_pdb(gro, pdb)
    text = pdb.read_text()
    assert " ALA A" in text
    assert " AAA B" in text
    assert " BBB C" in text
    het_lines = [ln for ln in text.splitlines() if ln.startswith("HETATM")]
    chains = {ln[21] for ln in het_lines}
    assert chains == {"B", "C"}
    assert " A" not in {ln[21] for ln in het_lines}


def test_parse_gro_raises_on_atom_count_mismatch(tmp_path: Path) -> None:
    gro = tmp_path / "bad_count.gro"
    _write_gro(
        gro,
        [
            "title",
            "    5",
            _gro_atom_line(1, "ALA", "N", 1, 0.1, 0.2, 0.3),
            "   1.0   1.0   1.0",
        ],
    )
    with pytest.raises(ValueError, match="atom count mismatch"):
        _parse_gro(gro)


def test_parse_gro_warns_on_short_lines(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    gro = tmp_path / "short_line.gro"
    _write_gro(
        gro,
        [
            "title",
            "    2",
            "short",
            _gro_atom_line(1, "ALA", "CA", 2, 0.11, 0.21, 0.31),
            "   1.0   1.0   1.0",
        ],
    )
    with caplog.at_level(logging.WARNING):
        with pytest.raises(ValueError, match="atom count mismatch"):
            _parse_gro(gro)
    assert any("skipping malformed" in r.message for r in caplog.records)


def test_parse_gro_does_not_use_atom_serial_as_resseq_fallback(tmp_path: Path) -> None:
    gro = tmp_path / "bad_resseq.gro"
    # Columns 0-5 non-numeric; columns 15-20 hold atom serial (99), not residue number.
    _write_gro(
        gro,
        [
            "title",
            "    1",
            "  x  ALA      N   99   0.100   0.200   0.300",
            "   1.0   1.0   1.0",
        ],
    )
    with pytest.raises(ValueError, match="residue number|resseq"):
        _parse_gro(gro)

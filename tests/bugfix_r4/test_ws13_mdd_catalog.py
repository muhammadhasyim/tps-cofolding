"""Round 4 WS13: MDD GRO ligand SMILES coordinate units."""

from __future__ import annotations

from pathlib import Path

from tps_cofolding.data.mdd_catalog import _ligand_smiles_from_gro


def _write_minimal_ligand_gro(path: Path) -> None:
    lines = [
        "title",
        "    4",
        "    1LIG     C1    1   0.100   0.200   0.300",
        "    1LIG     C2    2   0.150   0.250   0.350",
        "    1LIG     O1    3   0.200   0.300   0.400",
        "    1LIG     N1    4   0.250   0.350   0.450",
        "   1.0   1.0   1.0",
    ]
    path.write_text("\n".join(lines) + "\n")


def test_ligand_smiles_from_gro_converts_nm_to_angstrom(tmp_path: Path) -> None:
    """Bug: GRO nm coords were written to PDB without scaling, fragmenting RDKit SMILES."""
    import pytest

    pytest.importorskip("rdkit")
    gro = tmp_path / "lig.gro"
    _write_minimal_ligand_gro(gro)
    smiles = _ligand_smiles_from_gro(gro, "LIG")
    assert smiles
    assert "." not in smiles

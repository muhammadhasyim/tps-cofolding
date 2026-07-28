"""mmCIF holo depositions must convert to PDB before ATOM-record parsing."""

from __future__ import annotations

from pathlib import Path

import pytest

from tps_cofolding.data.native_targets.bm_target_holo import parse_pdb_holo_records
from tps_cofolding.data.native_targets.bm_target_pdb import cif_to_pdb_text, resolve_bm_pdb_text

_7XLP = Path("data/external/hero/7XLP.cif")


@pytest.mark.skipif(not _7XLP.is_file(), reason="7XLP reference missing")
def test_cif_to_pdb_text_parses_protein_and_ligand() -> None:
    text = cif_to_pdb_text(_7XLP)
    assert "ATOM" in text
    holo = parse_pdb_holo_records(_7XLP, pdb_text=text)
    assert len(holo) > 2000
    assert any(key[2] == "FZC" for key in holo)
    assert any(key[2] == "LEU" for key in holo)


@pytest.mark.skipif(not _7XLP.is_file(), reason="7XLP reference missing")
def test_resolve_bm_pdb_text_handles_cif_without_pdbfixer() -> None:
    text = resolve_bm_pdb_text(
        _7XLP,
        use_pdbfixer=False,
        keep_ligands=True,
        remove_heterogens=False,
    )
    holo = parse_pdb_holo_records(_7XLP, pdb_text=text)
    assert len(holo) > 2000

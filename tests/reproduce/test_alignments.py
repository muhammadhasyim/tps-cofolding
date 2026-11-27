"""Every protein chain of the paper's Boltz inputs names the alignment its runs used, and that alignment is here.

The alignments are shipped as the runs read them, because a later query of the ColabFold server need not return
the same sequences. A chain without an ``msa`` key would make Boltz ask the server again (or stop, without
``use_msa_server``), so none may lack one.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
INPUTS = sorted((ROOT / "reproduce" / "inputs" / "boltz").glob("*.yaml"))


def protein_chains(path: Path) -> list[dict]:
    doc = yaml.safe_load(path.read_text())
    return [entry["protein"] for entry in doc["sequences"] if "protein" in entry]


def test_there_are_inputs() -> None:
    assert len(INPUTS) == 15


@pytest.mark.parametrize("path", INPUTS, ids=lambda p: p.stem)
def test_every_protein_chain_names_a_shipped_alignment(path: Path) -> None:
    chains = protein_chains(path)
    assert chains
    for chain in chains:
        msa = chain.get("msa")
        assert msa not in (None, "empty", ""), f"{path.name}: chain {chain['id']} names no alignment"
        assert (ROOT / msa).is_file(), f"{path.name}: {msa} is not in the repository"


@pytest.mark.parametrize("path", INPUTS, ids=lambda p: p.stem)
def test_every_alignment_starts_with_its_chain_and_parses_in_full(path: Path) -> None:
    parse = pytest.importorskip("boltz.data.parse.a3m")
    parse_csv = pytest.importorskip("boltz.data.parse.csv")
    for chain in protein_chains(path):
        file = ROOT / chain["msa"]
        text = file.read_bytes()
        assert b"\x00" not in text, f"{file.name} holds a NUL byte"
        if file.suffix == ".csv":
            msa = parse_csv.parse_csv(file, max_seqs=None)
            first = text.decode().splitlines()[1].split(",", 1)[1]
        else:
            msa = parse.parse_a3m(file, taxonomy=None, max_seqs=None)
            first = text.decode().splitlines()[1]
        assert first == chain["sequence"], f"{file.name}: the first sequence is not chain {chain['id']} of {path.name}"
        assert len(msa.sequences) >= 1

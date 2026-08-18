"""Workstream E bugfix tests: boltz_prep_validation.py (bugs 8, 9, 10)."""

from __future__ import annotations

import pickle

import pytest

from tps_cofolding.backends.boltz import boltz_prep_validation as bpv
from tps_cofolding.backends.boltz.boltz_prep_validation import (
    ALL_ATOM_MODE_STAMP,
    H_INVENTORY_STAMP,
    boltz_prep_cache_ready,
    read_all_atom_mode_stamp,
    validate_boltz_prep_all_atom_consistency,
    validate_h_inventory_stamp,
)


# --- Picklable fake RDKit mols (module level so pickle can resolve them) -------


class _FakeAtom:
    def __init__(self, name):
        self._name = name

    def HasProp(self, _k):
        return True

    def GetProp(self, _k):
        return self._name

    def GetSymbol(self):
        return self._name


class _FakeMol:
    def __init__(self, names):
        self._names = names

    def GetNumAtoms(self):
        return len(self._names)

    def GetAtomWithIdx(self, i):
        return _FakeAtom(self._names[i])


# --- Bug 9: corrupt stamp JSON -------------------------------------------------


def test_read_stamp_corrupt_returns_none(tmp_path):
    (tmp_path / ALL_ATOM_MODE_STAMP).write_text("{ this is not json")
    assert read_all_atom_mode_stamp(tmp_path) is None


def test_validate_h_inventory_stamp_corrupt_is_stale(tmp_path, caplog):
    (tmp_path / H_INVENTORY_STAMP).write_text("{ corrupt")
    with caplog.at_level("WARNING"):
        validate_h_inventory_stamp(
            tmp_path, expected_pH=7.0, expected_hash="abc"
        )
    assert any("corrupt" in r.message.lower() for r in caplog.records)


def test_validate_h_inventory_stamp_missing_is_noop(tmp_path):
    # No stamp present -> nothing to validate (returns without raising).
    validate_h_inventory_stamp(tmp_path, expected_pH=7.0, expected_hash="abc")


# --- Bug 10: manifest read narrowed + logged ----------------------------------


def test_cache_ready_invalid_manifest_returns_false(tmp_path, caplog):
    pytest.importorskip("mashumaro")
    pytest.importorskip("rdkit")
    processed = tmp_path / "processed"
    processed.mkdir(parents=True)
    (processed / "manifest.json").write_text("{ not valid json")
    with caplog.at_level("WARNING"):
        assert boltz_prep_cache_ready(tmp_path, boltz_all_atom=True) is False
    assert any("manifest" in r.message.lower() for r in caplog.records)


def test_cache_ready_missing_manifest_returns_false(tmp_path):
    assert boltz_prep_cache_ready(tmp_path, boltz_all_atom=True) is False


# --- Bug 8: SMILES ligand fallback ambiguity ----------------------------------


def _setup_prep(tmp_path, extra_mols):
    processed = tmp_path / "processed"
    (processed / "structures").mkdir(parents=True)
    (processed / "mols").mkdir(parents=True)
    (processed / "structures" / "rec.npz").write_bytes(b"")
    with (processed / "mols" / "rec.pkl").open("wb") as fh:
        pickle.dump(extra_mols, fh)
    return processed


def test_ambiguous_smiles_fallback_raises(tmp_path, monkeypatch):
    processed = _setup_prep(
        tmp_path,
        {"LIG7": _FakeMol(["C1"]), "LIG8": _FakeMol(["C2"])},
    )
    monkeypatch.setattr(
        "tps_cofolding.io.boltz_npz_export.load_topo", lambda p: (object(), 1)
    )
    monkeypatch.setattr(
        bpv, "_ligand_residue_atom_names", lambda s: {"LIG": ["C1"]}
    )
    with pytest.raises(ValueError, match="unambiguously|ambig"):
        validate_boltz_prep_all_atom_consistency(processed, all_atom=False)


def test_single_smiles_fallback_ok(tmp_path, monkeypatch):
    processed = _setup_prep(tmp_path, {"LIG1": _FakeMol(["C1"])})
    monkeypatch.setattr(
        "tps_cofolding.io.boltz_npz_export.load_topo", lambda p: (object(), 1)
    )
    monkeypatch.setattr(
        bpv, "_ligand_residue_atom_names", lambda s: {"LIG": ["C1"]}
    )
    # Single unambiguous entry -> resolves without raising.
    validate_boltz_prep_all_atom_consistency(processed, all_atom=False)

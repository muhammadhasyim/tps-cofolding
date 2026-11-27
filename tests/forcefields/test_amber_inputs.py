"""Choices made before a system is built: force-field files, ligand templates, the parameter cache."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tps_cofolding.forcefields import amber
from tps_cofolding.forcefields.amber import AmberInputs, AmberParameterError

EFTU = Path(__file__).resolve().parents[2] / "reproduce" / "inputs" / "forcefields" / "eftu"
needs_eftu = pytest.mark.skipif(not (EFTU / "ligand_ff_cache.json").is_file(), reason="the EF-Tu force-field inputs are not in this tree")


def test_protein_alone_needs_one_file():
    assert amber.force_field_files() == ("amber14-all.xml",)
    assert amber.force_field_files(solvent="obc2") == ("amber14-all.xml", "implicit/obc2.xml")
    assert amber.force_field_files(include_ions=True, solvent="obc2") == ("amber14-all.xml", "amber14/tip3p.xml", "implicit/obc2.xml")


def test_unknown_solvent_is_refused():
    with pytest.raises(ValueError, match="choose 'vacuum' or 'obc2'"):
        amber.force_field_files(solvent="tip3p")


def test_rna_needs_its_two_residue_files(tmp_path):
    with pytest.raises(AmberParameterError, match="5' monophosphate and the 3' aminoacyl ester"):
        amber.force_field_files(include_rna_ester=True)
    p5, pe = tmp_path / "rna_5p.xml", tmp_path / "ester.xml"
    p5.write_text("<ForceField/>")
    with pytest.raises(AmberParameterError):
        amber.force_field_files(include_rna_ester=True, inputs=AmberInputs(rna_5p_monophosphate=p5, phe_trna_ester=pe))
    pe.write_text("<ForceField/>")
    files = amber.force_field_files(include_ions=True, include_rna_ester=True, solvent="obc2",
                                    inputs=AmberInputs(rna_5p_monophosphate=p5, phe_trna_ester=pe))
    assert files == ("amber14-all.xml", "amber14/tip3p.xml", str(p5), str(pe), "implicit/obc2.xml")


def test_a_ligand_needs_a_template_folder(tmp_path):
    with pytest.raises(AmberParameterError, match="no folder of ligand templates was given"):
        AmberInputs().ligand_template("GDP")
    with pytest.raises(AmberParameterError, match="no ligand template for residue GDP"):
        AmberInputs(ligand_templates=tmp_path).ligand_template("GDP")
    (tmp_path / "GDP.pkl").write_bytes(b"")
    assert AmberInputs(ligand_templates=tmp_path).ligand_template("GDP") == tmp_path / "GDP.pkl"


def test_nucleotide_protonation_states():
    """GDP has three ionizable phosphate oxygens here and GppNHp four; each state removes hydrogens from a subset."""
    for name, n in (("GDP", 3), ("GNP", 4)):
        states = amber.NUCLEOTIDE_DEPROTONATION[name]
        assert len(states["physiological"]) == n and len(states["monoprotonated"]) == n - 1 and states["cached_neutral"] == ()
        assert set(states["monoprotonated"]) < set(states["physiological"])


@needs_eftu
def test_charges_of_a_cached_ligand_come_from_the_cache():
    """GDP(3-) is in the EF-Tu parameter cache: its charges are read from there, sum to -3, and a request for
    another formal charge or another molecule finds nothing."""
    cache = EFTU / "ligand_ff_cache.json"
    doc = json.loads(cache.read_text())
    rec = next(r for r in doc["gaff-2.11"].values() if r["label"] == "GDP_physiological_q-3")
    qs, digest = amber._cached_charges(cache, rec["smiles"], -3, rec["n_atoms"])
    assert qs.shape == (40,) and qs.sum() == pytest.approx(-3.0, abs=1e-3)
    assert digest == rec["ffxml_sha256"]
    assert amber._cached_charges(cache, rec["smiles"], -2, rec["n_atoms"]) == (None, None)
    assert amber._cached_charges(cache, "C", 0, 5) == (None, None)
    assert amber._cached_charges(EFTU / "phe_trna_ester.xml", rec["smiles"], -3, 40) == (None, None)  # not a cache


@needs_eftu
def test_the_cache_is_copied_per_process(tmp_path, monkeypatch):
    monkeypatch.setattr(amber.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(amber, "_PID_CACHE_FILES", {})
    cache = EFTU / "ligand_ff_cache.json"
    copy = Path(amber._process_local_cache(cache))
    assert copy.parent == tmp_path and copy != cache and copy.read_bytes() == cache.read_bytes()
    assert amber._process_local_cache(cache) == str(copy)  # once per process
    fresh = tmp_path / "new" / "cache.json"
    assert amber._process_local_cache(fresh) == str(fresh) and fresh.parent.is_dir()  # a new cache is used in place


@needs_eftu
def test_eftu_parameter_files_are_the_ones_of_the_provenance_record():
    import hashlib

    prov = json.loads((EFTU / "parameter_provenance.json").read_text())
    for rec in prov["files"].values():
        assert hashlib.sha256((EFTU / rec["path"]).read_bytes()).hexdigest() == rec["sha256"]


def test_file_tags_change_with_the_file(tmp_path):
    f = tmp_path / "patch.xml"
    f.write_text("<ForceField/>")
    first = amber._file_tags(("amber14-all.xml", str(f)))
    assert first[0] == "amber14-all.xml" and first[1].startswith(f"{f}:")
    f.write_text("<ForceField></ForceField>")
    assert amber._file_tags(("amber14-all.xml", str(f))) != first


def test_residue_classes_do_not_overlap():
    assert not (amber.PROTEIN & amber.RNA) and not (amber.RNA & amber.DNA) and not (amber.IONS & amber.PROTEIN)
    assert len(amber.PROTEIN) == 20
    assert np.all([len(n) <= 3 for n in amber.PROTEIN | amber.RNA | amber.DNA | amber.IONS])

"""``reproduce/prepare/crystal_refs.py`` and ``eftu_refs.py`` rebuild the crystal-pose references the campaigns read.

The first tests need nothing but the tree: every ``reproduce/data/xtal_refs/...`` file a campaign names is one the
two modules build. The rebuild tests need the fetched data and the crystals and are skipped without them:

    TPS_CRYSTAL_DIR          folder with 7XLP.cif, 1A9U.cif, 2P5A.cif, 1EXM.cif, 1TUI.cif, 1HA3.cif, 1TTT.cif
    TPS_RNP_GROUND_TRUTH     ground_truth folder of the Runs N' Poses benchmark (for the three rnp_* references)
    TPS_PREP_ROOT            prepared inputs (default reproduce/data/boltz_prep)
    TPS_XTAL_REFS            the references to compare with (default reproduce/data/xtal_refs)

CCD entries are read from ``$TPS_SUCOS_CACHE`` when set, else fetched from the RCSB into a temporary folder. The
arrays of each rebuilt reference must equal the fetched ones; ``meta`` (file names) is not compared.
"""
from __future__ import annotations

import importlib
import os
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
CAMPAIGNS = ROOT / "reproduce" / "campaigns"
PREPARE = ROOT / "reproduce" / "prepare"

pytestmark = pytest.mark.skipif(not (PREPARE / "crystal_refs.py").is_file(), reason="reproduce/prepare is not in this tree")


def _mod(name: str):
    return importlib.import_module(f"reproduce.prepare.{name}")


def _named_xtal_refs() -> set[str]:
    out: set[str] = set()

    def walk(node):
        if isinstance(node, dict):
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
        elif isinstance(node, str) and node.startswith("reproduce/data/xtal_refs/"):
            out.add(node.removeprefix("reproduce/data/xtal_refs/"))

    for path in CAMPAIGNS.glob("*/*.yaml"):
        walk(yaml.safe_load(path.read_text()))
    return out


@pytest.mark.skipif(not CAMPAIGNS.is_dir(), reason="reproduce/campaigns is not in this tree")
def test_every_crystal_reference_a_campaign_names_is_built_here():
    cr, er = _mod("crystal_refs"), _mod("eftu_refs")
    built = {f"{name}/reference.npz" for name in cr.PAPER_SINGLE}
    built |= {f"{name}/reference_copy_{c}.npz" for name in cr.PAPER_TWO_SITE for c in "BC"}
    built |= {f"eftu_switch/{key}_{code}_{pid}.npz" for key, refs in er.POSE_REFS.items()
              for code, (pid, _chain) in refs.items()}
    built.add(f"eftu_switch/eftu_ternary_trna_{er.TRNA_XTAL}.npz")
    assert _named_xtal_refs() == built


def test_the_earlier_symmetry_rule_keeps_the_identity_first(monkeypatch):
    cr = _mod("crystal_refs")
    pytest.importorskip("rdkit")
    from rdkit import Chem

    mol = Chem.MolFromSmiles("OC(=O)C")  # acetic acid: the bond orders tell the two oxygens apart
    for atom, name in zip(mol.GetAtoms(), ("O1", "C1", "O2", "C2")):
        atom.SetProp("_Name", name)
    monkeypatch.setattr("tps_cofolding.cvs.sucos.reference.ccd_mol", lambda code: mol)
    perms = cr.ccd_bond_symmetries("ACY", ["C1", "C2", "O1", "O2"])
    assert perms.shape == (1, 4) and (perms[0] == np.arange(4)).all()


def _env_dir(name: str, default: Path | None = None) -> Path | None:
    value = os.environ.get(name)
    path = Path(value) if value else default
    return path if path is not None and path.is_dir() else None


CRYSTALS = _env_dir("TPS_CRYSTAL_DIR")
PREP_ROOT = _env_dir("TPS_PREP_ROOT", ROOT / "reproduce" / "data" / "boltz_prep")
XTAL_REFS = _env_dir("TPS_XTAL_REFS", ROOT / "reproduce" / "data" / "xtal_refs")
RNP_GT = _env_dir("TPS_RNP_GROUND_TRUTH")
needs_data = pytest.mark.skipif(not (CRYSTALS and PREP_ROOT and XTAL_REFS),
                                reason="set TPS_CRYSTAL_DIR and fetch reproduce/data (or set TPS_PREP_ROOT, TPS_XTAL_REFS)")


@pytest.fixture
def sucos_cache(tmp_path, monkeypatch):
    if not os.environ.get("TPS_SUCOS_CACHE"):
        monkeypatch.setenv("TPS_SUCOS_CACHE", str(tmp_path / "sucos_cache"))


def _same_arrays(a: Path, b: Path) -> None:
    za, zb = np.load(a), np.load(b)
    assert sorted(za.files) == sorted(zb.files)
    for k in za.files:
        if k != "meta":
            assert np.array_equal(za[k], zb[k]), (a.name, k)


@needs_data
def test_paper_references_rebuild_exactly(tmp_path, sucos_cache):
    cr = _mod("crystal_refs")
    only = [n for n, v in cr.PAPER_SINGLE.items() if v[4] != "rnp" or RNP_GT] + list(cr.PAPER_TWO_SITE)
    written = cr.build_paper(PREP_ROOT, CRYSTALS, RNP_GT, tmp_path, only)
    assert written
    for path in written:
        _same_arrays(path, XTAL_REFS / path.relative_to(tmp_path))
    for name in cr.PAPER_SINGLE:
        if (tmp_path / name).is_dir():
            assert (tmp_path / name / "native_live.cif").read_bytes() == (XTAL_REFS / name / "native_live.cif").read_bytes()


@needs_data
def test_eftu_references_rebuild_exactly(tmp_path, sucos_cache):
    er = _mod("eftu_refs")
    summary = er.build_references(PREP_ROOT, CRYSTALS, tmp_path)
    assert all(v["self_rmsd"] < 1e-2 for v in summary["pose"].values())
    for path in sorted(tmp_path.glob("*.npz")):
        assert path.read_bytes() == (XTAL_REFS / "eftu_switch" / path.name).read_bytes(), path.name

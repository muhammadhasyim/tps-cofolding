"""The AMBER system of chignolin (10 residues, the smallest system of the paper) against stored values.

The reference values were computed with the code this module was ported from (research code, not part of this repository),
with which the port agrees to the last digit on the same machine. The structure is state 1 of the paper's chignolin
landscape, a model output. Needs OpenMM; skipped without it.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("openmm")
pytest.importorskip("gemmi")

from tps_cofolding.forcefields.build import build_system, fix_methine_hydrogens, validate_system_completeness  # noqa: E402
from tps_cofolding.forcefields.energy import AmberEnergy, EnergyFunction  # noqa: E402
from tps_cofolding.forcefields.structure import read_heavy_atoms  # noqa: E402

REF_DIR = Path(__file__).parent / "reference"
CIF = REF_DIR / "chignolin_S1.cif"
REF = json.loads((REF_DIR / "amber_chignolin.json").read_text())


@pytest.fixture(scope="module")
def chignolin():
    atoms, xh0 = read_heavy_atoms(CIF)
    return atoms, xh0, AmberEnergy(CIF, xh0, ligand=None, platform="CPU")


def test_system_has_the_atoms_and_forces_of_the_reference(chignolin):
    atoms, xh0, ef = chignolin
    assert isinstance(ef, EnergyFunction)
    assert len(ef.x0) == REF["n_atoms"] == 138  # 76 heavy atoms of the model, the terminal OXT, 61 hydrogens
    assert ef.forces == REF["forces"]
    assert "CustomGBForce" in ef.forces  # OBC2 implicit solvent
    assert ef.h_fixed == REF["h_fixed"] == []


def test_heavy_atom_map(chignolin):
    atoms, xh0, ef = chignolin
    assert len(ef.heavy) == REF["n_model_atoms"] == 76
    assert ef.heavy[:12].tolist() == REF["heavy_map_first"]
    assert hashlib.sha256(np.asarray(ef.heavy, dtype=np.int64).tobytes()).hexdigest() == REF["heavy_map_sha256"]
    # the model's heavy atoms sit in the system exactly where the model put them
    np.testing.assert_allclose(ef.x0[ef.heavy], xh0, atol=1e-5)
    top = ef.built.model.topology
    names = [(a.residue.name, a.name) for a in top.atoms()]
    assert [names[i] for i in ef.heavy] == [(a[1], a[2]) for a in atoms]
    assert sum(a.name == "OXT" for a in top.atoms()) == 1 and "OXT" not in {a[2] for a in atoms}


def test_energy_and_gradient_at_the_start(chignolin):
    _, _, ef = chignolin
    u, g = ef.energy_grad(ef.x0)
    assert u == pytest.approx(REF["energy"], rel=1e-6)
    assert np.linalg.norm(g) == pytest.approx(REF["grad_norm"], rel=1e-6)
    for atom, axis, value in REF["grad_components"]:
        assert g[atom, axis] == pytest.approx(value, rel=1e-5, abs=1e-5)


def test_gradient_is_the_derivative_of_the_energy(chignolin):
    """Central differences with a step of 0.01 Å: the CPU platform of OpenMM sums the nonbonded and solvent terms
    in single precision, so a much shorter step drowns in rounding."""
    _, _, ef = chignolin
    _, g = ef.energy_grad(ef.x0)
    h = 1e-2
    for atom, axis in ((0, 0), (17, 2), (int(ef.heavy[40]), 1), (len(ef.x0) - 1, 0)):
        xp, xm = ef.x0.copy(), ef.x0.copy()
        xp[atom, axis] += h
        xm[atom, axis] -= h
        fd = (ef.energy_grad(xp)[0] - ef.energy_grad(xm)[0]) / (2 * h)
        assert g[atom, axis] == pytest.approx(fd, abs=0.05)


def test_system_is_complete_and_charged_as_the_peptide(chignolin):
    _, _, ef = chignolin
    done = ef.built.completeness
    assert done["net_charge"] == -2  # GYDPETGTWG with charged termini: Asp and Glu
    assert done["n_particles"] == 138 and done["chain_charges"] == {"A": -2.0}
    again = validate_system_completeness(ef.built.model.topology, ef.built.system)
    assert again["parameter_sha256"] == done["parameter_sha256"]
    assert ef.built.preparation["repairs"] == ["add_protein_c_terminal_oxt"]
    assert ef.built.preparation["added_repair_heavy_atoms"] == ["A:GLY10.OXT"]
    assert ef.built.max_heavy_drift <= 1e-4


def test_vacuum_system_differs_by_the_solvent_term_only(chignolin):
    _, xh0, ef = chignolin
    vac = build_system(CIF, xh0, with_ligand=False, platform="CPU")
    assert vac.scope == "protein" and not vac.has_implicit_solvent
    assert sorted(type(f).__name__ for f in vac.system.getForces()) == [f for f in ef.forces if f != "CustomGBForce"]
    assert vac.system.getNumParticles() == 138
    assert vac.source_map == ef.built.source_map


def test_building_twice_gives_the_same_hydrogens(chignolin):
    _, xh0, ef = chignolin
    again = AmberEnergy(CIF, xh0, ligand=None, platform="CPU")
    np.testing.assert_array_equal(again.x0, ef.x0)


def test_misplaced_methine_hydrogen_is_put_back(chignolin):
    """Reflect the hydrogen of one C-alpha through its carbon: it is found and returned to the side away from
    the three heavy neighbours, at 1.09 Å."""
    _, _, ef = chignolin
    top = ef.built.model.topology
    pos = ef.x0.copy()
    assert fix_methine_hydrogens(top, pos) == []
    ca = next(a for a in top.atoms() if a.residue.name == "TYR" and a.name == "CA")
    ha = next(a for a in top.atoms() if a.residue is ca.residue and a.name == "HA")
    pos[ha.index] = 2.0 * pos[ca.index] - pos[ha.index]
    assert fix_methine_hydrogens(top, pos) == [f"TYR{ca.residue.id}:CA"]
    assert np.linalg.norm(pos[ha.index] - pos[ca.index]) == pytest.approx(1.09)
    assert np.linalg.norm(pos[ha.index] - ef.x0[ha.index]) < 0.25


def test_wrong_histidine_variants_are_refused(chignolin):
    from tps_cofolding.forcefields.amber import AmberInputs, ChemistryValidationError

    _, xh0, _ = chignolin
    with pytest.raises(ChemistryValidationError, match="histidine variants are given for residues"):
        build_system(CIF, xh0, with_ligand=False, inputs=AmberInputs(histidine_variants={"3": "HID"}))


def test_non_finite_coordinates_are_refused(chignolin):
    from tps_cofolding.forcefields.amber import ChemistryValidationError

    _, xh0, _ = chignolin
    bad = xh0.copy()
    bad[5, 1] = np.nan
    with pytest.raises(ChemistryValidationError, match="Non-finite"):
        build_system(CIF, bad, with_ligand=False)
    with pytest.raises(ValueError, match="Unsupported scope"):
        build_system(CIF, xh0, scope="everything")

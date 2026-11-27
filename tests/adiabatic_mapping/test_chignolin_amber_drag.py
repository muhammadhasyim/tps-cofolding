"""Chignolin carried along the first points of its string in ff14SB/OBC2, against stored records.

The reference records were computed with the code this package was ported from (research code, not part of this
repository); on the same machine the port reproduces them to the last digit, and
they in turn equal the first records of the paper's stored run. The tolerances below leave room for another
processor: the minimizations stop when the largest force is below 0.05 kcal/mol/Å and the collective variables are
within 0.01 Å of the string, so two machines agree to a small fraction of those. Needs OpenMM; skipped without it.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("openmm")
pytest.importorskip("gemmi")
pytest.importorskip("torch")

from tps_cofolding.adiabatic_mapping import cvs as CV  # noqa: E402
from tps_cofolding.adiabatic_mapping.drag import drag_structure  # noqa: E402
from tps_cofolding.adiabatic_mapping.structure_checks import Geometry  # noqa: E402
from tps_cofolding.adiabatic_mapping.relax import relax_structure  # noqa: E402
from tps_cofolding.adiabatic_mapping.report import work  # noqa: E402
from tps_cofolding.forcefields.energy import AmberEnergy  # noqa: E402
from tps_cofolding.forcefields.structure import read_heavy_atoms  # noqa: E402

CIF = Path(__file__).parents[1] / "forcefields" / "reference" / "chignolin_S1.cif"
REF = json.loads((Path(__file__).parent / "reference" / "amber_chignolin_drag.json").read_text())


@pytest.fixture(scope="module")
def system():
    """Chignolin on its two hydrogen-bond distances, Asp3 N-Gly7 O and Asp3 N-Thr8 O (Å)."""
    atoms, xh0 = read_heavy_atoms(CIF)
    ix = {(a[0], a[2]): i for i, a in enumerate(atoms)}
    cv = CV.make_cvs([CV.distance(ix[(3, "N")], ix[(7, "O")]), CV.distance(ix[(3, "N")], ix[(8, "O")])])
    return atoms, xh0, cv


@pytest.fixture(scope="module")
def dragged(system):
    atoms, xh0, cv = system
    ef = AmberEnergy(CIF, xh0, ligand=None, platform="CPU")
    geo = Geometry(atoms, xh0, [], cv)
    return drag_structure(ef, cv, np.array(REF["path"]), xh0, observe=geo, sweeps=1, **REF["minimizer"])


def test_round_trip_records_match_the_reference(dragged):
    rec = REF["records"]
    assert dragged["leg"].tolist() == rec["leg"] and dragged["index"].tolist() == rec["index"]
    assert dragged["converged"].tolist() == rec["converged"] == [True] * 8
    np.testing.assert_allclose(dragged["u"], rec["u"], atol=5e-3)
    np.testing.assert_allclose(dragged["s"], rec["s"], atol=2e-3)
    np.testing.assert_allclose(dragged["lam"], rec["lam"], atol=0.5)
    np.testing.assert_allclose(dragged["rmsd_start"], rec["rmsd_start"], atol=0.02)
    np.testing.assert_allclose(dragged["bond_dev"], rec["bond_dev"], atol=5e-3)
    assert dragged["chir_flips"].tolist() == rec["chir_flips"] == [0.0] * 8


def test_structures_sit_on_the_string(dragged, system):
    _, _, cv = system
    path = np.array(REF["path"])
    assert dragged["viol"].max() <= REF["minimizer"]["tol_cv"]
    np.testing.assert_allclose(dragged["s"], path[dragged["index"]], atol=REF["minimizer"]["tol_cv"])
    # the stored heavy atoms (single precision) give the stored collective variables
    for xh, s in zip(dragged["xh"], dragged["s"]):
        np.testing.assert_allclose(cv(xh.astype(float))[0], s, atol=1e-4)


def test_out_and_back_agree_on_this_single_branch(dragged):
    """Four neighbouring points of the native basin: one branch of minima, so the way back retraces the way out,
    and the work of the holding forces accounts for the change of energy."""
    out, back = dragged["leg"] == 0, dragged["leg"] == 1
    np.testing.assert_allclose(dragged["u"][back][::-1], dragged["u"][out], atol=0.05)
    w = work(dragged["lam"][out][None], dragged["s"][out][None])[0]
    np.testing.assert_allclose(w, dragged["u"][out] - dragged["u"][out][0], atol=0.02)


def test_refinement_leaves_a_single_branch_alone(dragged):
    assert dragged["ref_changed"].tolist() == [0]
    out, back = dragged["leg"] == 0, dragged["leg"] == 1
    np.testing.assert_allclose(dragged["ref_u"], np.minimum(dragged["u"][out], dragged["u"][back][::-1]), atol=1e-9)
    assert dragged["ref_xh"].shape == (4, 76, 3)


def test_direct_relaxation_of_the_model_structure(system):
    """The model's structure of state 1 minimized with the variables held at the second string point: lower than
    the dragged structure at the same point by a few hundredths (a different local minimum of the side chains)."""
    atoms, xh0, cv = system
    ref = REF["relax"]
    ef = AmberEnergy(CIF, xh0, ligand=None, platform="CPU")
    r = relax_structure(ef, cv, ref["target"], xh0, observe=Geometry(atoms, xh0, [], cv), **ref["minimizer"])
    assert r.converged == ref["converged"]
    assert r.u == pytest.approx(ref["u"], abs=5e-3)
    np.testing.assert_allclose(r.s, ref["s"], atol=2e-3)
    np.testing.assert_allclose(r.lam, ref["lam"], atol=0.5)
    rec = r.record()
    assert rec["chir_flips"] == 0.0 and rec["bond_dev"] < 0.1 and rec["h_fixed"] == []
    assert json.dumps(rec)  # plain numbers
    assert r.xh.shape == (76, 3)

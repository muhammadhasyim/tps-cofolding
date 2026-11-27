"""The map between the model's heavy atoms and the atoms of a force-field system."""
from __future__ import annotations

import numpy as np
import pytest

from tps_cofolding.adiabatic_mapping.cvs import flat_energy, on_force_field_atoms
from tps_cofolding.forcefields.energy import EnergyFunction, ModelAtoms, energy_function


def test_model_atoms_are_read_from_force_field_coordinates():
    heavy = np.array([2, 0, 5])  # model atom -> force-field atom; atoms 1, 3, 4 are hydrogens
    x = np.arange(18.0).reshape(6, 3)
    model = ModelAtoms(heavy, x[heavy])
    np.testing.assert_array_equal(model(x), x[[2, 0, 5]])
    assert len(model.lost) == 0


def test_jacobian_goes_back_to_force_field_atoms():
    heavy = np.array([2, 0, 5])
    model = ModelAtoms(heavy, np.zeros((3, 3)))
    jh = np.arange(18.0).reshape(2, 3, 3) + 1.0
    jac = model.jacobian(jh, 6)
    assert jac.shape == (2, 6, 3)
    np.testing.assert_array_equal(jac[:, [2, 0, 5]], jh)
    np.testing.assert_array_equal(jac[:, [1, 3, 4]], 0.0)


def test_an_atom_the_force_field_lacks_rides_on_its_nearest_neighbour():
    """Model atom 2 has no force-field atom (-1); it keeps its starting offset from model atom 1, the nearest."""
    heavy = np.array([0, 1, -1])
    xh0 = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [3.5, 1.0, 0.0]])
    model = ModelAtoms(heavy, xh0)
    assert model.lost.tolist() == [2] and model.anchor.tolist() == [1]
    x = np.array([[0.0, 0.0, 0.0], [4.0, 2.0, 1.0]])
    np.testing.assert_allclose(model(x), [[0.0, 0.0, 0.0], [4.0, 2.0, 1.0], [4.5, 3.0, 1.0]])
    ok = np.zeros((1, 3, 3))
    ok[0, 1] = 1.0
    np.testing.assert_array_equal(model.jacobian(ok, 2)[0, 1], [1.0, 1.0, 1.0])
    bad = np.zeros((1, 3, 3))
    bad[0, 2, 0] = 1.0  # a collective variable that depends on the atom the force field lacks
    with pytest.raises(ValueError, match="depends on a model atom that the force field does not have"):
        model.jacobian(bad, 2)


class Springs:
    name = "springs"

    def __init__(self):
        self.x0 = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [2.0, 0.0, 0.0]])
        self.heavy = np.array([0, 2])

    def energy_grad(self, x):
        return 0.5 * float((x * x).sum()), x.copy()


def test_adaptors_to_flat_coordinates():
    ef = Springs()
    assert isinstance(ef, EnergyFunction)
    u, g = flat_energy(ef, 3)(ef.x0.ravel())
    assert u == pytest.approx(2.5) and g.shape == (9,)
    model = ModelAtoms(ef.heavy, ef.x0[ef.heavy])

    def cv(xh):  # distance between the two model atoms
        d = xh[1] - xh[0]
        r = np.linalg.norm(d)
        return np.array([r]), np.stack([-d / r, d / r])[None]

    s, jac = on_force_field_atoms(cv, model, 3)(ef.x0.ravel())
    assert s == pytest.approx([2.0]) and jac.shape == (1, 9)
    np.testing.assert_allclose(jac.reshape(3, 3), [[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])


def test_unknown_energy_function_is_refused():
    with pytest.raises(ValueError, match="choose 'amber' or 'amaro'"):
        energy_function("charmm", "model.cif", np.zeros((1, 3)))

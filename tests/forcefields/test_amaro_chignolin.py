"""AMARO on chignolin against stored values computed with the code this module was ported from.

Needs the AMARO weights (``TPS_AMARO_CKPT``) and torchmd-net, neither of which is in this tree; skipped without them.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gemmi")
pytest.importorskip("torch")

REF_DIR = Path(__file__).parent / "reference"
CIF = REF_DIR / "chignolin_S1.cif"
REF = json.loads((REF_DIR / "amaro_chignolin.json").read_text())


@pytest.fixture(scope="module")
def amaro():
    ckpt = os.environ.get("TPS_AMARO_CKPT")
    if not ckpt or not Path(ckpt).is_file():
        pytest.skip("the AMARO weights are not available (TPS_AMARO_CKPT)")
    from tps_cofolding.forcefields.amaro import AmaroEnergy
    from tps_cofolding.forcefields.structure import read_heavy_atoms

    xh0 = read_heavy_atoms(CIF)[1]
    try:
        return AmaroEnergy(CIF, xh0, device="cpu", checkpoint=ckpt)
    except ImportError as exc:
        pytest.skip(f"torchmd-net is not importable: {exc}")


def test_every_model_atom_is_a_force_field_atom(amaro):
    assert len(amaro.x0) == REF["n_atoms"] == 76
    np.testing.assert_array_equal(amaro.heavy, np.arange(76))
    assert len(amaro.scored) == 76  # chignolin is all protein


def test_energy_and_gradient_at_the_start(amaro):
    u, g = amaro.energy_grad(amaro.x0)
    assert u == pytest.approx(REF["energy"], rel=1e-5)
    assert g.shape == (76, 3) and g.dtype == np.float64
    assert np.linalg.norm(g) == pytest.approx(REF["grad_norm"], rel=1e-4)
    for atom, axis, value in REF["grad_components"]:
        assert g[atom, axis] == pytest.approx(value, rel=1e-3, abs=1e-3)


def test_gradient_is_the_derivative_of_the_energy(amaro):
    """Central differences with a step of 0.1 Å: the model runs in single precision."""
    _, g = amaro.energy_grad(amaro.x0)
    atom, axis, _ = REF["grad_components"][0]
    xp, xm = amaro.x0.copy(), amaro.x0.copy()
    xp[atom, axis] += 0.1
    xm[atom, axis] -= 0.1
    fd = (amaro.energy_grad(xp)[0] - amaro.energy_grad(xm)[0]) / 0.2
    assert g[atom, axis] == pytest.approx(fd, rel=0.05)

"""Contract tests for :class:`~tps_cofolding.physics.bias.plumed_md.PlumedMDSession`.

Mirrors the call sequence in ``third_party/plumed2/python/test/test_run.py``
(init, per-step staging, calc/update, getters) using ``EXTRACV`` inputs instead
of atom-based collective variables.
"""

from __future__ import annotations

import numpy as np
import pytest

from tps_cofolding.physics.bias.plumed_md import PlumedMDSession

from tests.plumed_helpers import plumed_available, pytestmark_plumed, requires_plumed

pytestmark = [pytestmark_plumed, requires_plumed]


def test_extracv_evaluate_commit_update_cycle() -> None:
    """Side-effect-free evaluate vs commit/update on a RESTRAINT bias."""
    kbt = 1.0
    at, kappa = 0.25, 120.0

    with PlumedMDSession(["cv"], kbt=kbt) as session:
        session.add_action(f"bias: RESTRAINT ARG=cv AT={at} KAPPA={kappa}")

        v0 = session.evaluate([0.0], step=1)
        assert v0 == pytest.approx(0.5 * kappa * (0.0 - at) ** 2)

        # evaluate() must not advance deposition state for paced actions.
        v0_repeat = session.evaluate([0.5], step=1)
        assert v0_repeat == pytest.approx(0.5 * kappa * (0.5 - at) ** 2)

        v_commit = session.commit([0.5], step=1)
        assert v_commit == pytest.approx(v0_repeat)
        assert session.step == 1

        v_step2 = session.commit([0.75], step=2)
        assert v_step2 == pytest.approx(0.5 * kappa * (0.75 - at) ** 2)
        assert session.step == 2


def test_getter_refresh_matches_test_run_pattern() -> None:
    """``add_getter`` uses the same rank/buffer pattern as ``test_run.py``."""
    with PlumedMDSession(["cv"], kbt=1.0) as session:
        session.add_action("bias: RESTRAINT ARG=cv AT=0.0 KAPPA=50.0")
        bias_buf = session.add_getter("bias.bias")

        session.evaluate([0.2], step=1)
        first = float(bias_buf[0])

        session.evaluate([0.4], step=2)
        second = float(bias_buf[0])

        assert second != pytest.approx(first)
        assert second == pytest.approx(0.5 * 50.0 * 0.4**2)


@pytest.mark.skipif(not plumed_available(), reason="plumed python package not installed")
def test_real_atom_passthrough_smoke() -> None:
    """Optional ``n_atoms > 0`` path: positions/box staging does not crash."""
    n_atoms = 3
    with PlumedMDSession(["cv"], kbt=1.0, n_atoms=n_atoms) as session:
        session.add_action("bias: RESTRAINT ARG=cv AT=0.0 KAPPA=10.0")

        box = np.diag(10.0 * np.ones(3, dtype=np.float64))
        positions = np.arange(n_atoms * 3, dtype=np.float64).reshape(n_atoms, 3)
        session.set_box(box)
        session.set_positions(positions)
        session.set_masses(np.ones(n_atoms, dtype=np.float64))
        session.set_charges(np.zeros(n_atoms, dtype=np.float64))

        v = session.evaluate([0.1], step=1)
        assert np.isfinite(v)
        session.commit([0.2], step=2)
        assert session.step == 2

"""The force-field code is optional: the package imports without OpenMM and its companions, and says what to install."""
from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from tps_cofolding.forcefields._optional import MissingForceFieldDependency, require, require_program

SRC = Path(__file__).resolve().parents[2] / "src"
OPTIONAL = ("openmm", "openmmforcefields", "openff", "rdkit", "gemmi")


def run_without_optional(code: str) -> subprocess.CompletedProcess:
    """Run ``code`` in a fresh interpreter in which the optional modules cannot be imported."""
    prelude = f"""
        import sys
        sys.path.insert(0, {str(SRC)!r})
        for name in {OPTIONAL!r}:
            sys.modules[name] = None      # 'import name' now raises ImportError
    """
    return subprocess.run([sys.executable, "-c", textwrap.dedent(prelude) + textwrap.dedent(code)],
                          capture_output=True, text=True, timeout=600)


def test_packages_import_without_the_optional_modules():
    done = run_without_optional("""
        import tps_cofolding
        import tps_cofolding.forcefields, tps_cofolding.adiabatic_mapping
        from tps_cofolding.forcefields import amber, build, energy, amaro, structure
        from tps_cofolding.adiabatic_mapping import minimizer, drag, relax, exact_band, cvs, structure_checks, report, discrepancy
        from tps_cofolding.forcefields import AmberEnergy, AmberInputs, ModelAtoms, build_system
        print("ok")
    """)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"


def test_importing_the_packages_loads_no_optional_module():
    done = subprocess.run([sys.executable, "-c", textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {str(SRC)!r})
        import tps_cofolding.forcefields, tps_cofolding.adiabatic_mapping
        from tps_cofolding.forcefields import amber, build, energy
        print(sorted(m for m in sys.modules if m.split(".")[0] in {OPTIONAL!r}))
    """)], capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"


def test_a_missing_module_names_the_extra_to_install():
    done = run_without_optional("""
        import numpy as np
        from tps_cofolding.forcefields import AmberEnergy, MissingForceFieldDependency
        try:
            AmberEnergy("model.cif", np.zeros((3, 3)))
        except MissingForceFieldDependency as exc:
            print(exc)
    """)
    assert done.returncode == 0, done.stderr
    assert "openmm is needed" in done.stdout and "pip install tps-cofolding[forcefields]" in done.stdout


def test_require_returns_the_module_or_raises_an_import_error():
    assert require("json").dumps([1]) == "[1]"
    with pytest.raises(MissingForceFieldDependency, match=r"no_such_module_xyz is needed for a test.*tps-cofolding\[forcefields\]"):
        require("no_such_module_xyz.sub", "a test")
    assert issubclass(MissingForceFieldDependency, ImportError)


def test_a_missing_program_is_reported_where_it_is_needed(monkeypatch):
    monkeypatch.setenv("PATH", "")
    with pytest.raises(MissingForceFieldDependency, match="`antechamber` is needed for AM1-BCC charges.*not on PATH"):
        require_program("antechamber", "AM1-BCC charges")
    monkeypatch.undo()
    assert Path(require_program("sh", "running a shell")).is_file()

"""Optional dependencies of the force-field code, imported where they are used.

OpenMM, openmmforcefields, the OpenFF toolkit, gemmi and RDKit are not needed to sample the model, so nothing here
is imported with the package. A function that needs one of them asks for it through :func:`require`, which turns a
missing module into a message that names the extra to install.
"""
from __future__ import annotations

import importlib
import shutil
from types import ModuleType

EXTRA = "pip install tps-cofolding[forcefields]"


class MissingForceFieldDependency(ImportError):
    """An optional module or an external program of the force-field code is not available."""


def require(module: str, purpose: str = "the force-field energies") -> ModuleType:
    """Import ``module`` or raise :class:`MissingForceFieldDependency` naming the extra that provides it."""
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        top = module.split(".")[0]
        raise MissingForceFieldDependency(
            f"{top} is needed for {purpose} and is not installed; install the optional dependencies with `{EXTRA}` "
            f"(OpenMM, openmmforcefields and AmberTools are distributed through conda-forge)"
        ) from exc


def require_program(name: str, purpose: str) -> str:
    """Full path of the external program ``name`` (looked up on ``PATH`` now), or a clear error."""
    path = shutil.which(name)
    if path is None:
        raise MissingForceFieldDependency(
            f"the program `{name}` is needed for {purpose} and is not on PATH; it is part of AmberTools "
            f"(conda-forge package `ambertools`). Activate the environment that holds it, or add its bin folder to PATH"
        )
    return path

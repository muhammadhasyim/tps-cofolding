"""Transition path sampling with OPES biases and score-tempered replica exchange on the Boltz-2 co-folding model.

Importing the package is cheap: torch, Boltz, OpenMM and matplotlib are imported when a name that needs them is
first used. The names below are loaded on first access; everything else lives in the subpackages
(:mod:`tps_cofolding.tps` and :mod:`tps_cofolding.campaign` for the sampler, :mod:`tps_cofolding.analysis` for landscapes from a run,
:mod:`tps_cofolding.forcefields` and :mod:`tps_cofolding.adiabatic_mapping` for energies along a path).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__version__ = "0.1.0"

#: name -> module that defines it
_LAZY = {
    "Model": "tps_cofolding.api.model",
    "Potential": "tps_cofolding.api.potential",
    "System": "tps_cofolding.api.system",
    "TPSIntegrator": "tps_cofolding.api.integrator",
    "TorchOPESPotential": "tps_cofolding.api.potential",
    "Topology": "tps_cofolding.api.topology",
    "WallPotential": "tps_cofolding.api.potential",
    "TorchOPESBias": "tps_cofolding.enhanced.opes.bias",
    "BoltzSamplerCore": "tps_cofolding.backends.boltz2.sampler_core",
    "BoltzSnapshot": "tps_cofolding.backends.boltz2.snapshot",
    "TrajFrame": "tps_cofolding.backends.boltz2.snapshot",
    "boltz_snapshot_descriptor": "tps_cofolding.backends.boltz2.snapshot",
}

__all__ = [
    "BoltzSamplerCore",
    "BoltzSnapshot",
    "Model",
    "Potential",
    "System",
    "TPSIntegrator",
    "Topology",
    "TorchOPESBias",
    "TorchOPESPotential",
    "TrajFrame",
    "WallPotential",
    "__version__",
    "boltz_snapshot_descriptor",
]


def __getattr__(name: str) -> Any:
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_LAZY})


if TYPE_CHECKING:
    from tps_cofolding.api.integrator import TPSIntegrator
    from tps_cofolding.api.model import Model
    from tps_cofolding.api.potential import Potential, TorchOPESPotential, WallPotential
    from tps_cofolding.api.system import System
    from tps_cofolding.api.topology import Topology
    from tps_cofolding.backends.boltz2.sampler_core import BoltzSamplerCore
    from tps_cofolding.backends.boltz2.snapshot import BoltzSnapshot, TrajFrame, boltz_snapshot_descriptor
    from tps_cofolding.enhanced.opes.bias import TorchOPESBias

"""Simulation helpers: OPES bias, energy-teacher backends, and AMOEBA/OpenMM teacher.

Enhanced sampling biases live in :mod:`tps_cofolding.physics.bias`:

* **TorchOPESBias** -- GPU-native OPES matching PLUMED OPESmetad exactly; production class.
* **Harmonic umbrella** -- kept for reference; not used by the diffusion TPS pipeline.

MACE-POLAR-1 + ddX energy-teacher helpers (optional heavy deps, **TEMPORARILY DEPRECATED**):

* :mod:`tps_cofolding.physics.mace_polar_energy`
* :mod:`tps_cofolding.physics.ddx_solvation`
* :mod:`tps_cofolding.physics.implicit_solvent_energy`

Also exposed via lazy attributes on this package (see ``__getattr__``).
"""

import os
import warnings

from tps_cofolding.physics.bias import (
    CVValue,
    EnhancedSamplingBias,
    HarmonicUmbrellaBias,
    TorchOPESBias,
)

__all__ = [
    "CVValue",
    "EnhancedSamplingBias",
    "HarmonicUmbrellaBias",
    "TorchOPESBias",
    "DDXSolvation",
    "DDXSolvationConfig",
    "ImplicitSolventMACE",
    "ImplicitSolventMACEAsKjMolBackend",
    "ImplicitSolventMACEConfig",
    "MACEPolarEnergyConfig",
    "MACEPolarEnergyForce",
]


def _deprecation_warning():
    if not os.environ.get("GENAI_TPS_ENABLE_ENERGY_TEACHER"):
        warnings.warn(
            "MACE+ddX energy teacher features are temporarily deprecated. "
            "Set GENAI_TPS_ENABLE_ENERGY_TEACHER=1 to re-enable.",
            DeprecationWarning,
            stacklevel=2,
        )


def __getattr__(name: str):
    """Lazy-import optional backends so ``import tps_cofolding.physics`` stays light."""
    if name in {
        "MACEPolarEnergyConfig",
        "MACEPolarEnergyForce",
        "DDXSolvationConfig",
        "DDXSolvation",
        "ImplicitSolventMACEConfig",
        "ImplicitSolventMACE",
        "ImplicitSolventMACEAsKjMolBackend",
    }:
        _deprecation_warning()

    if name == "MACEPolarEnergyConfig":
        from tps_cofolding.physics.mace_polar_energy import MACEPolarEnergyConfig

        return MACEPolarEnergyConfig
    if name == "MACEPolarEnergyForce":
        from tps_cofolding.physics.mace_polar_energy import MACEPolarEnergyForce

        return MACEPolarEnergyForce
    if name == "DDXSolvationConfig":
        from tps_cofolding.physics.ddx_solvation import DDXSolvationConfig

        return DDXSolvationConfig
    if name == "DDXSolvation":
        from tps_cofolding.physics.ddx_solvation import DDXSolvation

        return DDXSolvation
    if name == "ImplicitSolventMACEConfig":
        from tps_cofolding.physics.implicit_solvent_energy import ImplicitSolventMACEConfig

        return ImplicitSolventMACEConfig
    if name == "ImplicitSolventMACE":
        from tps_cofolding.physics.implicit_solvent_energy import ImplicitSolventMACE

        return ImplicitSolventMACE
    if name == "ImplicitSolventMACEAsKjMolBackend":
        from tps_cofolding.physics.implicit_solvent_energy import ImplicitSolventMACEAsKjMolBackend

        return ImplicitSolventMACEAsKjMolBackend
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
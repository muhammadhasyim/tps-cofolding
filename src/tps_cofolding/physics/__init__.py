"""Simulation helpers: OPES bias and CV utilities.

Enhanced sampling biases live in :mod:`tps_cofolding.physics.bias`:

* **TorchOPESBias** -- GPU-native OPES matching PLUMED OPESmetad exactly; production class.
* **Harmonic umbrella** -- kept for reference; not used by the diffusion TPS pipeline.
"""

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
]

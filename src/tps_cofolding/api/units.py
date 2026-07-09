"""Physical constants for the OpenMM-style API (kJ/mol energy units)."""

from __future__ import annotations

# Boltzmann constant in kJ/(mol*K); matches the codebase default kbt=2.4943398 at 300 K.
BOLTZMANN_KJ_PER_MOL_K: float = 0.00831446261815324


def kbt_from_temperature(temperature_kelvin: float) -> float:
    return BOLTZMANN_KJ_PER_MOL_K * float(temperature_kelvin)

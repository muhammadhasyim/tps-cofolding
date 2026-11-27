"""Measured equilibria as penalties, to set beside the chances of the model.

The penalty of a state is the logarithm of the population ratio of the ground state to the state, a free-energy
difference in units of ``k_B T``. The functions here turn what experiments report (a two-state fit of a melt, a
population, a binding cycle) into that penalty, and a chance of the model into the bound it gives.

A chance of the model for a *region* that contains a state bounds the population of the state from above, so
minus its logarithm is a lower bound on the penalty (:func:`region_bound`); it is not a free-energy difference.
"""
from __future__ import annotations

import math
from typing import Any

__all__ = [
    "GAS_CONSTANT",
    "cycle_engaged_fraction",
    "penalty_of_population",
    "region_bound",
    "two_state_unfolding",
]

#: Gas constant in kcal / (mol K).
GAS_CONSTANT = 1.987204259e-3


def two_state_unfolding(enthalpy: float, entropy: float, temperature: float) -> dict[str, float]:
    """Stability of a fold from a two-state fit with no heat-capacity change.

    ``enthalpy`` of unfolding in kcal/mol, ``entropy`` of unfolding in cal/(mol K), ``temperature`` in kelvin.
    Returns the unfolding free energy in kcal/mol and in ``k_B T``, and the unfolded share
    ``exp(-dG) / (1 + exp(-dG))``.
    """
    dg = enthalpy - temperature * entropy * 1e-3
    kt = dg / (GAS_CONSTANT * temperature)
    return {"dG_kcal_per_mol": dg, "dG_kT": kt, "unfolded_share": math.exp(-kt) / (1.0 + math.exp(-kt))}


def penalty_of_population(p_ground: float, p_state: float | None = None) -> float:
    """Penalty ``ln(p_ground / p_state)`` in ``k_B T``; ``p_state`` defaults to the rest, ``1 - p_ground``."""
    return math.log(p_ground / ((1.0 - p_ground) if p_state is None else p_state))


def cycle_engaged_fraction(k_d: float, k_act: float) -> dict[str, float]:
    """Engaged fraction of an intramolecular clamp from a binding cycle.

    A ligand that binds only the released form with the dissociation constant ``k_d`` of the isolated domain
    half-saturates the clamped protein at ``k_act = k_d (1 + K)``, with ``K`` the ratio of engaged to released.
    Returns ``K``, the engaged fraction ``K / (1 + K) = 1 - k_d / k_act`` and the penalty ``ln K`` of the
    released form (same units for both constants).
    """
    K = k_act / k_d - 1.0
    return {"K": K, "engaged_fraction": 1.0 - k_d / k_act, "penalty_kT": math.log(K)}


def region_bound(n_in: int, n: int) -> dict[str, Any]:
    """What a count of independent structures in a region says about a state inside it.

    Returns the chance ``n_in / n``, minus its logarithm (a lower bound on the penalty of any state inside the
    region; with no structure in the region the one-sided 95% bound ``-ln(3 / n)``), and the relative counting
    uncertainty ``1 / sqrt(n_in)`` of that logarithm.
    """
    p = n_in / n
    return {"n_in": int(n_in), "n": int(n), "chance": p,
            "minus_ln_p": -math.log(p) if n_in else -math.log(3.0 / n), "bound_from_zero_count": n_in == 0,
            "counting_uncertainty": (1.0 / math.sqrt(n_in)) if n_in else None}

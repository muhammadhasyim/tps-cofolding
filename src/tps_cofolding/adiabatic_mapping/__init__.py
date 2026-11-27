"""Adiabatic mapping: one molecular system carried along a string of the model, in a physical energy.

A string of the model is a path between states of its landscape in the plane of two collective variables (CVs).
To ask what a force field makes of that pathway, one system is carried along it: at each string point the CVs are
held at the point's values by Lagrange multipliers (augmented Lagrangian) while the force-field energy is
minimized over all other degrees of freedom; each point starts from the structure of the previous one; the path is
walked out and back. The multipliers are the forces that hold the system on the string, lam_i = dE*/ds_i.

``minimizer``    constrained minimizer (augmented Lagrangian)
``drag``         the walk out and back, and the refinement sweep
``relax``        the same minimization started from the model's own structures
``exact_band``   a piecewise-constant score held within a band
``cvs``          CV values and Jacobians used as constraints
``structure_checks``  checks on a dragged structure: chirality, bond lengths, contacts
``report``       profiles relative to the first point, medians over starts (numbers only)
``discrepancy``  dragged structures against the model's structures along the string

The energy functions are in :mod:`tps_cofolding.forcefields`. Energies are in kcal/mol and lengths in Å.
"""
from __future__ import annotations

from tps_cofolding.adiabatic_mapping.drag import drag, drag_structure, lower_leg, refine, subsample
from tps_cofolding.adiabatic_mapping.minimizer import ConstrainedMinimum, constrained_minimize
from tps_cofolding.adiabatic_mapping.relax import RelaxedStructure, nearest_structures, relax_structure

__all__ = [
    "ConstrainedMinimum",
    "RelaxedStructure",
    "constrained_minimize",
    "drag",
    "drag_structure",
    "lower_leg",
    "nearest_structures",
    "refine",
    "relax_structure",
    "subsample",
]

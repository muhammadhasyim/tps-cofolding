"""Collective variables as differentiable functions of the model's heavy atoms (Å), with their Jacobians.

A collective variable is written once, as a PyTorch function of the heavy-atom coordinates (n, 3) in the model's
order; :func:`make_cvs` turns a list of them into the values-and-Jacobian callable that the constrained minimizer
needs, and :func:`on_force_field_atoms` moves that callable onto the flat coordinates of a force-field system.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import torch

    from tps_cofolding.forcefields.energy import ModelAtoms

#: heavy atoms (n, 3) Å -> (values (m,), Jacobian (m, n, 3))
HeavyAtomCVs = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


def distance(i: int, j: int) -> Callable[[torch.Tensor], torch.Tensor]:
    """Distance |x_i - x_j| between two atoms."""
    import torch

    return lambda x: torch.linalg.norm(x[i] - x[j])


def make_cvs(funcs: Sequence[Callable[[torch.Tensor], torch.Tensor]]) -> HeavyAtomCVs:
    """``funcs``: callables torch (n, 3) -> scalar. Returns f(xh numpy (n, 3)) -> (s (m,), J (m, n, 3)).

    Values and derivatives are computed in double precision by automatic differentiation.
    """
    import torch

    def f(xh: np.ndarray):
        x = torch.tensor(np.asarray(xh, dtype=np.float64), requires_grad=True)
        s, jac = [], []
        for fn in funcs:
            v = fn(x)
            (g,) = torch.autograd.grad(v, x)
            s.append(float(v.detach()))
            jac.append(g.numpy())
        return np.array(s), np.stack(jac)

    return f


def on_force_field_atoms(cv: HeavyAtomCVs, model: ModelAtoms, n_atoms: int):
    """The collective variables of the model's heavy atoms as a function of the flat force-field coordinates.

    Returns ``f(x (3 n_atoms,)) -> (s (m,), ds/dx (m, 3 n_atoms))``; hydrogens and other atoms the model does not
    have get zero derivatives.
    """

    def f(xf: np.ndarray):
        s, jh = cv(model(xf.reshape(n_atoms, 3)))
        return s, model.jacobian(jh, n_atoms).reshape(len(s), -1)

    return f


def flat_energy(energy_function, n_atoms: int):
    """``energy_function.energy_grad`` on flat coordinates: ``f(x (3 n,)) -> (U, dU/dx (3 n,))``."""

    def f(xf: np.ndarray):
        u, g = energy_function.energy_grad(xf.reshape(n_atoms, 3))
        return u, g.ravel()

    return f

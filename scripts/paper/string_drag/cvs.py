"""Collective variables as differentiable functions of the model's heavy atoms (Å), with their Jacobians."""
from __future__ import annotations

import numpy as np
import torch


def distance(i: int, j: int):
    return lambda x: torch.linalg.norm(x[i] - x[j])


def make_cvs(funcs):
    """``funcs``: callables torch (n, 3) -> scalar. Returns f(xh numpy (n, 3)) -> (s (m,), J (m, n, 3))."""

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

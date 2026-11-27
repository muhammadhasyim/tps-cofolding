"""Optimized PyTorch tensor contractions via opt_einsum.

Drop-in replacement for ``torch.einsum`` with contraction-order optimization
and BLAS dispatch. Uses the PyTorch backend so results stay on the input
device (CPU/CUDA) and participate in autograd like native ``torch.einsum``.

See https://optimized-einsum.readthedocs.io/en/stable/
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from opt_einsum import contract, contract_path
from torch import Tensor

PathLike = Any


@lru_cache(maxsize=128)
def _contraction_path(equation: str, shapes: tuple[tuple[int, ...], ...]) -> PathLike:
    """Cache contraction paths keyed by equation and operand shapes."""
    return contract_path(equation, *shapes, shapes=True, optimize="auto")[0]


def einsum(equation: str, /, *operands: Tensor) -> Tensor:
    """Evaluate an einsum-like expression on PyTorch tensors.

    Operands must be ``torch.Tensor`` on the same device. Gradients flow through
    all differentiable inputs; behavior matches ``torch.einsum`` for supported
    subscripts.
    """
    if not operands:
        raise ValueError("einsum requires at least one operand")
    path = _contraction_path(equation, tuple(op.shape for op in operands))
    return contract(equation, *operands, optimize=path, backend="torch")

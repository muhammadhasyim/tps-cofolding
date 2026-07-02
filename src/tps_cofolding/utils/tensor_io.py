"""Shared utilities for converting torch tensors to JSON-serializable types.

Keeping this in a small dedicated module avoids duplicating the same conversion
logic in both :mod:`tps_driver` and any script / logger that handles CV values.
"""

from __future__ import annotations

from typing import Union

try:
    import torch

    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    _TORCH_AVAILABLE = False


def cv_to_jsonable(
    t: "Union[torch.Tensor, float, int, None]",
) -> "Union[float, list[float], None]":
    """Convert a CV value to a JSON-serializable Python scalar or list.

    Parameters
    ----------
    t:
        A 0-D or 1-D ``torch.Tensor``, a Python ``float``/``int``, or ``None``.

    Returns
    -------
    ``float`` for scalars, ``list[float]`` for vectors, ``None`` for ``None`` or
    empty tensors.

    Notes
    -----
    For 0-D CUDA tensors this performs **one** `.item()` host sync; for
    1-D tensors it performs **one** `.cpu()` transfer (not per-element).
    """
    if t is None:
        return None
    if not _TORCH_AVAILABLE or not isinstance(t, torch.Tensor):
        return float(t)  # type: ignore[arg-type]
    if t.numel() == 0:
        return None
    if t.numel() == 1:
        return float(t.detach().reshape(()).item())
    return t.detach().float().cpu().tolist()

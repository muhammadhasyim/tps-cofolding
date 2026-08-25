"""Shared deprecation warnings for features outside the supported TPS+OPES core."""

from __future__ import annotations

import warnings

DEPRECATED_CORE_MESSAGE = (
    "is deprecated and is not part of the supported TPS+OPES core "
    "(PLUMED bias, Torch OPES, multiple-walkers / replica exchange / "
    "guided regrow, and co-folding backends)."
)


def warn_deprecated(name: str, *, replacement: str | None = None) -> None:
    """Emit a :class:`DeprecationWarning` for a retired module or entry point.

    Parameters
    ----------
    name
        Fully qualified module or feature name being retired.
    replacement
        Optional supported alternative to mention in the warning.
    """
    message = f"{name} {DEPRECATED_CORE_MESSAGE}"
    if replacement:
        message = f"{message} Use {replacement} instead."
    warnings.warn(message, DeprecationWarning, stacklevel=3)

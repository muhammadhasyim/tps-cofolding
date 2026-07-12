"""Robust NumPy archive loading for partially written TPS checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from zipfile import BadZipFile

import numpy as np


class NpzLoadError(RuntimeError):
    """Raised when an ``.npz`` archive cannot be read."""


def safe_load_npz(
    path: str | Path,
    *,
    allow_pickle: bool = False,
) -> np.lib.npyio.NpzFile:
    """Load ``.npz`` with a clear error when the file is truncated or corrupt."""
    npz_path = Path(path)
    if not npz_path.is_file():
        raise FileNotFoundError(npz_path)
    try:
        return np.load(npz_path, allow_pickle=allow_pickle)
    except BadZipFile as exc:
        raise NpzLoadError(
            f"{npz_path} is not a valid npz archive (partial write or corruption). "
            "Wait for the TPS run to finish or use an earlier checkpoint."
        ) from exc
    except ValueError as exc:
        if "pickled" in str(exc).lower() or "zip" in str(exc).lower():
            raise NpzLoadError(
                f"{npz_path} is not a valid npz archive (partial write or corruption). "
                "Wait for the TPS run to finish or use an earlier checkpoint."
            ) from exc
        raise


def safe_npz_arrays(
    path: str | Path,
    *,
    allow_pickle: bool = False,
) -> dict[str, Any]:
    """Load all arrays from an ``.npz`` into a plain dict."""
    with safe_load_npz(path, allow_pickle=allow_pickle) as data:
        return {key: data[key] for key in data.files}


__all__ = ["NpzLoadError", "safe_load_npz", "safe_npz_arrays"]

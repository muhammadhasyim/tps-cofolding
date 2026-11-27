"""Reference-coordinate caches ``<name>_native_x1.npz``: where they are, how they are written and read.

A cache holds the coordinates of a reference structure in the atom order of the model (``x1``, in angstrom), the
mask of real atoms, the version of the code that built it and where the structure came from.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tps_cofolding.campaign import files as campaign_files

logger = logging.getLogger(__name__)

__all__ = [
    "X1_CACHE_VERSION",
    "load_native_coords_angstrom",
    "load_x1_cache",
    "resolve_bm_target_cache_path",
    "save_x1_cache",
]

X1_CACHE_VERSION = "holo-v17"


def resolve_bm_target_cache_path(cache_dir: Path, name: str) -> Path:
    """Return ``{cache_dir}/{name}_native_x1.npz``."""
    return Path(cache_dir) / f"{name}_native_x1.npz"


def save_x1_cache(
    x1: torch.Tensor,
    atom_mask: torch.Tensor,
    path: Path,
    *,
    x1_source: str = "",
    pdb_id: str = "",
    target_name: str = "",
    h_provenance: str = "",
    atom_keys: object | None = None,
) -> None:
    """Save (x1, atom_mask) to a .npz cache file.

    When ``atom_keys`` is provided, also writes a ``*.layout.json`` sidecar with
    the layout fingerprint for order-strict validation.
    """
    import numpy as np

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        x1=x1.detach().float().cpu().numpy(),
        atom_mask=atom_mask.detach().float().cpu().numpy(),
        cache_version=np.array(X1_CACHE_VERSION),
        x1_source=np.array(str(x1_source)),
        pdb_id=np.array(str(pdb_id)),
        target_name=np.array(str(target_name)),
        h_provenance=np.array(str(h_provenance)),
    )
    if atom_keys is not None:
        from tps_cofolding.io.atom_layout import write_layout_sidecar

        write_layout_sidecar(path, atom_keys, source=str(x1_source or target_name))
    logger.info("X_1* cache saved: %s", path)


def _npz_scalar_to_str(raw: Any) -> str:
    """Return a Python string from an npz scalar/string array."""
    if raw.ndim == 0:
        return str(raw.item())
    if raw.size == 0:
        return ""
    return str(raw.reshape(-1)[0])


def load_x1_cache(path: Path) -> tuple[torch.Tensor, torch.Tensor, str | None, dict[str, str]]:
    """Load (x1, atom_mask[, cache_version]) plus optional provenance metadata."""
    import numpy as np

    d = np.load(path)
    version = None
    if "cache_version" in d:
        version = _npz_scalar_to_str(d["cache_version"])
    provenance = {
        "x1_source": _npz_scalar_to_str(d["x1_source"]) if "x1_source" in d else "",
        "pdb_id": _npz_scalar_to_str(d["pdb_id"]) if "pdb_id" in d else "",
        "target_name": _npz_scalar_to_str(d["target_name"]) if "target_name" in d else "",
        "h_provenance": _npz_scalar_to_str(d["h_provenance"]) if "h_provenance" in d else "",
    }
    return torch.from_numpy(d["x1"]), torch.from_numpy(d["atom_mask"]), version, provenance


def load_native_coords_angstrom(
    target_name: str,
    *,
    cache_dir: str | Path,
    repo_root: Path | str | None = None,
) -> np.ndarray:
    """Load native ``X_1*`` coordinates (Å) from ``{cache_dir}/{name}_native_x1.npz``.

    ``cache_dir`` is ``study.native_cache_dir`` of a campaign; a relative one is looked for under ``repo_root``
    (the explicit root, when given), the working directory and the folder of the campaign file.
    """
    cache_path = campaign_files.existing_path(
        resolve_bm_target_cache_path(Path(cache_dir), target_name),
        key="study.native_cache_dir",
        root=repo_root,
    )
    x1, _, _, _ = load_x1_cache(cache_path)
    x1_np = x1.detach().cpu().numpy()
    if x1_np.ndim == 3:
        x1_np = x1_np[0]
    return np.asarray(x1_np, dtype=np.float64)

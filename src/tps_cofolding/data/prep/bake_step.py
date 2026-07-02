"""TorchMD-amber artifact baking for per-target hydrogen polish."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def ensure_torch_amber_artifact(
    *,
    bundle: Any,
    artifact_path: Path | None,
    boltz_cache: Path,
    skip_bake: bool = False,
    reference_coords_angstrom: Any | None = None,
) -> Path | None:
    """Return an existing TorchMD-amber artifact path, or None if bake is skipped/unavailable."""
    del bundle, boltz_cache, reference_coords_angstrom  # reserved for future bake integration

    if skip_bake or artifact_path is None:
        return None

    path = Path(artifact_path)
    if path.is_file() and path.stat().st_size > 0:
        return path

    logger.warning(
        "TorchMD-amber artifact %s is missing and offline bake is not configured; skipping H polish.",
        path.name,
    )
    return None


__all__ = ["ensure_torch_amber_artifact"]

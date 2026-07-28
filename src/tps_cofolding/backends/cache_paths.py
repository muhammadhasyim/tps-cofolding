"""Repo-relative default cache paths for multi-model checkpoints.

Launch paths must not depend on ``OPENFOLD_CACHE`` / ``PROTENIX_ROOT_DIR``.
CLI ``--checkpoint`` (and related study keys) override these defaults.
"""

from __future__ import annotations

from pathlib import Path

from tps_cofolding.paths import repo_root

__all__ = [
    "DEFAULT_OF3P_CHECKPOINT_NAME",
    "DEFAULT_PROTENIX_MODEL_NAME",
    "default_decaf_cache",
    "default_of3p_cache",
    "default_of3p_checkpoint",
    "default_protenix_checkpoint",
    "default_protenix_root",
]


DEFAULT_OF3P_CHECKPOINT_NAME = "of3-p2-155k.pt"
DEFAULT_PROTENIX_MODEL_NAME = "protenix_base_default_v1.0.0"


def default_of3p_cache() -> Path:
    return repo_root() / ".cache" / "openfold"


def default_of3p_checkpoint() -> Path:
    return default_of3p_cache() / DEFAULT_OF3P_CHECKPOINT_NAME


def default_protenix_root() -> Path:
    return repo_root() / ".cache" / "protenix"


def default_protenix_checkpoint(
    *,
    model_name: str = DEFAULT_PROTENIX_MODEL_NAME,
) -> Path:
    return default_protenix_root() / "checkpoint" / f"{model_name}.pt"


def default_decaf_cache() -> Path:
    return repo_root() / ".cache" / "decaf"

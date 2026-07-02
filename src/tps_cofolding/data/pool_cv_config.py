"""Canonical FES collective-variable sets per training pool / MLIP backend.

Maps each supported ``mlip_backend`` to the CV pair used for reference MD FES
estimation and (by default) FKC-OPES or TPS-OPES bias during ASBS collection.
"""

from __future__ import annotations

import logging
from typing import Literal

logger = logging.getLogger(__name__)

PoolName = Literal["gb99dms", "mdd", "torchmd_amber"]

POOL_FES_CVS: dict[PoolName, tuple[str, ...]] = {
    "gb99dms": ("rg", "rmsd"),
    "mdd": ("ligand_rmsd", "ligand_contacts"),
    "torchmd_amber": ("rg", "rmsd"),
}

_MLIP_BACKEND_TO_POOL: dict[str, PoolName] = {
    "gb99dms": "gb99dms",
    "gb99dms_cuda": "gb99dms",
    "torchmd_amber_gb": "torchmd_amber",
    "amber_gb_cuda": "mdd",
    "amoeba_openmm_implicit": "torchmd_amber",
}


def pool_name_for_backend(mlip_backend: str) -> PoolName | None:
    """Return the canonical pool name for *mlip_backend*, or ``None`` if unknown."""
    key = str(mlip_backend).strip().lower()
    return _MLIP_BACKEND_TO_POOL.get(key)


def fes_cv_names_for_backend(mlip_backend: str) -> tuple[str, ...]:
    """Return canonical FES CV names for the given MLIP backend."""
    pool = pool_name_for_backend(mlip_backend)
    if pool is None:
        raise ValueError(
            f"no canonical FES CV mapping for mlip_backend={mlip_backend!r}; "
            f"known backends: {sorted(_MLIP_BACKEND_TO_POOL)}"
        )
    return POOL_FES_CVS[pool]


def fes_cv_names_for_pool(pool: str) -> tuple[str, ...]:
    """Return canonical FES CV names for a pool slug (``gb99dms``, ``mdd``, ...)."""
    key = str(pool).strip().lower()
    if key not in POOL_FES_CVS:
        raise ValueError(
            f"unknown pool {pool!r}; expected one of {sorted(POOL_FES_CVS)}"
        )
    return POOL_FES_CVS[key]  # type: ignore[return-value]


def validate_fkc_differentiable(cv_names: tuple[str, ...] | list[str]) -> None:
    """Raise if any CV name is incompatible with FKC steering (needs ``nabla_x V``)."""
    from tps_cofolding.backends.boltz.cv_factory import cv_names_require_differentiable_for_fkc

    bad = cv_names_require_differentiable_for_fkc(list(cv_names))
    if bad:
        raise ValueError(f"CV(s) not FKC-differentiable: {bad}")


def cv_names_require_topo_for_eval(cv_names: tuple[str, ...] | list[str]) -> bool:
    """Whether sampler-eval CV computation needs a Boltz ``topo_npz``."""
    from tps_cofolding.backends.boltz.cv_factory import cv_names_require_topo_npz

    return cv_names_require_topo_npz(list(cv_names))


def cv_names_match_fes(
    configured: tuple[str, ...] | list[str],
    *,
    mlip_backend: str,
) -> bool:
    """Return True when *configured* matches the canonical FES CV set for *mlip_backend*."""
    canonical = fes_cv_names_for_backend(mlip_backend)
    norm = tuple(str(x).strip().lower() for x in configured)
    return norm == canonical


def reference_cv_cache_dir_for_backend(mlip_backend: str) -> str | None:
    """Default reference CV cache directory for online W1 metrics, if any."""
    pool = pool_name_for_backend(mlip_backend)
    if pool == "gb99dms":
        return "cache/gb99dms_ref_cvs"
    if pool == "mdd":
        return "cache/mdd_ref_cvs"
    return None


def warn_if_opes_bias_cv_mismatch(
    *,
    mlip_backend: str,
    bias_cv: tuple[str, ...] | list[str] | None,
) -> None:
    """Log a warning when ``opes.bias_cv`` diverges from the pool FES CV set."""
    if not bias_cv:
        return
    try:
        canonical = fes_cv_names_for_backend(mlip_backend)
    except ValueError:
        logger.warning(
            "Cannot validate opes.bias_cv against FES registry: unknown mlip_backend=%r",
            mlip_backend,
        )
        return
    configured = tuple(str(x).strip().lower() for x in bias_cv)
    if configured != canonical:
        logger.warning(
            "opes.bias_cv %s does not match canonical FES CVs %s for mlip_backend=%r. "
            "OPES bias and FES evaluation may describe different landscapes.",
            list(configured),
            list(canonical),
            mlip_backend,
        )


def resolve_sampler_eval_cv_names(
    *,
    opes_cv_names: tuple[str, ...] | None,
    mlip_backend: str | None,
) -> tuple[str, ...] | None:
    """Resolve CV names for ASBS sampler W1 metrics.

    Priority: explicit ``opes_cv_names`` (from ``opes.bias_cv``), then pool registry
    default from ``mlip_backend``.  Returns ``None`` when neither is available.
    """
    if opes_cv_names:
        normalized = tuple(
            name for x in opes_cv_names if (name := str(x).strip().lower())
        )
        if normalized:
            return normalized
    if mlip_backend:
        try:
            return fes_cv_names_for_backend(mlip_backend)
        except ValueError:
            return None
    return None

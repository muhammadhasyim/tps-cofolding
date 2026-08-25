"""Process-wide convenience environment defaults for genai-tps.

These are *workflow conveniences* that previously had to be exported in bash
before running anything (e.g. ``export PYTORCH_CUDA_ALLOC_CONF=...``). They are
applied with :func:`os.environ.setdefault`, so an explicit user/SLURM export
always wins and nothing is ever overridden.

Campaign YAML may call :func:`apply_campaign_cuda_alloc_conf` before
:func:`configure_runtime_defaults` to opt out of ``expandable_segments`` on runs
where that allocator mode is unstable (see ``adjoint_sde.pytorch_cuda_alloc_conf``
or ``adjoint_sde.disable_expandable_cuda_segments``).

Deliberately NOT set here (these are deployment/hardware-specific and belong to
the launcher or the underlying package, per the project convention):

- OpenMM threading/platform (``OPENMM_CPU_THREADS``, ``OPENMM_DEFAULT_PLATFORM``)
- OpenMM plugin/library paths (handled by ``simulation.openmm.runtime_bootstrap``)
- Data roots (``BOLTZ_CACHE``, ``PLINDER_DATA_ROOT_DIR``, ``PROTENIX_DATA_ROOT_DIR``, ``SCRATCH``)
- ``BOLTZ_ALL_ATOM`` (driven by campaign config via ``config.boltz_all_atom``)
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_CUDA_ALLOC_ENV_KEYS = ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")
_DEFAULT_NON_EXPANDABLE_ALLOC = "max_split_size_mb:512"

# (env var, default value). Only safe, deployment-agnostic conveniences.
_CONVENIENCE_DEFAULTS: tuple[tuple[str, str], ...] = (
    # Reduce CUDA caching-allocator fragmentation / realloc churn on long runs.
    # Numerically inert. Skipped when campaign YAML sets an explicit alloc conf.
    ("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"),
    # Allow torch.load of trusted local checkpoints (MACE/Boltz/e3nn) without
    # PyTorch 2.6+ weights_only=True breakage. Our own loads already pass
    # weights_only=False explicitly; this covers third-party loads too.
    ("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1"),
)


def _cuda_alloc_conf_already_set() -> bool:
    return any(key in os.environ for key in _CUDA_ALLOC_ENV_KEYS)


def apply_campaign_cuda_alloc_conf(sde_cfg: Mapping[str, Any]) -> str | None:
    """Apply ``adjoint_sde`` CUDA allocator settings before runtime defaults.

    Returns the conf string applied, or ``None`` when shell/env already set the
    allocator or no campaign override is requested.
    """
    if _cuda_alloc_conf_already_set():
        return None

    if bool(sde_cfg.get("disable_expandable_cuda_segments", False)):
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = _DEFAULT_NON_EXPANDABLE_ALLOC
        logger.info(
            "Campaign disabled expandable CUDA segments; "
            "PYTORCH_CUDA_ALLOC_CONF=%s",
            _DEFAULT_NON_EXPANDABLE_ALLOC,
        )
        return _DEFAULT_NON_EXPANDABLE_ALLOC

    conf = sde_cfg.get("pytorch_cuda_alloc_conf")
    if conf is not None and str(conf).strip():
        value = str(conf).strip()
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = value
        logger.info("Campaign PYTORCH_CUDA_ALLOC_CONF=%s", value)
        return value

    return None


def _persistent_compile_cache_defaults() -> tuple[tuple[str, str], ...]:
    """Repo-local inductor/triton caches so ``torch.compile`` is paid once."""
    from tps_cofolding.paths import repo_root

    cache_root = Path(os.environ.get("TPS_COFOLDING_CACHE_ROOT", repo_root() / ".cache"))
    inductor = cache_root / "torchinductor"
    triton = cache_root / "triton"
    inductor.mkdir(parents=True, exist_ok=True)
    triton.mkdir(parents=True, exist_ok=True)
    return (
        ("TORCHINDUCTOR_CACHE_DIR", str(inductor)),
        ("TRITON_CACHE_DIR", str(triton)),
    )


def configure_runtime_defaults() -> dict[str, str]:
    """Apply convenience env defaults via ``setdefault`` (never overrides).

    Idempotent and safe to call multiple times. Returns the mapping of
    variables this call actually set (i.e. those not already present), which is
    useful for debug logging and tests.
    """
    applied: dict[str, str] = {}
    defaults = _CONVENIENCE_DEFAULTS + _persistent_compile_cache_defaults()
    for name, default in defaults:
        if name == "PYTORCH_CUDA_ALLOC_CONF" and _cuda_alloc_conf_already_set():
            continue
        if name not in os.environ:
            os.environ[name] = default
            applied[name] = default
    if applied:
        logger.debug(
            "Applied runtime env defaults (override by exporting them yourself): %s",
            ", ".join(f"{k}={v}" for k, v in applied.items()),
        )
    return applied


__all__ = [
    "apply_campaign_cuda_alloc_conf",
    "configure_runtime_defaults",
]

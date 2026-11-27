"""Process settings of a run: environment defaults set before the model loads.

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
- Data roots (``BOLTZ_CACHE``, ``PLINDER_DATA_ROOT_DIR``, ``PROTENIX_DATA_ROOT_DIR``)
- Compile caches (``TORCHINDUCTOR_CACHE_DIR``, ``TRITON_CACHE_DIR``): torch's own defaults unless exported
- ``BOLTZ_ALL_ATOM`` (driven by campaign config via ``config.boltz_all_atom``)
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

_CUDA_ALLOC_ENV_KEYS = ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")

# (env var, default value). Only safe, deployment-agnostic conveniences.
_CONVENIENCE_DEFAULTS: tuple[tuple[str, str], ...] = (
    # Reduce CUDA caching-allocator fragmentation / realloc churn on long runs.
    # Numerically inert. Skipped when campaign YAML sets an explicit alloc conf.
    ("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"),
    # Boltz and Lightning load the Boltz-2 checkpoint (weights and pickled hyper-parameters) with torch.load
    # without naming weights_only; PyTorch 2.6+ would refuse it. This default covers those third-party loads of
    # the weights the user installed. Every torch.load of this package passes weights_only=True itself, which
    # the variable does not override.
    ("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1"),
)


def _cuda_alloc_conf_already_set() -> bool:
    return any(key in os.environ for key in _CUDA_ALLOC_ENV_KEYS)


def configure_runtime_defaults() -> dict[str, str]:
    """Apply convenience env defaults via ``setdefault`` (never overrides).

    Idempotent and safe to call multiple times. Returns the mapping of
    variables this call actually set (i.e. those not already present), which is
    useful for debug logging and tests.
    """
    applied: dict[str, str] = {}
    for name, default in _CONVENIENCE_DEFAULTS:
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
    "configure_runtime_defaults",
]

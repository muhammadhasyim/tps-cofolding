"""Boltz-2 backend utilities (structure sampling core, snapshots).

Use :mod:`tps_cofolding.evaluation.tps` (``BoltzHeunKernel``, ``run_tps``, ``run_tps_fes``)
for architecture-agnostic Heun-TPS FES evaluation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__all__ = [
    "BoltzSamplerCore",
    "BoltzSnapshot",
    "TrajFrame",
    "boltz_snapshot_descriptor",
]


def __getattr__(name: str) -> Any:
    if name == "BoltzSamplerCore":
        from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore

        return BoltzSamplerCore
    if name == "BoltzSnapshot":
        from tps_cofolding.backends.boltz.snapshot import BoltzSnapshot

        return BoltzSnapshot
    if name == "TrajFrame":
        from tps_cofolding.backends.boltz.snapshot import TrajFrame

        return TrajFrame
    if name == "boltz_snapshot_descriptor":
        from tps_cofolding.backends.boltz.snapshot import boltz_snapshot_descriptor

        return boltz_snapshot_descriptor
    if name in ("BoltzForwardEngine", "run_tps_gpu"):
        raise ImportError(
            f"{name!r} has been removed. "
            "Use tps_cofolding.evaluation.tps for model FES sampling."
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if TYPE_CHECKING:
    from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore
    from tps_cofolding.backends.boltz.snapshot import BoltzSnapshot, TrajFrame, boltz_snapshot_descriptor

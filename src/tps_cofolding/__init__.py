"""genai-tps: GPU-native path sampling for generative-model trajectories.

Use :mod:`tps_cofolding.evaluation.tps` (``BoltzHeunKernel``, ``run_tps``, ``run_tps_fes``)
for architecture-agnostic Heun-TPS FES evaluation along collective variables.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__all__ = [
    "BoltzSamplerCore",
    "BoltzSnapshot",
    "Model",
    "System",
    "TPSIntegrator",
    "TorchOPESBias",
    "TorchOPESPotential",
    "TrajFrame",
    "WallPotential",
    "boltz_snapshot_descriptor",
    "models",
    "run_tps_gpu",
    "sampling",
]

_API_EXPORTS = {
    "Model",
    "System",
    "TPSIntegrator",
    "TorchOPESPotential",
    "WallPotential",
    "Potential",
    "Topology",
}


def __getattr__(name: str) -> Any:
    if name == "Topology":
        from tps_cofolding.api.topology import Topology

        return Topology
    if name in _API_EXPORTS:
        from tps_cofolding import api as _api

        return getattr(_api, name)
    if name in (
        "BoltzSamplerCore",
        "BoltzSnapshot",
        "TrajFrame",
        "boltz_snapshot_descriptor",
    ):
        from tps_cofolding.backends import boltz as _boltz_backend

        return getattr(_boltz_backend, name)
    if name in ("BoltzForwardEngine", "run_tps_gpu", "training"):
        raise ImportError(
            f"{name!r} is not available on main. "
            "Use tps_cofolding.evaluation.tps for model FES sampling."
        )
    if name == "TorchOPESBias":
        from tps_cofolding.core.sampling.opes import TorchOPESBias

        return TorchOPESBias
    if name == "sampling":
        import tps_cofolding.core.sampling as sampling

        return sampling
    if name == "models":
        import tps_cofolding.models as models

        return models
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if TYPE_CHECKING:
    from tps_cofolding.api import (
        Model,
        System,
        TPSIntegrator,
        TorchOPESPotential,
        WallPotential,
    )
    from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore
    from tps_cofolding.backends.boltz.snapshot import BoltzSnapshot, TrajFrame, boltz_snapshot_descriptor
    from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias

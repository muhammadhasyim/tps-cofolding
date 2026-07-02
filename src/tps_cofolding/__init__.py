"""genai-tps: GPU-native path sampling for generative-model trajectories.

AM-SDE TPS (active):
- ``AMSDEForwardEngine`` — pure-torch AM-SDE path generation engine
- ``TorchOPESBias`` — GPU OPES bias (PLUMED-identical)
- ``run_tps_am_sde`` — AM-SDE TPS loop entry point

Boltz-2 EDM TPS (removed):
  BoltzForwardEngine and run_tps_gpu have been removed.
  Use tps_cofolding.evaluation.tps (BoltzHeunKernel, run_tps, run_tps_fes) for
  architecture-agnostic Heun-TPS evaluation, or tps_cofolding.training.am_sde_tps
  with AMSDEForwardEngine for training rollouts.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__all__ = [
    "BoltzSamplerCore",
    "BoltzSnapshot",
    "TrajFrame",
    "TorchOPESBias",
    "boltz_snapshot_descriptor",
    "models",
    "run_tps_gpu",
    "sampling",
    "training",
]


def __getattr__(name: str) -> Any:
    if name in (
        "BoltzSamplerCore",
        "BoltzSnapshot",
        "TrajFrame",
        "boltz_snapshot_descriptor",
    ):
        from tps_cofolding.backends import boltz as _boltz_backend

        return getattr(_boltz_backend, name)
    if name in ("BoltzForwardEngine", "run_tps_gpu"):
        raise ImportError(
            f"{name!r} has been removed. The Boltz-2 EDM TPS driver is deprecated. "
            "Use tps_cofolding.evaluation.tps (BoltzHeunKernel, run_tps, run_tps_fes) "
            "for evaluation, or tps_cofolding.training.am_sde_tps.run_tps_am_sde with "
            "tps_cofolding.training.am_sde_engine.AMSDEForwardEngine for training rollouts."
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
    if name == "training":
        import tps_cofolding.training as training

        return training
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if TYPE_CHECKING:
    from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore
    from tps_cofolding.backends.boltz.snapshot import BoltzSnapshot, TrajFrame, boltz_snapshot_descriptor
    from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias

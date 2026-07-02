"""Bias potentials for enhanced sampling (OPES GPU-native, harmonic umbrella)."""

from __future__ import annotations

from typing import Protocol, Union, runtime_checkable

import torch

# CV value type for GPU-native bias: 1-D or N-D tensor.
CVValue = Union[float, torch.Tensor]


@runtime_checkable
class EnhancedSamplingBias(Protocol):
    """Protocol for enhanced sampling bias objects used in the TPS loop."""

    def compute_acceptance_factor(self, cv_old: CVValue, cv_new: CVValue) -> torch.Tensor:
        ...

    def update(self, cv_committed: CVValue, mc_step: int) -> None:
        """Advance the bias by one kMC/proposal-move tick.

        Called on *every* proposal move (accepted or rejected) with the
        chain's committed CV -- the new state if accepted, else the held old
        state. This is what lets a PLUMED-backed engine's internal
        step/PACE counter track proposal-move (kMC) time rather than
        accepted-move count.
        """
        ...


from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias  # noqa: E402
from tps_cofolding.physics.bias.umbrella import HarmonicUmbrellaBias  # noqa: E402

__all__ = [
    "BiasConfig",
    "CVValue",
    "EnhancedSamplingBias",
    "HarmonicUmbrellaBias",
    "PARAMETERIZED_CV_TYPES",
    "PlumedBias",
    "PlumedMDSession",
    "TorchOPESBias",
    "build_bias",
    "build_bias_from_config",
    "build_cv",
    "build_multi_cv",
    "cv_names",
    "make_gpu_cv_fn_from_specs",
    "spec_name",
]


def __getattr__(name: str):  # PEP 562 lazy import
    # PlumedBias/PlumedMDSession pull in the optional `plumed` package; keep
    # that import lazy so `tps_cofolding.physics.bias` stays importable
    # without the 'plumed' extra installed (torch-only fallback still works).
    if name == "PlumedBias":
        from tps_cofolding.physics.bias.plumed_bias import PlumedBias

        return PlumedBias
    if name == "PlumedMDSession":
        from tps_cofolding.physics.bias.plumed_md import PlumedMDSession

        return PlumedMDSession
    if name in (
        "BiasConfig",
        "bias_config_from_campaign",
        "build_bias",
        "build_bias_from_config",
        "load_bias_from_campaign_yaml",
        "resolve_bias_config_from_campaign",
    ):
        from tps_cofolding.physics.bias import factory

        return getattr(factory, name)
    if name in (
        "PARAMETERIZED_CV_TYPES",
        "build_cv",
        "build_multi_cv",
        "cv_names",
        "make_gpu_cv_fn_from_specs",
        "spec_name",
    ):
        from tps_cofolding.physics.bias import cv_registry

        return getattr(cv_registry, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

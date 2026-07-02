"""Configuration dataclass for the AMOEBA + OpenMM implicit-solvent energy teacher.

Kept in a small module with no heavy imports so it can be referenced from
:class:`~tps_cofolding.physics.energy_teacher_factory.EnergyTeacherBuildConfig` without
pulling in OpenMM at import time.
"""

from __future__ import annotations

from dataclasses import dataclass

# Canonical platform name -> normalised spelling accepted by OpenMM.
# ``Platform.getPlatformByName`` is case-sensitive, so users passing "cuda" or
# "Cpu" would get a cryptic OpenMM error without this normalisation step.
_PLATFORM_ALIASES: dict[str, str] = {
    "cuda": "CUDA",
    "opencl": "OpenCL",
    "cpu": "CPU",
    "reference": "Reference",
}


@dataclass(frozen=True)
class AmoebaOpenMMConfig:
    """Hyperparameters for :class:`~tps_cofolding.physics.openmm.amoeba_implicit_teacher.AmoebaImplicitOpenMMTeacher`.

    Parameters
    ----------
    platform
        OpenMM platform name: ``"CUDA"``, ``"OpenCL"``, ``"CPU"``, or
        ``"Reference"``.  Case-insensitive; normalised in ``__post_init__``.
        ``"CUDA"`` is strongly recommended for wall-clock performance.
    openmm_device_index
        CUDA/OpenCL device ordinal (``None`` uses the default/first device).
    max_minimize_steps
        If > 0, run this many L-BFGS steps before energy evaluation (helps
        relax strained H positions placed by ``Modeller.addHydrogens``).
        0 means a pure single-point at the raw Boltz + H-placement geometry.
    polar_epsilon
        Mutual-induction convergence threshold for AMOEBA polarization (passed
        as ``polarizationErrors`` to the OpenMM force).  Tighter values slow
        evaluation; the default 1e-5 kJ/mol is suitable for scoring.
    constraints_h_bonds
        When True, apply ``openmm.app.HBonds`` bond constraints (allows larger
        timesteps in future MD; for single-point evaluation the constraint
        application adds no cost and keeps the system consistent).
    per_call_timeout_s
        SIGALRM wall-clock timeout per single-point evaluation.  When exceeded,
        an exception is raised (no sentinel fallback).
    max_consecutive_failures
        Unused — retained for backward-compatible deserialization of old YAML
        configs.  Evaluation failures now propagate immediately.
    use_cuda_bridge
        When True with ``platform="CUDA"``, expose a torch-native
        ``compute_force_only_torch`` path that uses ``openmm_cuda_bridge`` to
        exchange positions/forces with OpenMM device buffers.
    force_group_mask
        OpenMM force-group bit mask passed to the bridge force evaluation.
    h_placement_device
        Device for the GPU-accelerated H-placement kernel (see
        :mod:`~tps_cofolding.physics.openmm.h_placement`).  ``"cpu"`` is safe
        everywhere; set to ``"cuda"`` (or ``"cuda:0"``) when Boltz and AMOEBA
        share the same GPU so the heavy-atom tensor never leaves the GPU until
        ``context.setPositions`` needs it.
    """

    platform: str = "CUDA"
    openmm_device_index: int | None = None
    max_minimize_steps: int = 0
    polar_epsilon: float = 1.0e-5
    constraints_h_bonds: bool = True
    per_call_timeout_s: float = 120.0
    max_consecutive_failures: int = 3
    use_cuda_bridge: bool = False
    force_group_mask: int = 0xFFFFFFFF
    h_placement_device: str = "cpu"
    all_atom_mode: bool = False

    def __post_init__(self) -> None:
        normalised = _PLATFORM_ALIASES.get(self.platform.strip().lower())
        if normalised is None:
            valid = sorted(set(_PLATFORM_ALIASES.values()))
            raise ValueError(
                f"AmoebaOpenMMConfig: invalid platform {self.platform!r}. "
                f"Valid values (case-insensitive): {valid}."
            )
        # frozen=True forbids regular assignment; use object.__setattr__ to
        # normalise the value once during construction.
        object.__setattr__(self, "platform", normalised)
        if self.use_cuda_bridge and normalised != "CUDA":
            raise ValueError("AmoebaOpenMMConfig: use_cuda_bridge=True requires platform='CUDA'.")

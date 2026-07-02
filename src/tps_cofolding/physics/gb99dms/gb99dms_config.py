"""Configuration for the GB99dms implicit-solvent protein teacher.

GB99dms bundles a modified a99SB-disp protein force field with a trained
GBNeck2 implicit-solvent model into a single OpenMM XML file.  The protein
and solvent parameters were trained jointly and should be used together.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parents[5]
_DEFAULT_FF_XML = str(_REPO_ROOT / "third_party" / "GB99dms" / "GB99dms.xml")


@dataclass(frozen=True)
class GB99dmsGBConfig:
    """Options for GB99dms protein + GBNeck2 implicit solvent scoring.

    Parameters
    ----------
    ff_xml
        Path to ``GB99dms.xml``.  Defaults to the bundled copy in
        ``third_party/GB99dms/GB99dms.xml`` (a git submodule).
    gb_model
        GB model label (always ``"GBNeck2"`` for GB99dms).
    implicit_solvent_kappa_per_nm
        Debye screening parameter κ in 1/nm.  GB99dms was trained with
        κ = 0.7 nm⁻¹ (~100 mM salt at 300 K).  Zero disables salt.
    interior_dielectric, solvent_dielectric
        Dielectric constants for the GB continuum model.
    ligand_ff
        GAFF version for small-molecule parameterization.
    ligand_ff_cache
        Optional JSON path for :class:`GAFFTemplateGenerator` on-disk cache.
    cuda_device_index
        CUDA device ordinal.  ``None`` auto-detects from the training device.
    constraints_h_bonds
        Apply ``openmm.app.HBonds`` bond-length constraints.
    platform
        OpenMM platform name (``"CUDA"``, ``"CPU"``, etc.).
    force_group_mask
        Bit-mask selecting which OpenMM force groups the bridge evaluates.
    use_cuda_bridge
        Enable ``openmm_cuda_bridge`` for GPU-resident force evaluation.
    per_call_timeout_s
        SIGALRM wall-clock budget per host-path OpenMM call.  0 disables.
    all_atom_mode
        Accept interleaved H+heavy Boltz all-atom coords as input.
        Always ``True`` in practice because ``boltz_all_atom: true`` is
        required by the runner.
    """

    ff_xml: str = _DEFAULT_FF_XML
    gb_model: str = "GBNeck2"
    implicit_solvent_kappa_per_nm: float = 0.7
    interior_dielectric: float = 1.0
    solvent_dielectric: float = 78.5
    sa_method: str = "ACE"
    ligand_ff: str = "gaff-2.11"
    ligand_ff_cache: str | None = None
    cuda_device_index: int | None = None
    constraints_h_bonds: bool = True
    platform: str = "CUDA"
    force_group_mask: int = 0xFFFFFFFF
    use_cuda_bridge: bool = False
    all_atom_mode: bool = True
    use_replicated_bridge: bool = False
    replicated_spatial_offset_angstrom: float = 200.0
    per_call_timeout_s: float = 120.0
    max_consecutive_failures: int = 3
    max_minimize_steps: int = 0

    def __post_init__(self) -> None:
        if self.interior_dielectric <= 0 or self.solvent_dielectric <= 0:
            raise ValueError("dielectric constants must be positive")
        if self.implicit_solvent_kappa_per_nm < 0:
            raise ValueError("implicit_solvent_kappa_per_nm must be >= 0")
        if self.platform.upper() != "CUDA" and self.use_cuda_bridge:
            raise ValueError("use_cuda_bridge=True requires platform='CUDA'")
        if self.per_call_timeout_s < 0:
            raise ValueError("per_call_timeout_s must be >= 0")
        if self.max_consecutive_failures < 1:
            raise ValueError("max_consecutive_failures must be >= 1")
        if self.replicated_spatial_offset_angstrom <= 0:
            raise ValueError("replicated_spatial_offset_angstrom must be positive")
        if self.use_replicated_bridge and not self.use_cuda_bridge:
            raise ValueError("use_replicated_bridge=True requires use_cuda_bridge=True")
        if self.gb_model not in ("GBNeck2", "GBn2"):
            raise ValueError(f"gb_model must be 'GBNeck2', got {self.gb_model!r}")
        object.__setattr__(self, "platform", self.platform.upper())
"""Configuration for the OpenMM-CUDA AMBER+GB teacher."""

from __future__ import annotations

from dataclasses import dataclass


_FF_ALIASES: dict[str, str] = {
    "ff14sb": "ff14SB",
    "amber14": "ff14SB",
    "ff19sb": "ff19SB",
    "ff99sbildn": "ff99SBildn",
    "ff99sb-ildn": "ff99SBildn",
    "ff99SB-ILDN": "ff99SBildn",
    "ff96": "ff96",
    "amber96": "ff96",
}

_GB_ALIASES: dict[str, str] = {
    "obc1": "OBC1",
    "igb2": "OBC1",
    "igb=2": "OBC1",
    "obc2": "OBC2",
    "igb5": "OBC2",
    "igb=5": "OBC2",
    "gbneck2": "GBNeck2",
    "gbn2": "GBNeck2",
    "igb8": "GBNeck2",
    "igb=8": "GBNeck2",
}


@dataclass(frozen=True)
class AmberGBConfig:
    """Options for AMBER protein + GAFF ligand + GB implicit solvent scoring.

    Parameters
    ----------
    ff_name
        AMBER protein force field.  Aliases: ``"amber14"`` → ``"ff14SB"``.
    gb_model
        Implicit-solvent GB model.  Aliases: ``"igb=8"`` → ``"GBNeck2"``.
    ligand_ff
        GAFF version for small-molecule parameterization.
    ligand_ff_cache
        Optional JSON path for :class:`GAFFTemplateGenerator` on-disk cache.
        After the first successful AM1-BCC parameterization, subsequent runs
        skip ``sqm`` for the same SMILES.
    interior_dielectric
        Solute dielectric constant (default 1.0 = vacuum interior).
    solvent_dielectric
        Solvent dielectric constant (default 78.5 = water).
    implicit_solvent_kappa_per_nm
        Debye screening parameter κ in 1/nm (OpenMM ``implicitSolventKappa``).
        Zero means no salt; positive values enable ionic-strength correction in
        the GB polar self/pair terms.
    sa_method
        Surface-area term for GB solvation.
    cuda_device_index
        CUDA device ordinal (``None`` uses the default/first device).
    constraints_h_bonds
        Apply ``HBonds`` constraints during system creation.
    platform
        OpenMM platform name (normalised to upper-case).
    force_group_mask
        OpenMM force-group bit mask for the CUDA bridge.
    use_cuda_bridge
        Enable the GPU-resident ``CudaBridge`` force path.
    all_atom_mode
        Accept interleaved H+heavy Boltz all-atom coords as input.
    per_call_timeout_s
        SIGALRM wall-clock budget per host-path OpenMM call.  0 disables.
        When exceeded, an exception is raised.
    max_consecutive_failures
        Unused — retained for backward-compatible deserialization.  Scoring
        failures now propagate immediately.
    max_minimize_steps
        If > 0, run L-BFGS steps after context build (mirrors Amoeba; default
        off because AMBER GB does not need this for single-point scoring).
    """

    ff_name: str = "ff14SB"
    gb_model: str = "OBC2"
    ligand_ff: str = "gaff-2.11"
    ligand_ff_cache: str | None = None
    interior_dielectric: float = 1.0
    solvent_dielectric: float = 78.5
    implicit_solvent_kappa_per_nm: float = 0.0
    sa_method: str = "ACE"
    cuda_device_index: int | None = None
    constraints_h_bonds: bool = True
    platform: str = "CUDA"
    force_group_mask: int = 0xFFFFFFFF
    use_cuda_bridge: bool = False
    all_atom_mode: bool = False
    # Replicated super-system bridge: one OpenMM launch per nonbond/gb term for
    # fixed batch size B>1 (see replicated_system.py).  Defaults off for A/B.
    use_replicated_bridge: bool = False
    replicated_spatial_offset_angstrom: float = 200.0
    per_call_timeout_s: float = 120.0
    max_consecutive_failures: int = 3
    max_minimize_steps: int = 0

    def __post_init__(self) -> None:
        ff = _FF_ALIASES.get(self.ff_name.lower(), self.ff_name)
        if ff not in {"ff14SB", "ff19SB", "ff99SBildn", "ff96"}:
            raise ValueError(
                f"ff_name must be 'ff14SB', 'ff19SB', 'ff99SBildn', or 'ff96', "
                f"got {self.ff_name!r}"
            )
        gb = _GB_ALIASES.get(self.gb_model.lower(), self.gb_model)
        if gb not in {"OBC1", "OBC2", "GBNeck2"}:
            raise ValueError(
                f"gb_model must be 'OBC1', 'OBC2', or 'GBNeck2', got {self.gb_model!r}"
            )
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
        object.__setattr__(self, "ff_name", ff)
        object.__setattr__(self, "gb_model", gb)
        object.__setattr__(self, "platform", self.platform.upper())

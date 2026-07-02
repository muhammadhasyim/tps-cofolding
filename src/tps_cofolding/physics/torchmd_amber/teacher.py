"""Drop-in EnergyTeacher using pure-torch AMBER+OBC2 (runtime: no OpenMM)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from tps_cofolding.physics.amber.amber_config import AmberGBConfig
from tps_cofolding.physics.torchmd_amber.forcefield import TorchAmberGBForceField
from tps_cofolding.physics.torchmd_amber.param_baker import (
    bake_torch_amber_gb_params,
    bake_torch_amber_gb_params_from_system,
)
from tps_cofolding.physics.torchmd_amber.params import TorchAmberGBParams

logger = logging.getLogger(__name__)


class TorchAmberGBTeacher:
    """Pure-PyTorch AMBER ff14SB + OBC2 GB teacher (OpenMM only at bake time)."""

    def __init__(
        self,
        params: TorchAmberGBParams,
        *,
        config: AmberGBConfig | None = None,
        parity_dtype: torch.dtype = torch.float64,
        training_dtype: torch.dtype = torch.float32,
        tile_size: int = 256,
    ) -> None:
        self._params = params
        self._config = config or AmberGBConfig(all_atom_mode=True)
        self._parity_dtype = parity_dtype
        self._training_dtype = training_dtype
        self._tile_size = tile_size
        self._aa_topo: Any | None = None
        self._n_boltz_all = params.n_boltz
        self._setup_reference_coords_np: np.ndarray | None = None
        self._forcefield_parity: TorchAmberGBForceField | None = None
        self._forcefield_train: TorchAmberGBForceField | None = None
        self._phantom_h_validated: bool = False
        self._allow_phantom_h: bool = False

    @classmethod
    def from_bake(
        cls,
        topo_npz: Path | str,
        mol_dir: Path | str | Sequence[Path | str] | None,
        config: AmberGBConfig,
        atom_keys: Sequence[tuple[str, int, str]],
        reference_coords_angstrom: np.ndarray | None = None,
        *,
        all_atom_topology: Any | None = None,
        artifact_path: Path | str | None = None,
        device: torch.device | str = "cpu",
    ) -> TorchAmberGBTeacher:
        """Bake parameters via OpenMM once, optionally persist, return teacher."""
        if artifact_path is not None and Path(artifact_path).is_file():
            params = TorchAmberGBParams.load(artifact_path, device=device)
        else:
            params = bake_torch_amber_gb_params(
                topo_npz,
                mol_dir,
                config,
                atom_keys,
                reference_coords_angstrom=reference_coords_angstrom,
                all_atom_topology=all_atom_topology,
                device=device,
            )
            if artifact_path is not None:
                params.save(artifact_path)
        return cls(params, config=config)

    @classmethod
    def from_artifact(
        cls,
        artifact_path: Path | str,
        *,
        config: AmberGBConfig | None = None,
        device: torch.device | str = "cpu",
    ) -> TorchAmberGBTeacher:
        """Load pre-baked parameters (zero OpenMM)."""
        params = TorchAmberGBParams.load(artifact_path, device=device)
        return cls(params, config=config)

    def set_all_atom_topology(self, aa_topo: Any) -> None:
        """Inject Boltz all-atom topology (atom keys must match bake map)."""
        self._aa_topo = aa_topo
        self._n_boltz_all = len(aa_topo.atom_keys)
        self._phantom_h_validated = False

    def set_allow_phantom_hydrogens(self, allow: bool) -> None:
        """Opt in to runtime use when bake contains phantom inventory H slots."""
        self._allow_phantom_h = bool(allow)

    def _validate_phantom_hydrogens_once(self) -> None:
        if self._phantom_h_validated or self._allow_phantom_h:
            self._phantom_h_validated = True
            return
        from tps_cofolding.physics.torchmd_amber.phantom_h_audit import (
            validate_no_phantom_hydrogens,
        )

        atom_keys = None
        residue_names = None
        if self._aa_topo is not None:
            atom_keys = self._aa_topo.atom_keys
            residue_names = getattr(self._aa_topo, "residue_names", None)
        validate_no_phantom_hydrogens(
            self._params,
            atom_keys,
            target_name=str(getattr(self._aa_topo, "target_name", "") or ""),
            residue_names=residue_names,
        )
        self._phantom_h_validated = True

    def set_setup_reference_coords(self, coords_angstrom: np.ndarray) -> None:
        """Optional native reference (unused at runtime; kept for API parity)."""
        self._setup_reference_coords_np = np.asarray(coords_angstrom, dtype=np.float64)

    def _ensure_forcefield(
        self,
        device: torch.device,
        *,
        training: bool,
    ) -> TorchAmberGBForceField:
        dtype = self._training_dtype if training else self._parity_dtype
        if training:
            if self._forcefield_train is None or self._forcefield_train.params.device != device:
                p = self._params.to(device, dtype=dtype)
                self._forcefield_train = TorchAmberGBForceField(
                    p, dtype=dtype, tile_size=self._tile_size
                )
            return self._forcefield_train
        if self._forcefield_parity is None or self._forcefield_parity.params.device != device:
            p = self._params.to(device, dtype=dtype)
            self._forcefield_parity = TorchAmberGBForceField(
                p, dtype=dtype, tile_size=self._tile_size
            )
        return self._forcefield_parity

    def compute(
        self,
        positions_angstrom: np.ndarray,
        atomic_numbers: np.ndarray,
        *,
        total_charge: int | None = None,
        total_spin: int | None = None,
    ) -> tuple[float, np.ndarray, dict[str, Any]]:
        del total_charge, total_spin, atomic_numbers
        self._validate_phantom_hydrogens_once()
        x = torch.as_tensor(
            positions_angstrom[: self._n_boltz_all],
            dtype=self._parity_dtype,
        ).unsqueeze(0)
        ff = self._ensure_forcefield(torch.device("cpu"), training=False)
        n_pad = max(self._n_boltz_all, x.shape[1])
        if x.shape[1] < n_pad:
            pad = torch.zeros(1, n_pad - x.shape[1], 3, dtype=x.dtype)
            x = torch.cat([x, pad], dim=1)
        x = x.detach().requires_grad_(True)
        terms = ff.energy_terms(x)
        grad = torch.autograd.grad(terms["total"].sum(), x, retain_graph=False)[0]
        forces = (-grad)[0, : self._n_boltz_all].detach().numpy()
        energy = float(terms["total"][0].item())
        info = {k: float(v[0].item()) for k, v in terms.items() if k != "total"}
        info["backend"] = "torchmd_amber_gb"
        return energy, forces, info

    def compute_force_only(
        self,
        positions_angstrom: np.ndarray,
        atomic_numbers: np.ndarray,
        *,
        total_charge: int | None = None,
        total_spin: int | None = None,
    ) -> np.ndarray:
        _, forces, _ = self.compute(
            positions_angstrom,
            atomic_numbers,
            total_charge=total_charge,
            total_spin=total_spin,
        )
        return forces

    def compute_force_only_torch(
        self,
        x0_hat: torch.Tensor,
        atomic_numbers: np.ndarray | torch.Tensor | None = None,
        *,
        total_charge: int | None = None,
        total_spin: int | None = None,
        device: torch.device | None = None,
        training: bool = True,
    ) -> torch.Tensor:
        """Batched forces ``(B, N, 3)`` on ``device`` (GPU-saturated path)."""
        del atomic_numbers, total_charge, total_spin
        if x0_hat.ndim != 3 or x0_hat.shape[-1] != 3:
            raise ValueError(f"x0_hat must have shape (B, N, 3), got {tuple(x0_hat.shape)}")
        target = torch.device(device) if device is not None else x0_hat.device
        if x0_hat.device != target:
            x0_hat = x0_hat.to(target)
        ff = self._ensure_forcefield(target, training=training)
        x = x0_hat.to(dtype=ff.dtype)
        return ff.total_forces(x)

    def compute_energy_only_torch(
        self,
        x0_hat: torch.Tensor,
        *,
        device: torch.device | None = None,
        training: bool = True,
    ) -> torch.Tensor:
        """Batched scalar energies ``(B,)`` eV on ``device``."""
        target = torch.device(device) if device is not None else x0_hat.device
        if x0_hat.device != target:
            x0_hat = x0_hat.to(target)
        ff = self._ensure_forcefield(target, training=training)
        return ff.total_energy(x0_hat.to(dtype=ff.dtype))

    def compute_force_terms_torch(
        self,
        x0_hat: torch.Tensor,
        *,
        device: torch.device | None = None,
        training: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Per-term batched forces for physics_repr adapters."""
        target = torch.device(device) if device is not None else x0_hat.device
        if x0_hat.device != target:
            x0_hat = x0_hat.to(target)
        ff = self._ensure_forcefield(target, training=training)
        return ff.force_terms(x0_hat.to(dtype=ff.dtype))

    @property
    def static_atom_params(self) -> dict[str, torch.Tensor]:
        """Per-atom charges/sigmas for downstream representation builders."""
        nb = self._params.nonbonded
        return {
            "charge_e": nb.charge_e.detach().cpu(),
            "sigma_nm": nb.sigma_nm.detach().cpu(),
            "epsilon_kj": nb.epsilon_kj.detach().cpu(),
        }


def assert_no_openmm_import() -> None:
    """Runtime guard: scoring modules must not import OpenMM."""
    import sys

    blocked = [k for k in sys.modules if k == "openmm" or k.startswith("openmm.")]
    if blocked:
        raise RuntimeError(f"OpenMM imported at runtime: {blocked[:5]}")


__all__ = ["TorchAmberGBTeacher", "assert_no_openmm_import", "bake_torch_amber_gb_params_from_system"]

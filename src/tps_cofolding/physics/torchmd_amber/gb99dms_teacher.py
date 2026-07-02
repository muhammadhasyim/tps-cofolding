"""Drop-in EnergyTeacher using pure-torch GB99dms (runtime: no OpenMM)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from tps_cofolding.physics.gb99dms.gb99dms_config import GB99dmsGBConfig
from tps_cofolding.physics.torchmd_amber.gb99dms_forcefield import TorchGB99dmsForceField
from tps_cofolding.physics.torchmd_amber.gb99dms_param_baker import bake_torch_gb99dms_params
from tps_cofolding.physics.torchmd_amber.gb99dms_params import TorchGB99dmsParams

logger = logging.getLogger(__name__)


class TorchGB99dmsTeacher:
    """Pure-PyTorch GB99dms (a99SB-disp + GBNeck2) teacher (OpenMM only at bake time)."""

    def __init__(
        self,
        params: TorchGB99dmsParams,
        *,
        config: GB99dmsGBConfig | None = None,
        parity_dtype: torch.dtype = torch.float64,
        training_dtype: torch.dtype = torch.float32,
        tile_size: int = 256,
    ) -> None:
        self._params = params
        self._config = config or GB99dmsGBConfig(all_atom_mode=True)
        self._parity_dtype = parity_dtype
        self._training_dtype = training_dtype
        self._tile_size = tile_size
        self._aa_topo: Any | None = None
        self._n_boltz_all = params.n_boltz
        self._setup_reference_coords_np: np.ndarray | None = None
        self._forcefield_parity: TorchGB99dmsForceField | None = None
        self._forcefield_train: TorchGB99dmsForceField | None = None

    @classmethod
    def from_bake(
        cls,
        topo_npz: Path | str,
        mol_dir: Path | str | Sequence[Path | str] | None,
        config: GB99dmsGBConfig,
        atom_keys: Sequence[tuple[str, int, str]],
        reference_coords_angstrom: np.ndarray | None = None,
        *,
        artifact_path: Path | str | None = None,
        device: torch.device | str = "cpu",
    ) -> TorchGB99dmsTeacher:
        """Bake parameters via OpenMM once, optionally persist, return teacher."""
        if artifact_path is not None and Path(artifact_path).is_file():
            params = TorchGB99dmsParams.load(artifact_path, device=device)
        else:
            params = bake_torch_gb99dms_params(
                topo_npz,
                mol_dir,
                config,
                atom_keys,
                reference_coords_angstrom=reference_coords_angstrom,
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
        config: GB99dmsGBConfig | None = None,
        device: torch.device | str = "cpu",
    ) -> TorchGB99dmsTeacher:
        """Load pre-baked parameters (zero OpenMM)."""
        params = TorchGB99dmsParams.load(artifact_path, device=device)
        return cls(params, config=config)

    def set_all_atom_topology(self, aa_topo: Any) -> None:
        """Inject Boltz all-atom topology (atom keys must match bake map)."""
        self._aa_topo = aa_topo
        self._n_boltz_all = len(aa_topo.atom_keys)

    def set_setup_reference_coords(self, coords_angstrom: np.ndarray) -> None:
        """Optional native reference (unused at runtime; kept for API parity)."""
        self._setup_reference_coords_np = np.asarray(coords_angstrom, dtype=np.float64)

    def _ensure_forcefield(
        self,
        device: torch.device,
        *,
        training: bool,
    ) -> TorchGB99dmsForceField:
        dtype = self._training_dtype if training else self._parity_dtype
        if training:
            if self._forcefield_train is None or self._forcefield_train.params.device != device:
                p = self._params.to(device, dtype=dtype)
                self._forcefield_train = TorchGB99dmsForceField(
                    p, dtype=dtype, tile_size=self._tile_size
                )
            return self._forcefield_train
        if self._forcefield_parity is None or self._forcefield_parity.params.device != device:
            p = self._params.to(device, dtype=dtype)
            self._forcefield_parity = TorchGB99dmsForceField(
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
        info["backend"] = "gb99dms"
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
        gb = self._params.gb_particles
        return {
            "charge_e": nb.charge_e.detach().cpu(),
            "sigma_nm": nb.sigma_nm.detach().cpu(),
            "epsilon_kj": nb.epsilon_kj.detach().cpu(),
            "gb_charge_e": gb.charge_e.detach().cpu(),
            "charge_scale": gb.charge_scale.detach().cpu(),
        }

    def teardown(self) -> None:
        """No-op for API parity with OpenMM teachers."""


__all__ = ["TorchGB99dmsTeacher"]

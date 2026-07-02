"""AMARO neural network potential for heavy-atom-only Boltzmann sampling."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from tps_cofolding.physics.forcefield.bead_types import AmaroBeadAssignment

logger = logging.getLogger(__name__)

KCAL_PER_MOL_TO_KJ_PER_MOL = 4.184
DEFAULT_AMARO_HF_REPO = "compsciencelab/AMARO"

__all__ = [
    "AmaroEnergyFunction",
    "build_amaro_energy_fn",
    "download_amaro_checkpoint",
    "load_amaro_model",
]


def download_amaro_checkpoint(
    *,
    cache_dir: Path | str | None = None,
    repo_id: str = DEFAULT_AMARO_HF_REPO,
) -> Path:
    """Download and cache the AMARO v1 checkpoint from Hugging Face."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "huggingface_hub is required for AMARO checkpoint download; "
            "pip install huggingface_hub"
        ) from exc

    root = Path(cache_dir) if cache_dir is not None else Path(".cache") / "amaro"
    root.mkdir(parents=True, exist_ok=True)
    for filename in ("amaro_v1.0.ckpt", "AMARO.ckpt", "amaro.ckpt", "model.ckpt"):
        try:
            path = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                local_dir=str(root),
            )
            return Path(path)
        except Exception:
            continue
    # Fallback: snapshot entire repo and pick first .ckpt
    from huggingface_hub import snapshot_download

    snap = Path(snapshot_download(repo_id=repo_id, local_dir=str(root / "snapshot")))
    ckpts = sorted(snap.rglob("*.ckpt"))
    if not ckpts:
        raise FileNotFoundError(f"No .ckpt found in HuggingFace repo {repo_id!r}")
    return ckpts[0]


def load_amaro_model(
    checkpoint: Path | str,
    *,
    device: torch.device | str = "cpu",
):
    """Load TensorNet AMARO model via torchmd-net."""
    try:
        from torchmdnet.models.model import load_model
    except ImportError as exc:
        raise ImportError(
            "torchmd-net is required for AMARO; install optional [amaro] extra"
        ) from exc

    model = load_model(
        str(checkpoint),
        derivative=True,
        static_shapes=True,
        check_errors=False,
    )
    model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


@dataclass
class AmaroEnergyFunction:
    """Score terminal heavy-atom frames with the AMARO NNP.

    Energies are returned in **kJ/mol** for compatibility with OPES ``kbt``.
    Absolute energies are uncalibrated (force-matched training); only
    ``U_new - U_old`` is meaningful within one MC run.
    """

    model: torch.nn.Module
    bead_assignment: AmaroBeadAssignment
    device: torch.device
    uncalibrated_absolute: bool = True

    def _prepare_batch(
        self,
        coords_ang: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Return flat ``z, pos, batch`` for torchmd-net and batch size ``B``."""
        if coords_ang.ndim == 2:
            coords_ang = coords_ang.unsqueeze(0)
        n_assign = int(self.bead_assignment.z.shape[0])
        if coords_ang.shape[-2] > n_assign:
            coords_ang = coords_ang[..., :n_assign, :]
        b, n, _ = coords_ang.shape
        heavy_np = self.bead_assignment.heavy_mask[:n]
        z_np = self.bead_assignment.z[:n][heavy_np]
        n_heavy = int(heavy_np.sum())
        mask = torch.tensor(heavy_np, device=coords_ang.device, dtype=torch.bool)
        z_base = torch.tensor(z_np, device=self.device, dtype=torch.long)
        pos_list: list[torch.Tensor] = []
        z_list: list[torch.Tensor] = []
        batch_list: list[torch.Tensor] = []
        for struct_idx in range(b):
            pos_i = coords_ang[struct_idx, mask, :].to(
                device=self.device,
                dtype=torch.float32,
            )
            pos_list.append(pos_i)
            z_list.append(z_base)
            batch_list.append(
                torch.full(
                    (n_heavy,),
                    struct_idx,
                    device=self.device,
                    dtype=torch.long,
                )
            )
        pos = torch.cat(pos_list, dim=0)
        z = torch.cat(z_list, dim=0)
        batch = torch.cat(batch_list, dim=0)
        return z, pos, batch, b

    def __call__(self, coords_ang: torch.Tensor) -> torch.Tensor:
        """Return per-structure energy ``(B,)`` in kJ/mol."""
        z, pos, batch, b = self._prepare_batch(coords_ang)
        energy_kcal, _forces = self.model(z, pos, batch)
        energy_kcal = energy_kcal.reshape(-1)
        if energy_kcal.numel() == 1 and b > 1:
            energy_kcal = energy_kcal.expand(b)
        elif energy_kcal.numel() > b:
            energy_kcal = energy_kcal[:b]
        return (
            energy_kcal.to(dtype=torch.float64).detach() * KCAL_PER_MOL_TO_KJ_PER_MOL
        )

    def energy_and_forces(
        self,
        coords_ang: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(energy_kJ_mol (B,), forces_kJ_mol_ang (total_heavy,3))``."""
        z, pos, batch, b = self._prepare_batch(coords_ang)
        energy_kcal, neg_dy = self.model(z, pos, batch)
        energy_kcal = energy_kcal.reshape(-1)
        if energy_kcal.numel() == 1 and b > 1:
            energy_kcal = energy_kcal.expand(b)
        elif energy_kcal.numel() > b:
            energy_kcal = energy_kcal[:b]
        energy_kj = energy_kcal.to(dtype=torch.float64).detach() * KCAL_PER_MOL_TO_KJ_PER_MOL
        forces_kj = (-neg_dy).to(dtype=torch.float64).detach() * KCAL_PER_MOL_TO_KJ_PER_MOL
        return energy_kj, forces_kj

    def energy_batch(self, coords_ang: torch.Tensor) -> torch.Tensor:
        return self.__call__(coords_ang)


def build_amaro_energy_fn(
    bead_assignment: AmaroBeadAssignment,
    *,
    checkpoint: Path | str | None = None,
    device: torch.device | str = "cpu",
    cache_dir: Path | str | None = None,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Build a callable ``energy_fn(terminal) -> (B,)`` kJ/mol energies."""
    ckpt = Path(checkpoint) if checkpoint is not None else download_amaro_checkpoint(cache_dir=cache_dir)
    dev = torch.device(device)
    model = load_amaro_model(ckpt, device=dev)
    scorer = AmaroEnergyFunction(model=model, bead_assignment=bead_assignment, device=dev)
    return scorer.energy_batch

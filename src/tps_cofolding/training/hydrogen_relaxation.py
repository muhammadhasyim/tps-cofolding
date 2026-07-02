"""Heavy-atom-frozen hydrogen relaxation for native all-atom X_1* caches."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

if TYPE_CHECKING:
    from tps_cofolding.io.all_atom_topology import AllAtomTopology
    from tps_cofolding.physics.torchmd_amber.forcefield import TorchAmberGBForceField

logger = logging.getLogger(__name__)

_DEFAULT_MIN_H_HEAVY_ANG = 0.9
_DEFAULT_MIN_HH_ANG = 0.8
_MAX_RELAX_STEPS = 80
_RELAX_LR = 0.05


def _build_bonded_pair_set(all_atom_topology: AllAtomTopology) -> set[tuple[int, int]]:
    bonded: set[tuple[int, int]] = set()
    parents = all_atom_topology.parent_heavy_index
    for idx in range(all_atom_topology.n_all):
        parent_i = int(parents[idx])
        if parent_i >= 0:
            bonded.add((min(idx, parent_i), max(idx, parent_i)))
    return bonded


def min_nonbonded_contact_angstrom(
    coords: np.ndarray,
    *,
    all_atom_topology: AllAtomTopology,
    h_indices: set[int] | None = None,
) -> tuple[float, tuple[int, int]]:
    """Return minimum non-bonded contact distance and the atom index pair."""
    bonded = _build_bonded_pair_set(all_atom_topology)
    if h_indices is None:
        h_indices = {
            i
            for i in range(all_atom_topology.n_all)
            if not bool(all_atom_topology.heavy_atom_mask[i])
        }
    n = coords.shape[0]
    min_dist = float("inf")
    worst = (0, 1)
    for ii in range(n):
        for jj in range(ii + 1, n):
            if (min(ii, jj), max(ii, jj)) in bonded:
                continue
            dist = float(np.linalg.norm(coords[ii] - coords[jj]))
            if dist < min_dist:
                min_dist = dist
                worst = (ii, jj)
    return min_dist, worst


def relax_hydrogens_frozen_heavy(
    x1: torch.Tensor,
    *,
    all_atom_topology: AllAtomTopology,
    forcefield: TorchAmberGBForceField,
    max_steps: int = _MAX_RELAX_STEPS,
    lr: float = _RELAX_LR,
    min_h_heavy_angstrom: float = _DEFAULT_MIN_H_HEAVY_ANG,
    min_hh_angstrom: float = _DEFAULT_MIN_HH_ANG,
) -> torch.Tensor:
    """Relax hydrogen coordinates with heavy atoms frozen under Amber+GB energy.

    Parameters
    ----------
    x1
        Coordinates ``(1, N_padded, 3)`` in Å. Only the first ``n_all`` slots
        are optimized; padded tail is unchanged.

    Returns
    -------
    torch.Tensor
        Relaxed coordinates with the same shape as *x1*.
    """
    n_all = all_atom_topology.n_all
    heavy_mask = all_atom_topology.heavy_atom_mask
    h_mask = ~heavy_mask[:n_all]

    x_work = x1.detach().clone().to(dtype=torch.float64)
    heavy_ref = x_work[0, :n_all].clone()
    h_mask_torch = torch.as_tensor(h_mask, device=x_work.device)
    h_opt = x_work[0, :n_all, :][h_mask_torch].clone().requires_grad_(True)

    ff = forcefield
    n_boltz = min(n_all, ff.params.n_boltz)

    def _assemble_full() -> torch.Tensor:
        x_full = x_work[0, :n_all, :].clone()
        x_full[h_mask_torch] = h_opt
        x_full[heavy_mask[:n_all]] = heavy_ref[heavy_mask[:n_all]]
        return x_full.unsqueeze(0)

    optimizer = torch.optim.LBFGS([h_opt], lr=0.5, max_iter=max_steps)

    def _closure() -> torch.Tensor:
        optimizer.zero_grad(set_to_none=True)
        x_batch = _assemble_full()
        energy = ff.total_energy(x_batch[:, :n_boltz, :])
        if not torch.isfinite(energy).all():
            return energy.sum() * 0.0
        energy.sum().backward()
        return energy.sum()

    try:
        optimizer.step(_closure)
    except RuntimeError:
        logger.warning("LBFGS hydrogen relaxation failed; keeping best-effort coords.")

    with torch.no_grad():
        x_out = x_work.clone()
        x_full = _assemble_full()[0]
        x_out[0, :n_all, :] = x_full

    coords_np = x_out[0, :n_all].detach().cpu().numpy()
    min_dist, worst = min_nonbonded_contact_angstrom(
        coords_np,
        all_atom_topology=all_atom_topology,
    )
    h_indices = {
        i
        for i in range(n_all)
        if not bool(all_atom_topology.heavy_atom_mask[i])
    }
    both_h = worst[0] in h_indices and worst[1] in h_indices
    threshold = min_hh_angstrom if both_h else min_h_heavy_angstrom
    if min_dist < threshold:
        keys = all_atom_topology.atom_keys
        ka = keys[worst[0]] if worst[0] < len(keys) else ("?", 0, "?")
        kb = keys[worst[1]] if worst[1] < len(keys) else ("?", 0, "?")
        raise ValueError(
            f"Hydrogen relaxation left non-bonded contact {min_dist:.3f} Å "
            f"below threshold {threshold:.3f} Å between {ka} and {kb}."
        )

    return x_out.to(dtype=x1.dtype, device=x1.device)


def maybe_load_torch_amber_forcefield(
    artifact_path: str | Any | None,
    *,
    device: torch.device | str = "cpu",
) -> TorchAmberGBForceField | None:
    """Load a parity TorchAmberGBForceField from a baked artifact, or None."""
    if artifact_path is None:
        return None
    from pathlib import Path

    path = Path(str(artifact_path))
    if not path.is_file():
        logger.warning("TorchAmber artifact missing for H relaxation: %s", path)
        return None
    from tps_cofolding.physics.torchmd_amber.forcefield import TorchAmberGBForceField
    from tps_cofolding.physics.torchmd_amber.params import TorchAmberGBParams

    params = TorchAmberGBParams.load(path, device=device)
    return TorchAmberGBForceField(params, dtype=torch.float64)


def finalize_native_all_atom_x1(
    x1: torch.Tensor,
    mask: torch.Tensor,
    *,
    all_atom_topology: AllAtomTopology,
    torch_amber_artifact: str | Any | None = None,
    target_name: str = "",
) -> torch.Tensor:
    """Apply optional heavy-frozen Amber+GB polish when an artifact is available.

    OpenMM forcefield-backed ``addHydrogens`` is the primary H placement path;
    this step is not required for H validity when the artifact is absent.
    """
    ff = maybe_load_torch_amber_forcefield(torch_amber_artifact, device="cpu")
    if ff is None:
        return x1
    logger.info(
        "Optional Amber+GB hydrogen polish on native X_1* [%s].",
        target_name or "target",
    )
    try:
        return relax_hydrogens_frozen_heavy(
            x1,
            all_atom_topology=all_atom_topology,
            forcefield=ff,
        )
    except ValueError as exc:
        logger.warning(
            "Optional hydrogen polish skipped for native X_1* [%s]: %s",
            target_name or "target",
            exc,
        )
        return x1


__all__ = [
    "finalize_native_all_atom_x1",
    "maybe_load_torch_amber_forcefield",
    "min_nonbonded_contact_angstrom",
    "relax_hydrogens_frozen_heavy",
]

"""TPS trajectory checkpoints and initial forward diffusion path (GPU-native, no OPS)."""

from __future__ import annotations

import shutil
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore

__all__ = [
    "checkpoint_to_init_traj",
    "initial_traj_tensor",
    "initial_trajectory",
    "load_tps_checkpoint_npz",
    "trajectory_checkpoint_callback",
    "write_tps_checkpoint_npz",
]

_npz_all_nonfinite_error_count = 0


def _validate_coords_array_for_npz(
    arr: np.ndarray,
    *,
    label: str,
    out_npz: Path,
    mc_step: int | None = None,
) -> bool:
    """Return True if ``arr`` should be written; else log and return False."""
    global _npz_all_nonfinite_error_count
    if not np.any(np.isfinite(arr)):
        _npz_all_nonfinite_error_count += 1
        n = _npz_all_nonfinite_error_count
        if n <= 3 or (mc_step is not None and mc_step % 500 == 0):
            print(
                f"[TPS] ERROR: {label} has no finite coordinates; refusing to write {out_npz}. "
                "Dynamics may have diverged (NaN), or GPU readback failed."
                + (f" (failure #{n})" if n > 1 else ""),
                file=sys.stderr,
                flush=True,
            )
        return False
    n_fin = int(np.isfinite(arr).sum())
    n_tot = int(arr.size)
    if n_fin < n_tot:
        print(
            f"[TPS] Warning: {label} is only {100.0 * n_fin / n_tot:.1f}% finite "
            f"({n_fin}/{n_tot} values).",
            file=sys.stderr,
            flush=True,
        )
    return True


def write_tps_checkpoint_npz(traj: torch.Tensor, out_npz: Path, *, mc_step: int) -> bool:
    """Serialize a GPU-native ``(L+1, B, M, 3)`` trajectory to compressed NPZ.

    Returns True if the file was written.
    """
    arr = traj[:, 0].detach().to("cpu", non_blocking=False).numpy().astype(np.float32)
    if not _validate_coords_array_for_npz(
        arr,
        label=f"trajectory checkpoint (mc_step={mc_step})",
        out_npz=out_npz,
        mc_step=mc_step,
    ):
        return False
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        coords=arr,
        frame_indices=np.arange(arr.shape[0], dtype=np.int32),
        mc_step=np.int64(mc_step),
    )
    return True


def load_tps_checkpoint_npz(path: Path) -> tuple[np.ndarray, int]:
    """Load trajectory coordinates and MC step from a TPS checkpoint NPZ.

    Returns
    -------
    coords : ndarray
        Shape ``(L+1, M, 3)`` float32.
    mc_step : int
        MC step index stored in the checkpoint (0 if absent).
    """
    with np.load(path) as data:
        coords = np.asarray(data["coords"], dtype=np.float32)
        mc_step = int(data["mc_step"]) if "mc_step" in data else 0
    return coords, mc_step


def checkpoint_to_init_traj(
    coords: np.ndarray,
    *,
    core: BoltzSamplerCore,
    device: torch.device,
    mc_step: int = 0,
) -> tuple[torch.Tensor, list[float], int]:
    """Build ``(init_traj, init_sigmas, mc_step)`` from saved NPZ coordinates."""
    if coords.ndim != 3 or coords.shape[-1] != 3:
        raise ValueError(
            f"Expected coords shape (L+1, M, 3), got {coords.shape}",
        )
    n_steps = int(coords.shape[0]) - 1
    if n_steps < 1:
        raise ValueError(f"Checkpoint must have at least 2 frames, got {coords.shape[0]}")
    _, init_sigmas = initial_traj_tensor(core, n_steps=n_steps)
    arr = torch.tensor(coords, dtype=torch.float32, device=device)
    init_traj = arr.unsqueeze(1)
    return init_traj, init_sigmas, int(mc_step)


def trajectory_checkpoint_callback(
    work_root: Path,
    *,
    bracket_tag: str = "[TPS]",
    verbose_log: bool = False,
) -> Callable[[int, torch.Tensor], None]:
    """Return a callback ``(mc_step, traj_tensor)`` that writes ``trajectory_checkpoints/*.npz``."""

    def cb(mc_step: int, traj: torch.Tensor) -> None:
        ck = work_root / "trajectory_checkpoints"
        ck.mkdir(parents=True, exist_ok=True)
        tagged = ck / f"tps_mc_step_{mc_step:08d}.npz"
        wrote_ckpt = write_tps_checkpoint_npz(traj, tagged, mc_step=mc_step)
        if wrote_ckpt:
            shutil.copyfile(tagged, ck / "latest.npz")
            lf = traj[-1, 0].detach().to("cpu", non_blocking=False).numpy().astype(np.float32)
            if np.any(np.isfinite(lf)):
                np.savez_compressed(
                    ck / "last_frame_only.npz",
                    coords=lf.reshape(1, *lf.shape),
                    mc_step=np.int64(mc_step),
                )
            if verbose_log:
                print(
                    f"{bracket_tag} trajectory checkpoint MC step {mc_step} -> {tagged.name} "
                    "(latest.npz updated)",
                    file=sys.stderr,
                    flush=True,
                )
            else:
                print(
                    f"{bracket_tag} checkpoint MC step {mc_step} -> {tagged.name}",
                    file=sys.stderr,
                    flush=True,
                )

    return cb


def initial_traj_tensor(
    core: BoltzSamplerCore,
    n_steps: int | None = None,
) -> tuple[torch.Tensor, list[float]]:
    """Generate an initial trajectory as a GPU tensor via forward diffusion steps.

    Returns ``(traj, sigmas)`` where ``traj`` is ``(L+1, B, M, 3)`` on the
    core device and ``sigmas`` is a list of floats.
    """
    n = n_steps if n_steps is not None else core.num_sampling_steps
    init_x = core.sample_initial_noise()
    traj_list = [init_x]
    sigmas: list[float] = []
    with torch.no_grad():
        x = init_x
        for step in range(n):
            x, _eps, _rr, _tr, meta = core.single_forward_step(x, step)
            traj_list.append(x)
            sigmas.append(float(meta["t_hat"]))
    return torch.stack(traj_list, dim=0), sigmas


# Backward-compat alias
initial_trajectory = initial_traj_tensor

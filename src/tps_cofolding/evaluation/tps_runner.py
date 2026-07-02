"""Generative-model TPS orchestration helpers (Boltz diffusion, GPU-native).

Checkpoint serialization (NPZ/json) and ``initial_traj_tensor`` for Boltz
denoising checkpoint utilities. No OpenPathSampling dependency.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore
from tps_cofolding.utils.random_seeds import seed_all


def atomic_write_json(path: Path, payload: dict) -> None:
    """Write JSON atomically (tmp + replace) for crash-safe incremental outputs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def write_tps_checkpoint_npz(traj: torch.Tensor, out_npz: Path, *, mc_step: int) -> bool:
    """Serialize a GPU-native ``(L+1, B, M, 3)`` trajectory to compressed NPZ."""
    arr = traj[:, 0].detach().cpu().numpy().astype(np.float32)
    if not np.any(np.isfinite(arr)):
        return False
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        coords=arr,
        frame_indices=np.arange(arr.shape[0], dtype=np.int32),
        mc_step=np.int64(mc_step),
    )
    return True


def trajectory_checkpoint_callback(work_root: Path) -> Callable[[int, torch.Tensor], None]:
    """Return callback ``(mc_step, traj_tensor)`` that writes ``trajectory_checkpoints/*.npz``."""

    def cb(mc_step: int, traj: torch.Tensor) -> None:
        ck = work_root / "trajectory_checkpoints"
        ck.mkdir(parents=True, exist_ok=True)
        tagged = ck / f"tps_mc_step_{mc_step:08d}.npz"
        wrote = write_tps_checkpoint_npz(traj, tagged, mc_step=mc_step)
        if wrote:
            latest = ck / "latest.npz"
            shutil.copyfile(tagged, latest)
            lf = traj[-1, 0].detach().cpu().numpy().astype(np.float32)
            if np.any(np.isfinite(lf)):
                last_only = ck / "last_frame_only.npz"
                np.savez_compressed(
                    last_only,
                    coords=lf.reshape(1, *lf.shape),
                    mc_step=np.int64(mc_step),
                )
            print(
                f"[TPS-OPES] checkpoint MC step {mc_step} -> {tagged.name}",
                file=sys.stderr,
                flush=True,
            )

    return cb


def opes_state_checkpoint_callback(
    bias: object,
    work_root: Path,
    every: int,
    bias_cv: str,
    bias_cv_names: list[str],
) -> Callable[[int, torch.Tensor], None]:
    """Periodic OPES state checkpoints for restart and analysis."""

    def cb(mc_step: int, _traj: torch.Tensor) -> None:
        if every <= 0 or mc_step % every != 0:
            return
        state_dir = work_root / "opes_states"
        state_dir.mkdir(parents=True, exist_ok=True)
        tagged = state_dir / f"opes_state_{mc_step:08d}.json"
        bias.save_state(tagged, bias_cv=bias_cv, bias_cv_names=bias_cv_names)
        latest = state_dir / "opes_state_latest.json"
        shutil.copyfile(tagged, latest)
        print(
            f"[TPS-OPES] OPES state checkpoint MC step {mc_step} "
            f"({bias.n_kernels} kernels, {bias.counter} depositions)",
            file=sys.stderr,
            flush=True,
        )

    return cb


def initial_traj_tensor(
    core: BoltzSamplerCore,
    n_steps: int | None = None,
) -> tuple[torch.Tensor, list[float]]:
    """Roll out one full diffusion trajectory from noise for TPS initialization.

    Returns ``(traj, sigmas)`` where ``traj`` is ``(L+1, B, M, 3)`` on device.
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


def generate_structures(
    core: BoltzSamplerCore,
    n_samples: int,
    device: torch.device,
    *,
    progress_every: int = 50,
    rollout_seed_base: int | None = None,
    epoch: int = 0,
) -> np.ndarray:
    """Sample ``n_samples`` terminal structures by running the full diffusion schedule.

    This is the non-TPS path: independent draws from the generative model without
    OpenPathSampling.

    Parameters
    ----------
    core
        Initialized sampler with schedule built via ``build_schedule``.
    n_samples
        Number of independent draws (fresh noise each time).
    device
        Torch device kept for API parity with callers (sampling uses ``core`` internal state).
    progress_every
        Print progress every this many samples (0 disables).
    rollout_seed_base
        If set, each sample uses ``torch.manual_seed(rollout_seed_base + epoch * 100_003 + i)``
        so pools differ by epoch and index. If ``None``, the global RNG advances without
        per-sample reseeding (stochastic rollouts).
    epoch
        Outer-round index when using ``rollout_seed_base`` for deterministic seeds.

    Returns
    -------
    ndarray
        Float array of shape ``(n_samples, N_atoms, 3)``.

    Raises
    ------
    ValueError
        If ``n_samples < 1``.
    """
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}")
    _ = device  # API parity with callers that pin CPU/GPU context
    # Keep terminal coords on device until all rollouts finish, then one GPU→CPU
    # copy + contiguous numpy (avoids per-sample .cpu().numpy() syncs).
    stacked_gpu: list[torch.Tensor] = []
    for i in range(n_samples):
        if rollout_seed_base is not None:
            seed_all(int(rollout_seed_base) + int(epoch) * 100_003 + int(i))
        x = core.sample_initial_noise()
        for step in range(core.num_sampling_steps):
            x, _eps, _rr, _tr, _meta = core.single_forward_step(x, step)
        stacked_gpu.append(x[0].detach().contiguous())
        if progress_every and (i + 1) % progress_every == 0:
            print(f"  Generated {i + 1}/{n_samples}", flush=True)
    batched = torch.stack(stacked_gpu, dim=0)
    return batched.float().cpu().numpy()


# Back-compat aliases matching historical script-private names
_write_tps_checkpoint_npz = write_tps_checkpoint_npz
_trajectory_checkpoint_callback = trajectory_checkpoint_callback
_opes_state_checkpoint_callback = opes_state_checkpoint_callback
_initial_trajectory = initial_trajectory

"""Langevin MD driver for AMARO brute-force sampling."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ase import units
from ase.md.langevin import Langevin

from tps_cofolding.physics.amaro_md.ase_calculator import AmaroCalculator
from tps_cofolding.physics.amaro_md.topology import AlanineDipeptideNoh
from tps_cofolding.physics.forcefield.amaro import (
    AmaroEnergyFunction,
    download_amaro_checkpoint,
    load_amaro_model,
)

logger = logging.getLogger(__name__)

__all__ = ["AmaroMdConfig", "run_amaro_langevin_md"]


@dataclass(frozen=True)
class AmaroMdConfig:
    """Brute-force Langevin settings for AMARO MD."""

    temperature_k: float = 300.0
    friction: float = 0.01
    dt_fs: float = 1.0
    frame_stride_fs: float = 50.0
    n_frames: int = 200_000
    seed: int = 20260716
    equilibration_steps: int = 5_000
    checkpoint_every_frames: int = 10_000
    device: str = "cuda:0"
    amaro_checkpoint: Path | None = None
    amaro_cache_dir: Path | None = None


def _save_frames_h5(
    out_h5: Path,
    *,
    coords_nm: np.ndarray,
    topology_pdb: Path,
    time_ps: np.ndarray,
) -> None:
    import mdtraj

    top = mdtraj.load_pdb(str(topology_pdb)).topology
    heavy_idx = [a.index for a in top.atoms if a.element.symbol not in {"H", "D"}]
    top_noh = top.subset(heavy_idx)
    traj = mdtraj.Trajectory(
        xyz=np.asarray(coords_nm, dtype=np.float32),
        topology=top_noh,
        time=np.asarray(time_ps, dtype=np.float32),
    )
    out_h5.parent.mkdir(parents=True, exist_ok=True)
    traj.save_hdf5(str(out_h5))


def _compute_ramachandran(
    coords_nm: np.ndarray,
    topology_pdb: Path,
) -> tuple[np.ndarray, np.ndarray]:
    import mdtraj

    top = mdtraj.load_pdb(str(topology_pdb)).topology
    heavy_idx = [a.index for a in top.atoms if a.element.symbol not in {"H", "D"}]
    top_noh = top.subset(heavy_idx)
    traj = mdtraj.Trajectory(
        xyz=np.asarray(coords_nm, dtype=np.float32),
        topology=top_noh,
    )
    phi = mdtraj.compute_phi(traj)[1].reshape(-1)
    psi = mdtraj.compute_psi(traj)[1].reshape(-1)
    return phi.astype(np.float64), psi.astype(np.float64)


def _build_scorer(
    bundle: AlanineDipeptideNoh,
    *,
    device: torch.device,
    checkpoint: Path | None,
    cache_dir: Path | None,
) -> AmaroEnergyFunction:
    ckpt = checkpoint or download_amaro_checkpoint(cache_dir=cache_dir)
    model = load_amaro_model(ckpt, device=device)
    return AmaroEnergyFunction(
        model=model,
        bead_assignment=bundle.bead_assignment,
        device=device,
    )


def run_amaro_langevin_md(
    bundle: AlanineDipeptideNoh,
    output_dir: Path | str,
    *,
    config: AmaroMdConfig | None = None,
) -> dict[str, Any]:
    """Run AMARO Langevin MD and write an mdtraj-compatible HDF5 trajectory."""
    cfg = config or AmaroMdConfig()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if cfg.dt_fs <= 0 or cfg.frame_stride_fs <= 0:
        raise ValueError("dt_fs and frame_stride_fs must be positive")
    if cfg.n_frames <= 0:
        raise ValueError("n_frames must be positive")

    save_every = int(round(cfg.frame_stride_fs / cfg.dt_fs))
    if not np.isclose(save_every * cfg.dt_fs, cfg.frame_stride_fs, rtol=0.0, atol=1e-9):
        raise ValueError(
            f"frame_stride_fs={cfg.frame_stride_fs} must be an integer multiple of dt_fs={cfg.dt_fs}",
        )

    device = torch.device(cfg.device)
    scorer = _build_scorer(
        bundle,
        device=device,
        checkpoint=cfg.amaro_checkpoint,
        cache_dir=cfg.amaro_cache_dir,
    )
    atoms = bundle.atoms.copy()
    atoms.calc = AmaroCalculator(scorer)

    rng = np.random.default_rng(cfg.seed)
    atoms.set_velocities(
        rng.normal(
            scale=np.sqrt(cfg.temperature_k * units.kB / atoms.get_masses()[:, None]),
            size=(len(atoms), 3),
        ),
    )

    timestep = cfg.dt_fs * units.fs
    dyn = Langevin(
        atoms,
        timestep=timestep,
        temperature_K=cfg.temperature_k,
        friction=cfg.friction,
        rng=rng,
        fixcm=False,
    )

    total_steps = int(cfg.n_frames) * save_every
    production_start_step = int(cfg.equilibration_steps)
    coords_nm: list[np.ndarray] = []
    time_ps: list[float] = []
    step = 0
    frames_saved = 0
    t0 = time.perf_counter()
    last_progress_log = t0

    def _maybe_save_frame() -> None:
        nonlocal frames_saved, last_progress_log
        coords_nm.append(atoms.get_positions() * 0.1)  # Å -> nm
        time_ps.append((step - production_start_step) * cfg.dt_fs * 0.001)  # fs -> ps
        frames_saved += 1
        now = time.perf_counter()
        log_every = max(1, min(100, int(cfg.checkpoint_every_frames)))
        if (
            frames_saved == 1
            or frames_saved % log_every == 0
            or frames_saved >= int(cfg.n_frames)
            or now - last_progress_log >= 60.0
        ):
            elapsed = now - t0
            prod_frames = max(frames_saved - 1, 0)
            rate = prod_frames / max(elapsed, 1e-6)
            remaining = max(int(cfg.n_frames) - frames_saved, 0)
            eta_s = remaining / rate if rate > 0 else float("inf")
            logger.info(
                "progress: frame %d / %d (step=%d, elapsed=%.1fs, %.2f frames/s, eta=%.1fh)",
                frames_saved,
                cfg.n_frames,
                step,
                elapsed,
                rate,
                eta_s / 3600.0 if np.isfinite(eta_s) else float("inf"),
            )
            last_progress_log = now

    logger.info(
        "AMARO MD: n_frames=%d save_every=%d dt_fs=%.3f total_steps=%d device=%s",
        cfg.n_frames,
        save_every,
        cfg.dt_fs,
        total_steps,
        device,
    )

    for _ in range(int(cfg.equilibration_steps)):
        dyn.run(1)
        step += 1

    _maybe_save_frame()

    while frames_saved < int(cfg.n_frames):
        n_chunk = min(save_every, (int(cfg.n_frames) - frames_saved) * save_every)
        dyn.run(n_chunk)
        step += n_chunk
        _maybe_save_frame()
        if frames_saved >= int(cfg.n_frames):
            break

    xyz = np.stack(coords_nm, axis=0)
    times = np.asarray(time_ps, dtype=np.float64)
    traj_h5 = out / "trajectory.h5"
    _save_frames_h5(
        traj_h5,
        coords_nm=xyz,
        topology_pdb=bundle.source_pdb,
        time_ps=times,
    )

    phi, psi = _compute_ramachandran(xyz, bundle.source_pdb)
    np.save(out / "phi_rad.npy", phi)
    np.save(out / "psi_rad.npy", psi)

    meta: dict[str, Any] = {
        "engine": "amaro_ase_langevin",
        "source_pdb": str(bundle.source_pdb),
        "n_atoms_heavy": int(len(atoms)),
        "n_frames": int(frames_saved),
        "total_steps": int(step),
        "production_time_ps": float(times[-1] - times[0]) if times.size > 1 else 0.0,
        "wall_time_s": float(time.perf_counter() - t0),
        "trajectory_h5": str(traj_h5),
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
    }
    (out / "run_metadata.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    logger.info("AMARO MD complete -> %s (%d frames)", out, frames_saved)
    return meta

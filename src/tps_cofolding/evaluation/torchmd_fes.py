"""Free energy landscape estimation from TorchMD reference MD trajectories."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tps_cofolding.data.torchmd_catalog import (
    TorchmdTarget,
    find_target,
    resolve_repo_path,
)
from tps_cofolding.evaluation import gb99dms_fes as _base
from tps_cofolding.evaluation.fes_smoothing import FesMethod

CvName = _base.CvName
TargetCvSamples = _base.TargetCvSamples
TargetFesResult = _base.TargetFesResult

_KBT_300K_KJ_MOL = _base._KBT_300K_KJ_MOL

__all__ = [
    "TargetCvSamples",
    "TargetFesResult",
    "boltz_yaml_for_target",
    "collect_target_cvs",
    "compute_rg_ca",
    "compute_rmsd_ca",
    "estimate_target_fes",
    "find_target",
    "load_native_coords_angstrom",
    "load_reference_fes_npz",
    "load_trajectory",
    "plot_model_vs_reference_fes",
    "plot_model_vs_reference_fes_gpr",
    "resolve_repo_path",
    "target_fes_result_from_npz",
    "save_fes_artifacts",
]

compute_rg_ca = _base.compute_rg_ca
compute_rmsd_ca = _base.compute_rmsd_ca
load_trajectory = _base.load_trajectory
load_reference_fes_npz = _base.load_reference_fes_npz
target_fes_result_from_npz = _base.target_fes_result_from_npz
save_fes_artifacts = _base.save_fes_artifacts
plot_model_vs_reference_fes = _base.plot_model_vs_reference_fes
plot_model_vs_reference_fes_gpr = _base.plot_model_vs_reference_fes_gpr


def collect_target_cvs(
    target: TorchmdTarget,
    *,
    repo_root: Path | str | None = None,
    stride: int = 1,
    max_frames_per_traj: int | None = None,
) -> TargetCvSamples:
    """Pool Cα Rg and RMSD samples across all trajectories for one TorchMD target."""
    return _base.collect_target_cvs(
        target,  # type: ignore[arg-type]
        repo_root=repo_root,
        stride=stride,
        max_frames_per_traj=max_frames_per_traj,
    )


def estimate_target_fes(
    target: TorchmdTarget,
    *,
    repo_root: Path | str | None = None,
    output_dir: Path | str | None = None,
    stride: int = 10,
    max_frames_per_traj: int | None = None,
    n_bins: int = 50,
    kbt: float = _KBT_300K_KJ_MOL,
    cv_x: CvName = "rg",
    cv_y: CvName = "rmsd",
    methods: tuple[FesMethod, ...] | list[FesMethod] = ("histogram", "kde", "gpr"),
    bw_method: str | float = "scott",
    kde_2d_bw_scale: float = _base.DEFAULT_KDE_2D_BW_SCALE,
    kde_density_floor: float = _base.DEFAULT_KDE_DENSITY_FLOOR,
    gpr_std_mask_kbt: float = _base.DEFAULT_GPR_STD_MASK_KBT,
) -> TargetFesResult:
    """Estimate 1-D marginals and a 2-D FES for one TorchMD target."""
    return _base.estimate_target_fes(
        target,  # type: ignore[arg-type]
        repo_root=repo_root,
        output_dir=output_dir,
        stride=stride,
        max_frames_per_traj=max_frames_per_traj,
        n_bins=n_bins,
        kbt=kbt,
        cv_x=cv_x,
        cv_y=cv_y,
        methods=methods,
        bw_method=bw_method,
        kde_2d_bw_scale=kde_2d_bw_scale,
        kde_density_floor=kde_density_floor,
        gpr_std_mask_kbt=gpr_std_mask_kbt,
    )


def boltz_yaml_for_target(
    target_name: str,
    *,
    repo_root: Path | str | None = None,
) -> Path:
    """Resolve Boltz YAML path for a TorchMD catalog target name."""
    target = find_target(target_name, repo_root=repo_root)
    root = Path(repo_root) if repo_root is not None else None
    return resolve_repo_path(target.yaml_path, root=root)


def load_native_coords_angstrom(
    target_name: str,
    *,
    cache_dir: str | Path = "cache/bm_targets/torchmd_all_atom",
    repo_root: Path | str | None = None,
) -> np.ndarray:
    """Load native ``X_1*`` coordinates (Å) from BM target cache ``{name}_native_x1.npz``."""
    from tps_cofolding.paths import repo_root as default_root
    from tps_cofolding.training.bm_target_pdb import load_x1_cache
    from tps_cofolding.training.bm_target_pool import resolve_bm_target_cache_path

    root = Path(repo_root) if repo_root is not None else default_root()
    cache_path = resolve_bm_target_cache_path(root / cache_dir, target_name)
    if not cache_path.is_file():
        raise FileNotFoundError(cache_path)
    x1, _, _, _ = load_x1_cache(cache_path)
    x1_np = x1.detach().cpu().numpy()
    if x1_np.ndim == 3:
        x1_np = x1_np[0]
    return np.asarray(x1_np, dtype=np.float64)

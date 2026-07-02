"""Free energy landscape estimation from GB99dms MD trajectories.

Loads trajectories indexed by ``gb99dms_catalog``, computes Cα collective
variables (radius of gyration, RMSD to the starting structure), and estimates
1-D / 2-D FES via weighted histograms.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np

from tps_cofolding.data.gb99dms_catalog import Gb99dmsTarget, TrajectoryRef, build_catalog
from tps_cofolding.evaluation.fes_smoothing import (
    DEFAULT_GPR_STD_MASK_KBT,
    DEFAULT_KDE_2D_BW_SCALE,
    DEFAULT_KDE_DENSITY_FLOOR,
    FesMethod,
    MultiMethodFesBundle,
    compute_multimethod_fes,
    plot_fes_comparison,
    save_multimethod_npz_fields,
)

CvName = Literal["rg", "rmsd"]

__all__ = [
    "TargetCvSamples",
    "TargetFesResult",
    "boltz_yaml_for_target",
    "collect_model_cv_samples",
    "collect_target_cvs",
    "compute_rg_ca",
    "compute_rmsd_ca",
    "estimate_fes_from_cv_arrays",
    "estimate_model_fes_from_coords",
    "estimate_target_fes",
    "load_native_coords_angstrom",
    "load_reference_fes_npz",
    "load_trajectory",
    "plot_model_vs_reference_fes",
    "plot_model_vs_reference_fes_gpr",
    "resolve_repo_path",
    "target_fes_result_from_npz",
    "save_fes_artifacts",
    "save_model_fes_artifacts",
]

_REPO_ROOT = __import__("tps_cofolding.paths", fromlist=["repo_root"]).repo_root()
_KBT_300K_KJ_MOL = 8.314462618e-3 * 300.0  # kJ/mol at 300 K
_CA_SELECT = "name CA"


@dataclasses.dataclass(frozen=True)
class TargetCvSamples:
    """Pooled CV time series for one GB99dms target."""

    target_name: str
    rg: np.ndarray
    rmsd: np.ndarray
    n_frames: int
    n_trajectories: int


@dataclasses.dataclass(frozen=True)
class TargetFesResult:
    """Estimated FES artifacts for one target."""

    target_name: str
    cv_x: CvName
    cv_y: CvName
    x_centres: np.ndarray
    y_centres: np.ndarray
    fes_2d: np.ndarray
    fes_x: np.ndarray
    fes_y: np.ndarray
    kbt: float
    n_frames: int
    fes_2d_kde: np.ndarray | None = None
    fes_x_kde: np.ndarray | None = None
    fes_y_kde: np.ndarray | None = None
    fes_2d_gpr: np.ndarray | None = None
    fes_x_gpr: np.ndarray | None = None
    fes_y_gpr: np.ndarray | None = None
    fes_2d_gpr_std: np.ndarray | None = None
    fes_x_gpr_std: np.ndarray | None = None
    fes_y_gpr_std: np.ndarray | None = None
    methods: tuple[FesMethod, ...] = ("histogram", "kde", "gpr")


def resolve_repo_path(path: str | Path, *, repo_root: Path | str | None = None) -> Path:
    """Resolve a repo-relative path to an absolute filesystem path."""
    root = Path(repo_root) if repo_root is not None else _REPO_ROOT
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return (root / candidate).resolve()


def load_trajectory(
    ref: TrajectoryRef,
    *,
    repo_root: Path | str | None = None,
    stride: int = 1,
    max_frames: int | None = None,
):
    """Load one trajectory referenced by the GB99dms catalog."""
    import mdtraj as md

    if stride < 1:
        raise ValueError("stride must be >= 1")
    traj_path = resolve_repo_path(ref.path, repo_root=repo_root)
    if not traj_path.is_file():
        raise FileNotFoundError(traj_path)

    top_path = resolve_repo_path(ref.topology, repo_root=repo_root) if ref.topology else None
    if top_path is not None and not top_path.is_file():
        raise FileNotFoundError(top_path)

    suffix = traj_path.suffix.lower()
    if suffix == ".dcd":
        if top_path is None:
            raise ValueError(f"DCD trajectory requires topology: {traj_path}")
        traj = md.load(str(traj_path), top=str(top_path), stride=stride)
    elif suffix == ".xtc":
        if top_path is None:
            raise ValueError(f"XTC trajectory requires topology: {traj_path}")
        traj = md.load(str(traj_path), top=str(top_path), stride=stride)
    else:
        raise ValueError(f"Unsupported trajectory format: {traj_path}")

    if max_frames is not None and traj.n_frames > max_frames:
        traj = traj[:max_frames]
    return traj


def compute_rg_ca(traj) -> np.ndarray:
    """Cα radius of gyration in nm for each frame."""
    import mdtraj as md

    ca_idx = traj.topology.select(_CA_SELECT)
    if ca_idx.size == 0:
        raise ValueError("trajectory has no Cα atoms")
    ca_traj = traj.atom_slice(ca_idx)
    return md.compute_rg(ca_traj)


def compute_rmsd_ca(
    traj,
    *,
    reference_frame: int = 0,
    reference_ca_traj=None,
) -> np.ndarray:
    """Cα RMSD in nm after optimal superposition.

    When ``reference_ca_traj`` is provided (single-frame CA trajectory from the
    global reference structure), all frames are superposed to it and RMSD is
    measured against that reference. Otherwise RMSD is to ``reference_frame`` of
    ``traj`` itself.
    """
    import mdtraj as md

    ca_idx = traj.topology.select(_CA_SELECT)
    if ca_idx.size == 0:
        raise ValueError("trajectory has no Cα atoms")
    ca_traj = traj.atom_slice(ca_idx)
    if reference_ca_traj is not None:
        ca_traj.superpose(reference_ca_traj, frame=0)
        return md.rmsd(ca_traj, reference_ca_traj, 0)
    ca_traj.superpose(ca_traj, frame=reference_frame)
    return md.rmsd(ca_traj, ca_traj, reference_frame)


def collect_target_cvs(
    target: Gb99dmsTarget,
    *,
    repo_root: Path | str | None = None,
    stride: int = 1,
    max_frames_per_traj: int | None = None,
) -> TargetCvSamples:
    """Pool Cα Rg and RMSD samples across all trajectories for one target.

    RMSD uses a single global reference: frame 0 of the first trajectory.
    """
    if not target.trajectories:
        raise ValueError(f"target {target.name!r} has no trajectories")

    rg_parts: list[np.ndarray] = []
    rmsd_parts: list[np.ndarray] = []
    reference_ca_traj = None
    for i, ref in enumerate(target.trajectories):
        traj = load_trajectory(
            ref,
            repo_root=repo_root,
            stride=stride,
            max_frames=max_frames_per_traj,
        )
        if i == 0:
            import mdtraj as md

            ca_idx = traj.topology.select(_CA_SELECT)
            if ca_idx.size == 0:
                raise ValueError("trajectory has no Cα atoms")
            reference_ca_traj = traj.atom_slice(ca_idx)[0:1]
        rg_parts.append(compute_rg_ca(traj))
        rmsd_parts.append(
            compute_rmsd_ca(traj, reference_ca_traj=reference_ca_traj)
        )

    rg = np.concatenate(rg_parts)
    rmsd = np.concatenate(rmsd_parts)
    return TargetCvSamples(
        target_name=target.name,
        rg=rg,
        rmsd=rmsd,
        n_frames=int(rg.size),
        n_trajectories=len(target.trajectories),
    )


def _select_cv(samples: TargetCvSamples, name: CvName) -> np.ndarray:
    if name == "rg":
        return samples.rg
    if name == "rmsd":
        return samples.rmsd
    raise ValueError(f"unsupported CV: {name!r}")


def estimate_target_fes(
    target: Gb99dmsTarget,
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
    kde_2d_bw_scale: float = DEFAULT_KDE_2D_BW_SCALE,
    kde_density_floor: float = DEFAULT_KDE_DENSITY_FLOOR,
    gpr_std_mask_kbt: float = DEFAULT_GPR_STD_MASK_KBT,
) -> TargetFesResult:
    """Estimate 1-D marginals and a 2-D FES for one GB99dms target."""
    samples = collect_target_cvs(
        target,
        repo_root=repo_root,
        stride=stride,
        max_frames_per_traj=max_frames_per_traj,
    )
    x_vals = _select_cv(samples, cv_x)
    y_vals = _select_cv(samples, cv_y)

    bundle = compute_multimethod_fes(
        x_vals,
        y_vals,
        None,
        n_bins=n_bins,
        kbt=kbt,
        methods=methods,
        bw_method=bw_method,
        kde_2d_bw_scale=kde_2d_bw_scale,
        kde_density_floor=kde_density_floor,
        gpr_std_mask_kbt=gpr_std_mask_kbt,
    )

    result = TargetFesResult(
        target_name=target.name,
        cv_x=cv_x,
        cv_y=cv_y,
        x_centres=bundle.x_centres,
        y_centres=bundle.y_centres,
        fes_2d=bundle.fes_2d,
        fes_x=bundle.fes_x,
        fes_y=bundle.fes_y,
        kbt=kbt,
        n_frames=samples.n_frames,
        fes_2d_kde=bundle.fes_2d_kde,
        fes_x_kde=bundle.fes_x_kde,
        fes_y_kde=bundle.fes_y_kde,
        fes_2d_gpr=bundle.fes_2d_gpr,
        fes_x_gpr=bundle.fes_x_gpr,
        fes_y_gpr=bundle.fes_y_gpr,
        fes_2d_gpr_std=bundle.fes_2d_gpr_std,
        fes_x_gpr_std=bundle.fes_x_gpr_std,
        fes_y_gpr_std=bundle.fes_y_gpr_std,
        methods=bundle.methods,
    )
    if output_dir is not None:
        save_fes_artifacts(result, Path(output_dir), samples=samples, bundle=bundle, gpr_std_mask_kbt=gpr_std_mask_kbt)
    return result


def save_fes_artifacts(
    result: TargetFesResult,
    output_dir: Path,
    *,
    samples: TargetCvSamples | None = None,
    bundle: MultiMethodFesBundle | None = None,
    gpr_std_mask_kbt: float = DEFAULT_GPR_STD_MASK_KBT,
    artifact_stem: str | None = None,
    plot_title_suffix: str = "",
) -> None:
    """Write ``fes_<cv_x>_<cv_y>.npz`` (or custom stem) and companion PNGs to ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = artifact_stem or f"fes_{result.cv_x}_{result.cv_y}"
    npz_path = output_dir / f"{stem}.npz"
    save_dict: dict[str, np.ndarray | float | int | str] = {
        "target_name": result.target_name,
        "cv_x": result.cv_x,
        "cv_y": result.cv_y,
        "x_centres": result.x_centres,
        "y_centres": result.y_centres,
        "fes_2d": result.fes_2d,
        "fes_x": result.fes_x,
        "fes_y": result.fes_y,
        "kbt": result.kbt,
        "n_frames": result.n_frames,
        "methods": ",".join(result.methods),
    }
    if samples is not None:
        save_dict["rg"] = samples.rg
        save_dict["rmsd"] = samples.rmsd
    if bundle is None:
        bundle = MultiMethodFesBundle(
            x_centres=result.x_centres,
            y_centres=result.y_centres,
            fes_2d=result.fes_2d,
            fes_x=result.fes_x,
            fes_y=result.fes_y,
            fes_2d_kde=result.fes_2d_kde,
            fes_x_kde=result.fes_x_kde,
            fes_y_kde=result.fes_y_kde,
            fes_2d_gpr=result.fes_2d_gpr,
            fes_x_gpr=result.fes_x_gpr,
            fes_y_gpr=result.fes_y_gpr,
            fes_2d_gpr_std=result.fes_2d_gpr_std,
            fes_x_gpr_std=result.fes_x_gpr_std,
            fes_y_gpr_std=result.fes_y_gpr_std,
            methods=result.methods,
        )
    save_multimethod_npz_fields(bundle, save_dict)
    np.savez_compressed(npz_path, **save_dict)

    _plot_fes(result, output_dir / f"{stem}.png", title_suffix=plot_title_suffix)
    if len(result.methods) > 1:
        plot_fes_comparison(
            target_name=result.target_name,
            cv_x=result.cv_x,
            cv_y=result.cv_y,
            kbt=result.kbt,
            bundle=bundle,
            png_path=output_dir / f"{stem}_compare.png",
            gpr_std_mask_kbt=gpr_std_mask_kbt,
        )


def _plot_fes(
    result: TargetFesResult,
    png_path: Path,
    *,
    title_suffix: str = "",
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    suffix = f" {title_suffix}".rstrip()

    xx, yy = np.meshgrid(result.x_centres, result.y_centres)
    im = axes[0].pcolormesh(xx, yy, result.fes_2d, shading="auto", cmap="viridis")
    axes[0].set_xlabel(result.cv_x)
    axes[0].set_ylabel(result.cv_y)
    axes[0].set_title(f"{result.target_name}: 2-D FES{suffix}")
    fig.colorbar(im, ax=axes[0], label="F / kBT")

    axes[1].plot(result.x_centres, result.fes_x / result.kbt, color="C0")
    axes[1].set_xlabel(result.cv_x)
    axes[1].set_ylabel("F / kBT")
    axes[1].set_title(f"1-D marginal ({result.cv_x})")

    axes[2].plot(result.y_centres, result.fes_y / result.kbt, color="C1")
    axes[2].set_xlabel(result.cv_y)
    axes[2].set_ylabel("F / kBT")
    axes[2].set_title(f"1-D marginal ({result.cv_y})")

    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)


def estimate_fes_from_cv_arrays(
    rg: np.ndarray,
    rmsd: np.ndarray,
    target_name: str,
    *,
    weights: np.ndarray | None = None,
    output_dir: Path | str | None = None,
    n_bins: int = 50,
    kbt: float = _KBT_300K_KJ_MOL,
    cv_x: CvName = "rg",
    cv_y: CvName = "rmsd",
    methods: tuple[FesMethod, ...] | list[FesMethod] = ("histogram", "kde", "gpr"),
    bw_method: str | float = "scott",
    kde_2d_bw_scale: float = DEFAULT_KDE_2D_BW_SCALE,
    kde_density_floor: float = DEFAULT_KDE_DENSITY_FLOOR,
    gpr_std_mask_kbt: float = DEFAULT_GPR_STD_MASK_KBT,
    artifact_stem: str | None = None,
    plot_title_suffix: str = "",
) -> TargetFesResult:
    """Estimate FES from pooled Rg/RMSD arrays (nm), same estimators as MD trajectories."""
    rg_arr = np.asarray(rg, dtype=np.float64).reshape(-1)
    rmsd_arr = np.asarray(rmsd, dtype=np.float64).reshape(-1)
    if rg_arr.shape != rmsd_arr.shape:
        raise ValueError(
            f"rg and rmsd must have the same length, got {rg_arr.size} and {rmsd_arr.size}"
        )
    samples = TargetCvSamples(
        target_name=target_name,
        rg=rg_arr,
        rmsd=rmsd_arr,
        n_frames=int(rg_arr.size),
        n_trajectories=0,
    )
    x_vals = _select_cv(samples, cv_x)
    y_vals = _select_cv(samples, cv_y)

    bundle = compute_multimethod_fes(
        x_vals,
        y_vals,
        weights,
        n_bins=n_bins,
        kbt=kbt,
        methods=methods,
        bw_method=bw_method,
        kde_2d_bw_scale=kde_2d_bw_scale,
        kde_density_floor=kde_density_floor,
        gpr_std_mask_kbt=gpr_std_mask_kbt,
    )

    result = TargetFesResult(
        target_name=target_name,
        cv_x=cv_x,
        cv_y=cv_y,
        x_centres=bundle.x_centres,
        y_centres=bundle.y_centres,
        fes_2d=bundle.fes_2d,
        fes_x=bundle.fes_x,
        fes_y=bundle.fes_y,
        kbt=kbt,
        n_frames=samples.n_frames,
        fes_2d_kde=bundle.fes_2d_kde,
        fes_x_kde=bundle.fes_x_kde,
        fes_y_kde=bundle.fes_y_kde,
        fes_2d_gpr=bundle.fes_2d_gpr,
        fes_x_gpr=bundle.fes_x_gpr,
        fes_y_gpr=bundle.fes_y_gpr,
        fes_2d_gpr_std=bundle.fes_2d_gpr_std,
        fes_x_gpr_std=bundle.fes_x_gpr_std,
        fes_y_gpr_std=bundle.fes_y_gpr_std,
        methods=bundle.methods,
    )
    if output_dir is not None:
        save_fes_artifacts(
            result,
            Path(output_dir),
            samples=samples,
            bundle=bundle,
            gpr_std_mask_kbt=gpr_std_mask_kbt,
            artifact_stem=artifact_stem,
            plot_title_suffix=plot_title_suffix,
        )
    return result


def collect_model_cv_samples(
    coords_ang: np.ndarray,
    native_ang: np.ndarray,
    ca_indices: np.ndarray,
    target_name: str,
) -> TargetCvSamples:
    """Pool Cα Rg/RMSD (nm) from generated structures ``(G, N, 3)`` in Å."""
    from tps_cofolding.evaluation.asbs_sampler_evaluator import compute_generated_cv_samples_nm

    rg, rmsd = compute_generated_cv_samples_nm(coords_ang, native_ang, ca_indices)
    n_frames = int(rg.size)
    return TargetCvSamples(
        target_name=target_name,
        rg=rg,
        rmsd=rmsd,
        n_frames=n_frames,
        n_trajectories=0,
    )


def estimate_model_fes_from_coords(
    coords_ang: np.ndarray,
    native_ang: np.ndarray,
    ca_indices: np.ndarray,
    target_name: str,
    *,
    weights: np.ndarray | None = None,
    output_dir: Path | str | None = None,
    n_bins: int = 50,
    kbt: float = _KBT_300K_KJ_MOL,
    cv_x: CvName = "rg",
    cv_y: CvName = "rmsd",
    methods: tuple[FesMethod, ...] | list[FesMethod] = ("histogram", "kde", "gpr"),
    bw_method: str | float = "scott",
    kde_2d_bw_scale: float = DEFAULT_KDE_2D_BW_SCALE,
    kde_density_floor: float = DEFAULT_KDE_DENSITY_FLOOR,
    gpr_std_mask_kbt: float = DEFAULT_GPR_STD_MASK_KBT,
) -> tuple[TargetFesResult, TargetCvSamples]:
    """Generate-model FES: coords (Å) → CVs → multimethod FES artifacts."""
    samples = collect_model_cv_samples(coords_ang, native_ang, ca_indices, target_name)
    stem = f"model_fes_{cv_x}_{cv_y}"
    result = estimate_fes_from_cv_arrays(
        samples.rg,
        samples.rmsd,
        target_name,
        weights=weights,
        output_dir=output_dir,
        n_bins=n_bins,
        kbt=kbt,
        cv_x=cv_x,
        cv_y=cv_y,
        methods=methods,
        bw_method=bw_method,
        kde_2d_bw_scale=kde_2d_bw_scale,
        kde_density_floor=kde_density_floor,
        gpr_std_mask_kbt=gpr_std_mask_kbt,
        artifact_stem=stem,
        plot_title_suffix="(model)",
    )
    return result, samples


def save_model_fes_artifacts(
    result: TargetFesResult,
    output_dir: Path,
    *,
    samples: TargetCvSamples | None = None,
    bundle: MultiMethodFesBundle | None = None,
    gpr_std_mask_kbt: float = DEFAULT_GPR_STD_MASK_KBT,
) -> None:
    """Write ``model_fes_<cv_x>_<cv_y>`` NPZ/PNG artifacts."""
    stem = f"model_fes_{result.cv_x}_{result.cv_y}"
    save_fes_artifacts(
        result,
        output_dir,
        samples=samples,
        bundle=bundle,
        gpr_std_mask_kbt=gpr_std_mask_kbt,
        artifact_stem=stem,
        plot_title_suffix="(model)",
    )


def load_native_coords_angstrom(
    target_name: str,
    *,
    cache_dir: str | Path = "cache/bm_targets/gb99dms",
    repo_root: Path | str | None = None,
) -> np.ndarray:
    """Load native ``X_1*`` coordinates (Å) from BM target cache ``{name}_native_x1.npz``."""
    from tps_cofolding.training.bm_target_pdb import load_x1_cache
    from tps_cofolding.training.bm_target_pool import resolve_bm_target_cache_path

    root = Path(repo_root) if repo_root is not None else _REPO_ROOT
    cache_path = resolve_bm_target_cache_path(root / cache_dir, target_name)
    if not cache_path.is_file():
        raise FileNotFoundError(cache_path)
    x1, _, _, _ = load_x1_cache(cache_path)
    x1_np = x1.detach().cpu().numpy()
    if x1_np.ndim == 3:
        x1_np = x1_np[0]
    return np.asarray(x1_np, dtype=np.float64)


def boltz_yaml_for_target(
    target_name: str,
    *,
    repo_root: Path | str | None = None,
) -> Path:
    """Resolve train-pool Boltz YAML path for a GB99dms catalog target name."""
    target = find_target(target_name, repo_root=repo_root)
    return resolve_repo_path(
        f"data/boltz_yamls/gb99dms/train/{target.yaml}",
        repo_root=repo_root,
    )


def load_reference_fes_npz(path: str | Path) -> dict[str, np.ndarray | float | str]:
    """Load reference FES NPZ written by ``save_fes_artifacts``."""
    data = np.load(Path(path), allow_pickle=True)
    out: dict[str, np.ndarray | float | str] = {}
    for key in data.files:
        val = data[key]
        if isinstance(val, np.ndarray) and val.shape == ():
            out[key] = val.item()
        else:
            out[key] = val
    required = ("x_centres", "y_centres", "fes_2d", "fes_x", "fes_y", "kbt")
    missing = [k for k in required if k not in out]
    if missing:
        raise KeyError(f"{path} missing FES fields: {missing}")
    return out


def _interp_fes_2d_on_grid(
    ref_x: np.ndarray,
    ref_y: np.ndarray,
    ref_fes: np.ndarray,
    model_x: np.ndarray,
    model_y: np.ndarray,
) -> np.ndarray:
    from scipy.interpolate import RegularGridInterpolator

    interp = RegularGridInterpolator(
        (np.asarray(ref_y, dtype=np.float64), np.asarray(ref_x, dtype=np.float64)),
        np.asarray(ref_fes, dtype=np.float64),
        bounds_error=False,
        fill_value=np.nan,
    )
    yy, xx = np.meshgrid(model_y, model_x, indexing="ij")
    pts = np.stack([yy.ravel(), xx.ravel()], axis=-1)
    return interp(pts).reshape(len(model_y), len(model_x))


def _viridis_cmap_with_bad(*, bad_color: str = "#d9d9d9"):
    try:
        cmap = plt.colormaps["viridis"].copy()
    except AttributeError:
        import matplotlib.cm as cm

        cmap = cm.get_cmap("viridis").copy()
    cmap.set_bad(color=bad_color)
    return cmap


def _require_gpr_fields(
    data: dict[str, np.ndarray | float | str],
    *,
    source: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    missing = [
        key
        for key in ("x_centres", "y_centres", "fes_2d_gpr", "fes_x_gpr", "fes_y_gpr")
        if key not in data or data[key] is None
    ]
    if missing:
        raise KeyError(f"{source} missing GPR FES fields: {missing}")
    return (
        np.asarray(data["x_centres"], dtype=np.float64),
        np.asarray(data["y_centres"], dtype=np.float64),
        np.asarray(data["fes_2d_gpr"], dtype=np.float64),
        np.asarray(data["fes_x_gpr"], dtype=np.float64),
        np.asarray(data["fes_y_gpr"], dtype=np.float64),
    )


def target_fes_result_from_npz(path: str | Path) -> TargetFesResult:
    """Reconstruct ``TargetFesResult`` from a saved FES NPZ."""
    data = load_reference_fes_npz(path)
    methods_raw = str(data.get("methods", "histogram,kde,gpr"))
    methods_tuple = tuple(m.strip() for m in methods_raw.split(",") if m.strip())
    return TargetFesResult(
        target_name=str(data.get("target_name", "unknown")),
        cv_x=str(data.get("cv_x", "rg")),  # type: ignore[arg-type]
        cv_y=str(data.get("cv_y", "rmsd")),  # type: ignore[arg-type]
        x_centres=np.asarray(data["x_centres"], dtype=np.float64),
        y_centres=np.asarray(data["y_centres"], dtype=np.float64),
        fes_2d=np.asarray(data["fes_2d"], dtype=np.float64),
        fes_x=np.asarray(data["fes_x"], dtype=np.float64),
        fes_y=np.asarray(data["fes_y"], dtype=np.float64),
        kbt=float(data["kbt"]),
        n_frames=int(data.get("n_frames", 0)),
        fes_2d_kde=_optional_np_array(data, "fes_2d_kde"),
        fes_x_kde=_optional_np_array(data, "fes_x_kde"),
        fes_y_kde=_optional_np_array(data, "fes_y_kde"),
        fes_2d_gpr=_optional_np_array(data, "fes_2d_gpr"),
        fes_x_gpr=_optional_np_array(data, "fes_x_gpr"),
        fes_y_gpr=_optional_np_array(data, "fes_y_gpr"),
        fes_2d_gpr_std=_optional_np_array(data, "fes_2d_gpr_std"),
        fes_x_gpr_std=_optional_np_array(data, "fes_x_gpr_std"),
        fes_y_gpr_std=_optional_np_array(data, "fes_y_gpr_std"),
        methods=methods_tuple,  # type: ignore[arg-type]
    )


def _optional_np_array(
    data: dict[str, np.ndarray | float | str],
    key: str,
) -> np.ndarray | None:
    if key not in data:
        return None
    arr = np.asarray(data[key], dtype=np.float64)
    return arr


def _interp_fes_1d(
    ref_centres: np.ndarray,
    ref_fes: np.ndarray,
    model_centres: np.ndarray,
) -> np.ndarray:
    from scipy.interpolate import interp1d

    ref_x = np.asarray(ref_centres, dtype=np.float64)
    ref_y = np.asarray(ref_fes, dtype=np.float64)
    finite = np.isfinite(ref_y)
    if finite.sum() < 2:
        return np.full(model_centres.shape, np.nan, dtype=np.float64)
    f = interp1d(
        ref_x[finite],
        ref_y[finite],
        bounds_error=False,
        fill_value=np.nan,
    )
    return np.asarray(f(np.asarray(model_centres, dtype=np.float64)), dtype=np.float64)


def plot_model_vs_reference_fes(
    model_result: TargetFesResult,
    ref_npz_path: str | Path,
    png_path: Path,
) -> None:
    """Side-by-side model vs reference FES on the model histogram grid."""
    ref = load_reference_fes_npz(ref_npz_path)
    ref_x = np.asarray(ref["x_centres"], dtype=np.float64)
    ref_y = np.asarray(ref["y_centres"], dtype=np.float64)
    ref_fes_2d = np.asarray(ref["fes_2d"], dtype=np.float64)
    ref_fes_x = np.asarray(ref["fes_x"], dtype=np.float64)
    ref_fes_y = np.asarray(ref["fes_y"], dtype=np.float64)
    ref_kbt = float(ref["kbt"])

    ref_fes_2d_on_model = _interp_fes_2d_on_grid(
        ref_x,
        ref_y,
        ref_fes_2d,
        model_result.x_centres,
        model_result.y_centres,
    )
    ref_fes_x_on_model = _interp_fes_1d(ref_x, ref_fes_x, model_result.x_centres)
    ref_fes_y_on_model = _interp_fes_1d(ref_y, ref_fes_y, model_result.y_centres)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    kbt_model = model_result.kbt

    for row, label, fes_2d, fes_x, fes_y, kbt in (
        (
            0,
            "model",
            model_result.fes_2d,
            model_result.fes_x,
            model_result.fes_y,
            kbt_model,
        ),
        (
            1,
            "reference (interp)",
            ref_fes_2d_on_model,
            ref_fes_x_on_model,
            ref_fes_y_on_model,
            ref_kbt,
        ),
    ):
        xx, yy = np.meshgrid(model_result.x_centres, model_result.y_centres)
        im = axes[row, 0].pcolormesh(xx, yy, fes_2d, shading="auto", cmap="viridis")
        axes[row, 0].set_xlabel(model_result.cv_x)
        axes[row, 0].set_ylabel(model_result.cv_y)
        axes[row, 0].set_title(f"{model_result.target_name}: {label}")
        fig.colorbar(im, ax=axes[row, 0], label="F / kBT")

        axes[row, 1].plot(model_result.x_centres, fes_x / kbt, color="C0")
        axes[row, 1].set_xlabel(model_result.cv_x)
        axes[row, 1].set_ylabel("F / kBT")

        axes[row, 2].plot(model_result.y_centres, fes_y / kbt, color="C1")
        axes[row, 2].set_xlabel(model_result.cv_y)
        axes[row, 2].set_ylabel("F / kBT")

    fig.tight_layout()
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=150)
    plt.close(fig)


def plot_model_vs_reference_fes_gpr(
    model_result: TargetFesResult,
    ref_npz_path: str | Path,
    png_path: Path,
    *,
    native_cv: tuple[float, float] | None = None,
    dpi: int = 150,
    model_panel_title: str | None = None,
) -> None:
    """GPR-only model vs MD reference comparison.

    Layout
    ------
    Top row: 2-D GPR FES for MD reference (left) and model (right), shared color scale.
    Bottom row: 1-D GPR marginals with MD reference and model overlaid on each axis.

    When ``native_cv`` is ``(rg_nm, rmsd_nm)`` for ``X_1*``, a star marks the native
    structure on all panels.
    """
    if model_result.fes_2d_gpr is None:
        raise ValueError("model_result has no GPR 2-D FES; include 'gpr' in methods")

    ref = load_reference_fes_npz(ref_npz_path)
    ref_x, ref_y, ref_fes_2d_gpr, ref_fes_x_gpr, ref_fes_y_gpr = _require_gpr_fields(
        ref,
        source=str(ref_npz_path),
    )
    ref_kbt = float(ref["kbt"])

    model_x = model_result.x_centres
    model_y = model_result.y_centres
    model_fes_2d_gpr = model_result.fes_2d_gpr
    model_fes_x_gpr = model_result.fes_x_gpr
    model_fes_y_gpr = model_result.fes_y_gpr
    if model_fes_x_gpr is None or model_fes_y_gpr is None:
        raise ValueError("model_result has incomplete GPR marginals")

    xlim = (
        float(min(ref_x.min(), model_x.min())),
        float(max(ref_x.max(), model_x.max())),
    )
    ylim = (
        float(min(ref_y.min(), model_y.min())),
        float(max(ref_y.max(), model_y.max())),
    )

    ref_2d_kbt = ref_fes_2d_gpr / ref_kbt
    model_2d_kbt = model_fes_2d_gpr / model_result.kbt
    finite_vals = np.concatenate(
        [
            ref_2d_kbt[np.isfinite(ref_2d_kbt)],
            model_2d_kbt[np.isfinite(model_2d_kbt)],
        ]
    )
    if finite_vals.size == 0:
        raise ValueError("no finite GPR 2-D FES values to plot")
    vmin = float(np.min(finite_vals))
    vmax = float(np.max(finite_vals))

    cmap = _viridis_cmap_with_bad()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), squeeze=False)
    ax_ref_2d, ax_model_2d = axes[0, 0], axes[0, 1]
    ax_x, ax_y = axes[1, 0], axes[1, 1]

    xx_ref, yy_ref = np.meshgrid(ref_x, ref_y)
    im_ref = ax_ref_2d.pcolormesh(
        xx_ref,
        yy_ref,
        ref_2d_kbt,
        shading="auto",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    ax_ref_2d.set_xlabel(model_result.cv_x)
    ax_ref_2d.set_ylabel(model_result.cv_y)
    ax_ref_2d.set_title(f"{model_result.target_name}: MD reference (GPR)")
    ax_ref_2d.set_xlim(xlim)
    ax_ref_2d.set_ylim(ylim)
    fig.colorbar(im_ref, ax=ax_ref_2d, label="F / kBT")

    xx_model, yy_model = np.meshgrid(model_x, model_y)
    im_model = ax_model_2d.pcolormesh(
        xx_model,
        yy_model,
        model_2d_kbt,
        shading="auto",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    ax_model_2d.set_xlabel(model_result.cv_x)
    ax_model_2d.set_ylabel(model_result.cv_y)
    ax_model_2d.set_title(
        model_panel_title
        if model_panel_title is not None
        else f"{model_result.target_name}: model (GPR)",
    )
    ax_model_2d.set_xlim(xlim)
    ax_model_2d.set_ylim(ylim)
    fig.colorbar(im_model, ax=ax_model_2d, label="F / kBT")

    ref_x_plot = np.where(np.isfinite(ref_fes_x_gpr), ref_fes_x_gpr / ref_kbt, np.nan)
    model_x_plot = np.where(
        np.isfinite(model_fes_x_gpr),
        model_fes_x_gpr / model_result.kbt,
        np.nan,
    )
    ax_x.plot(ref_x, ref_x_plot, color="C0", label="MD reference")
    ax_x.plot(model_x, model_x_plot, color="C3", label="model")
    ax_x.set_xlim(xlim)
    ax_x.set_xlabel(model_result.cv_x)
    ax_x.set_ylabel("F / kBT")
    ax_x.set_title(f"1-D marginal ({model_result.cv_x}, GPR)")
    ax_x.legend(loc="best", fontsize=8)

    ref_y_plot = np.where(np.isfinite(ref_fes_y_gpr), ref_fes_y_gpr / ref_kbt, np.nan)
    model_y_plot = np.where(
        np.isfinite(model_fes_y_gpr),
        model_fes_y_gpr / model_result.kbt,
        np.nan,
    )
    ax_y.plot(ref_y, ref_y_plot, color="C0", label="MD reference")
    ax_y.plot(model_y, model_y_plot, color="C3", label="model")
    ax_y.set_xlim(ylim)
    ax_y.set_xlabel(model_result.cv_y)
    ax_y.set_ylabel("F / kBT")
    ax_y.set_title(f"1-D marginal ({model_result.cv_y}, GPR)")
    ax_y.legend(loc="best", fontsize=8)

    if native_cv is not None:
        native_x, native_y = float(native_cv[0]), float(native_cv[1])
        native_label = "native X_1*"
        for ax_2d in (ax_ref_2d, ax_model_2d):
            ax_2d.scatter(
                [native_x],
                [native_y],
                marker="*",
                s=140,
                c="white",
                edgecolors="black",
                linewidths=0.8,
                zorder=5,
                label=native_label,
            )
            ax_2d.legend(loc="upper right", fontsize=8)
        ax_x.axvline(native_x, color="k", linestyle="--", linewidth=1.0, alpha=0.7)
        ax_y.axvline(native_y, color="k", linestyle="--", linewidth=1.0, alpha=0.7)

    marginal_vals = np.concatenate(
        [
            ref_x_plot[np.isfinite(ref_x_plot)],
            model_x_plot[np.isfinite(model_x_plot)],
            ref_y_plot[np.isfinite(ref_y_plot)],
            model_y_plot[np.isfinite(model_y_plot)],
        ]
    )
    if marginal_vals.size:
        marginal_ylim = (0.0, float(np.max(marginal_vals)) * 1.05)
        ax_x.set_ylim(marginal_ylim)
        ax_y.set_ylim(marginal_ylim)

    fig.tight_layout()
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=dpi)
    plt.close(fig)


def plot_model_fes_gpr_with_native(
    model_result: TargetFesResult,
    png_path: Path,
    *,
    native_cv: tuple[float, float],
) -> None:
    """GPR model FES with native ``X_1*`` marked on 2-D and marginal panels."""
    if model_result.fes_2d_gpr is None:
        raise ValueError("model_result has no GPR 2-D FES; include 'gpr' in methods")

    model_x = model_result.x_centres
    model_y = model_result.y_centres
    model_fes_2d_gpr = model_result.fes_2d_gpr
    model_fes_x_gpr = model_result.fes_x_gpr
    model_fes_y_gpr = model_result.fes_y_gpr
    if model_fes_x_gpr is None or model_fes_y_gpr is None:
        raise ValueError("model_result has incomplete GPR marginals")

    native_x, native_y = float(native_cv[0]), float(native_cv[1])
    model_2d_kbt = model_fes_2d_gpr / model_result.kbt
    finite_vals = model_2d_kbt[np.isfinite(model_2d_kbt)]
    if finite_vals.size == 0:
        raise ValueError("no finite GPR 2-D FES values to plot")
    vmin = float(np.min(finite_vals))
    vmax = float(np.max(finite_vals))

    cmap = _viridis_cmap_with_bad()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    xx, yy = np.meshgrid(model_x, model_y)
    im = axes[0].pcolormesh(
        xx,
        yy,
        model_2d_kbt,
        shading="auto",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    axes[0].scatter(
        [native_x],
        [native_y],
        marker="*",
        s=140,
        c="white",
        edgecolors="black",
        linewidths=0.8,
        zorder=5,
        label="native X_1*",
    )
    axes[0].set_xlabel(model_result.cv_x)
    axes[0].set_ylabel(model_result.cv_y)
    axes[0].set_title(f"{model_result.target_name}: model GPR + native")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.colorbar(im, ax=axes[0], label="F / kBT")

    x_plot = np.where(
        np.isfinite(model_fes_x_gpr),
        model_fes_x_gpr / model_result.kbt,
        np.nan,
    )
    y_plot = np.where(
        np.isfinite(model_fes_y_gpr),
        model_fes_y_gpr / model_result.kbt,
        np.nan,
    )
    axes[1].plot(model_x, x_plot, color="C3", label="model")
    axes[1].axvline(native_x, color="k", linestyle="--", linewidth=1.0, alpha=0.7)
    axes[1].set_xlabel(model_result.cv_x)
    axes[1].set_ylabel("F / kBT")
    axes[1].legend(loc="best", fontsize=8)

    axes[2].plot(model_y, y_plot, color="C1", label="model")
    axes[2].axvline(native_y, color="k", linestyle="--", linewidth=1.0, alpha=0.7)
    axes[2].set_xlabel(model_result.cv_y)
    axes[2].set_ylabel("F / kBT")
    axes[2].legend(loc="best", fontsize=8)

    fig.tight_layout()
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=150)
    plt.close(fig)


def find_target(name: str, *, repo_root: Path | str | None = None) -> Gb99dmsTarget:
    """Look up one catalog target by name."""
    targets = build_catalog(repo_root=repo_root)
    for target in targets:
        if target.name == name:
            return target
    known = ", ".join(sorted(t.name for t in targets))
    raise KeyError(f"unknown GB99dms target {name!r}; known targets include: {known}")

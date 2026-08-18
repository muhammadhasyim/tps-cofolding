"""Shared reference-FES NPZ helpers (external MD reference landscapes)."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Literal

import numpy as np

from tps_cofolding.evaluation.fes_smoothing import FesMethod
from tps_cofolding.paths import coerce_repo_root
from tps_cofolding.paths import resolve_repo_path as _resolve_repo_path
from tps_cofolding.paths import repo_root

CvName = Literal["rg", "rmsd"]

def _viridis_cmap_with_bad(bad_color: str = "#ffffff"):
    """Viridis colormap with masked values drawn as ``bad_color``."""
    import matplotlib.pyplot as plt

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(bad_color)
    return cmap


__all__ = [
    "TargetCvSamples",
    "TargetFesResult",
    "load_native_coords_angstrom",
    "load_reference_fes_npz",
    "resolve_repo_path",
    "target_fes_result_from_npz",
    "_require_gpr_fields",
]

_REPO_ROOT = repo_root()


@dataclasses.dataclass(frozen=True)
class TargetCvSamples:
    """Pooled CV time series for one target."""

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


def resolve_repo_path(
    path: str | Path,
    *,
    root: Path | str | None = None,
    repo_root: Path | str | None = None,
    repo_root_path: Path | str | None = None,
) -> Path:
    """Compatibility wrapper around :func:`tps_cofolding.paths.resolve_repo_path`."""
    base = coerce_repo_root(
        root=root,
        repo_root=repo_root,
        repo_root_path=repo_root_path,
    )
    return _resolve_repo_path(path, root=base if base is not None else _REPO_ROOT)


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
    missing = [key for key in required if key not in out]
    if missing:
        raise KeyError(f"{path} missing FES fields: {missing}")
    return out


def _optional_np_array(
    data: dict[str, np.ndarray | float | str],
    key: str,
) -> np.ndarray | None:
    if key not in data:
        return None
    return np.asarray(data[key], dtype=np.float64)


def target_fes_result_from_npz(path: str | Path) -> TargetFesResult:
    """Reconstruct ``TargetFesResult`` from a saved FES NPZ."""
    data = load_reference_fes_npz(path)
    methods_raw = str(data.get("methods", "histogram,kde,gpr"))
    methods_tuple = tuple(part.strip() for part in methods_raw.split(",") if part.strip())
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


def load_native_coords_angstrom(
    target_name: str,
    *,
    cache_dir: str | Path = "cache/bm_targets/torchmd_all_atom",
    repo_root_path: Path | str | None = None,
) -> np.ndarray:
    """Load native ``X_1*`` coordinates (Å) from BM target cache ``{name}_native_x1.npz``."""
    from tps_cofolding.data.native_targets.bm_target_pdb import load_x1_cache
    from tps_cofolding.data.native_targets.bm_target_pool import resolve_bm_target_cache_path

    root = Path(repo_root_path) if repo_root_path is not None else _REPO_ROOT
    cache_path = resolve_bm_target_cache_path(root / cache_dir, target_name)
    if not cache_path.is_file():
        raise FileNotFoundError(cache_path)
    x1, _, _, _ = load_x1_cache(cache_path)
    x1_np = x1.detach().cpu().numpy()
    if x1_np.ndim == 3:
        x1_np = x1_np[0]
    return np.asarray(x1_np, dtype=np.float64)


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

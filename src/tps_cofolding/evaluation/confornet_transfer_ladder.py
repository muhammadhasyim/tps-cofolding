"""Homology ladder for ConforNet transfer from TM_0287v2 outward-facing.

Ranks five two-state targets by US-align TM-score against the source
references (4Q4A_B / 6QV1_B). The pretrained ConforNet
``TM_0287v2_6QV1_B.pt`` is a one-state steer; this module scores whether
samples still occupy both reference states as topological distance grows.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml
from scipy.stats import spearmanr

from tps_cofolding.evaluation.suite.recall import both_states_coverage
from tps_cofolding.paths import repo_root

__all__ = [
    "DEFAULT_MANIFEST",
    "SOURCE_ID",
    "LadderScore",
    "RmsdPlaneFes",
    "RungScore",
    "TransferRung",
    "diversity_index",
    "estimate_rmsd_plane_fes",
    "hypothesis_decay",
    "load_ladder",
    "load_rmsd_by_state",
    "plot_ladder_fes_grid",
    "plot_rmsd_plane_fes",
    "score_ladder",
    "score_rung",
    "tm_distance",
    "two_state_fractions",
    "write_rmsd_plane_fes",
]

SOURCE_ID = "TM_0287v2"
DEFAULT_MANIFEST = Path(
    "data/benchmarks/confornets/transfer_ladder/tm0287v2_of.yaml"
)


def tm_distance(tm_avg: float) -> float:
    """Length-symmetric TM-score converted to a distance in ``[0, 1]``."""
    return float(1.0 - float(tm_avg))


def diversity_index(frac_state_0: float, frac_state_1: float) -> float:
    """Balance of the two reference basins.

    ``1`` when both states are equally occupied, ``0`` when one (or both)
    is empty. Equals ``2 min(f0, f1) / (f0 + f1)``.
    """
    f0 = float(frac_state_0)
    f1 = float(frac_state_1)
    total = f0 + f1
    if total <= 0.0:
        return 0.0
    return float(2.0 * min(f0, f1) / total)


def two_state_fractions(
    rmsd_by_state: np.ndarray,
    taus: tuple[float, float] | Sequence[float],
) -> tuple[float, float]:
    """Fraction of samples within ``taus[s]`` of each reference state."""
    rmsd = np.asarray(rmsd_by_state, dtype=np.float64)
    if rmsd.ndim != 2 or rmsd.shape[1] != 2:
        raise ValueError(f"rmsd_by_state must be (n, 2), got {rmsd.shape}")
    tau0, tau1 = float(taus[0]), float(taus[1])
    n = rmsd.shape[0]
    if n == 0:
        return 0.0, 0.0
    return (
        float(np.mean(rmsd[:, 0] <= tau0)),
        float(np.mean(rmsd[:, 1] <= tau1)),
    )


@dataclass(frozen=True)
class TransferRung:
    """One protein on the TM_0287v2 transfer ladder."""

    target_id: str
    group: str
    tm_avg: float
    tm_distance: float
    usalign_seq_id: float
    tau_a: float
    trained_state_ref: str
    state_refs: tuple[str, ...]
    query_json: str = ""
    pdb_paths: tuple[str, ...] = ()
    rung: int = 0
    cv_names: tuple[str, str] = ("rmsd_to_state1", "rmsd_to_state2")
    axis_labels: tuple[str, str] = ("RMSD to state1 (Å)", "RMSD to state2 (Å)")
    inter_state_rmsd: float = 0.0
    fes_grid_max: float = 8.0
    campaign_yaml: str = ""
    boltz_yaml: str = ""

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> "TransferRung":
        tm_avg = float(raw["tm_avg"])
        fes = raw.get("fes") or {}
        cvs = tuple(str(x) for x in (raw.get("cv_names") or fes.get("cv_names") or ()))
        if len(cvs) != 2:
            cvs = ("rmsd_to_state1", "rmsd_to_state2")
        labels = tuple(str(x) for x in (raw.get("axis_labels") or fes.get("axis_labels") or ()))
        if len(labels) != 2:
            labels = ("RMSD to state1 (Å)", "RMSD to state2 (Å)")
        return cls(
            target_id=str(raw["target_id"]),
            group=str(raw["group"]),
            tm_avg=tm_avg,
            tm_distance=float(raw.get("tm_distance", tm_distance(tm_avg))),
            usalign_seq_id=float(raw["usalign_seq_id"]),
            tau_a=float(raw["tau_a"]),
            trained_state_ref=str(raw["trained_state_ref"]),
            state_refs=tuple(str(x) for x in raw["state_refs"]),
            query_json=str(raw.get("query_json", "")),
            pdb_paths=tuple(str(x) for x in raw.get("pdb_paths", ())),
            rung=int(raw.get("rung", 0)),
            cv_names=(cvs[0], cvs[1]),
            axis_labels=(labels[0], labels[1]),
            inter_state_rmsd=float(raw.get("inter_state_rmsd", fes.get("inter_state_rmsd", 0.0))),
            fes_grid_max=float(raw.get("fes_grid_max", fes.get("grid_max", 8.0))),
            campaign_yaml=str(raw.get("campaign_yaml", "")),
            boltz_yaml=str(raw.get("boltz_yaml", "")),
        )


@dataclass(frozen=True)
class RungScore:
    target_id: str
    tm_distance: float
    frac_state_0: float
    frac_state_1: float
    diversity_index: float
    both_states_coverage: float


@dataclass(frozen=True)
class LadderScore:
    rungs: tuple[RungScore, ...]
    spearman_rho: float
    spearman_p: float


def load_ladder(manifest: Path | None = None) -> list[TransferRung]:
    path = Path(manifest) if manifest is not None else repo_root() / DEFAULT_MANIFEST
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    rungs = [TransferRung.from_mapping(row) for row in payload["rungs"]]
    rungs.sort(key=lambda r: (r.tm_distance, r.rung, r.target_id))
    return rungs


def score_rung(
    rmsd_by_state: np.ndarray,
    *,
    tau_a: float,
    budget: int = 20,
    n_boot: int = 100,
    seed: int = 0,
    target_id: str = "",
    tm_dist: float = 0.0,
) -> RungScore:
    rmsd = np.asarray(rmsd_by_state, dtype=np.float64)
    taus = (float(tau_a), float(tau_a))
    f0, f1 = two_state_fractions(rmsd, taus)
    cov = both_states_coverage(
        rmsd, np.asarray(taus, dtype=np.float64), b=budget, n_boot=n_boot, seed=seed
    )
    return RungScore(
        target_id=target_id,
        tm_distance=float(tm_dist),
        frac_state_0=f0,
        frac_state_1=f1,
        diversity_index=diversity_index(f0, f1),
        both_states_coverage=float(cov.mean),
    )


def score_ladder(
    rungs: Sequence[TransferRung],
    rmsds: Sequence[np.ndarray],
    *,
    budget: int = 20,
    n_boot: int = 100,
    seed: int = 0,
) -> LadderScore:
    if len(rungs) != len(rmsds):
        raise ValueError(f"rungs ({len(rungs)}) != rmsds ({len(rmsds)})")
    scored: list[RungScore] = []
    for rung, rmsd in zip(rungs, rmsds):
        scored.append(
            score_rung(
                rmsd,
                tau_a=rung.tau_a,
                budget=budget,
                n_boot=n_boot,
                seed=seed,
                target_id=rung.target_id,
                tm_dist=rung.tm_distance,
            )
        )
    dists = np.array([s.tm_distance for s in scored], dtype=np.float64)
    divs = np.array([s.diversity_index for s in scored], dtype=np.float64)
    if np.unique(dists).size < 2 or np.unique(divs).size < 2:
        rho, pval = float("nan"), float("nan")
    else:
        rho, pval = spearmanr(dists, divs)
        rho = float(rho)
        pval = float(pval)
    return LadderScore(rungs=tuple(scored), spearman_rho=rho, spearman_p=pval)


def hypothesis_decay(result: LadderScore, *, min_abs_rho: float = 0.2) -> bool:
    """True when two-state diversity falls as TM-distance grows."""
    if not np.isfinite(result.spearman_rho):
        return False
    return bool(result.spearman_rho <= -abs(float(min_abs_rho)))


@dataclass(frozen=True)
class RmsdPlaneFes:
    """Histogram FES on the two-state RMSD plane (ConforNets convention)."""

    x_centres: np.ndarray
    y_centres: np.ndarray
    energy: np.ndarray
    counts: np.ndarray
    kbt: float
    grid_max: float


def estimate_rmsd_plane_fes(
    rmsd_by_state: np.ndarray,
    *,
    grid_max: float,
    n_bins: int = 50,
    kbt: float = 1.0,
    eps: float = 1e-6,
    max_energy: float | None = 10.0,
) -> RmsdPlaneFes:
    """``F = -kT ln(n + ε)``, shifted to zero, matching ConforNets ``plot_free_energy``."""
    rmsd = np.asarray(rmsd_by_state, dtype=np.float64)
    if rmsd.ndim != 2 or rmsd.shape[1] != 2:
        raise ValueError(f"rmsd_by_state must be (n, 2), got {rmsd.shape}")
    finite = np.isfinite(rmsd).all(axis=1)
    xy = rmsd[finite]
    if xy.size == 0:
        raise ValueError("rmsd_by_state has no finite rows")
    lo, hi = 0.0, float(grid_max)
    if hi <= lo:
        raise ValueError(f"grid_max must be > 0, got {grid_max}")
    counts, x_edges, y_edges = np.histogram2d(
        xy[:, 0],
        xy[:, 1],
        bins=int(n_bins),
        range=[[lo, hi], [lo, hi]],
    )
    # histogram2d is (nx, ny); contourf / imshow use (ny, nx).
    counts_yx = counts.T
    # Match ConforNets plot_free_energy: -ln(n+ε), shift, then × kT, then cap.
    energy = -np.log(counts_yx + float(eps))
    energy = energy - float(np.min(energy))
    energy = float(kbt) * energy
    if max_energy is not None:
        energy = np.minimum(energy, float(max_energy) + 1.0)
    return RmsdPlaneFes(
        x_centres=0.5 * (x_edges[:-1] + x_edges[1:]),
        y_centres=0.5 * (y_edges[:-1] + y_edges[1:]),
        energy=energy,
        counts=counts_yx,
        kbt=float(kbt),
        grid_max=hi,
    )


def load_rmsd_by_state(path: Path) -> np.ndarray:
    """Load an ``(n, 2)`` RMSD-to-state1 / RMSD-to-state2 array."""
    path = Path(path)
    if path.suffix == ".npy":
        rmsd = np.load(path)
    elif path.suffix == ".npz":
        payload = np.load(path)
        if "rmsd_by_state" in payload.files:
            rmsd = payload["rmsd_by_state"]
        elif {"rmsd_to_state1", "rmsd_to_state2"} <= set(payload.files):
            rmsd = np.column_stack(
                [payload["rmsd_to_state1"], payload["rmsd_to_state2"]]
            )
        else:
            raise ValueError(f"{path} has no rmsd_by_state or rmsd_to_state1/2 arrays")
    else:
        rmsd = np.loadtxt(path, dtype=np.float64)
    rmsd = np.asarray(rmsd, dtype=np.float64)
    if rmsd.ndim != 2 or rmsd.shape[1] != 2:
        raise ValueError(f"{path} must be (n, 2), got {rmsd.shape}")
    return rmsd


def write_rmsd_plane_fes(fes: RmsdPlaneFes, path: Path) -> Path:
    """Write one rung's histogram FES as ``.npz``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        x_centres=fes.x_centres,
        y_centres=fes.y_centres,
        energy=fes.energy,
        counts=fes.counts,
        kbt=fes.kbt,
        grid_max=fes.grid_max,
    )
    return path


def plot_rmsd_plane_fes(
    fes: RmsdPlaneFes,
    *,
    ax: Any = None,
    tau_a: float | None = None,
    title: str | None = None,
    xlabel: str = "RMSD to state1 (Å)",
    ylabel: str = "RMSD to state2 (Å)",
    max_energy: float = 10.0,
    cbar: bool = True,
) -> Any:
    """Contour the two-state RMSD FES with optional success-threshold lines."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    created = ax is None
    if created:
        _, ax = plt.subplots(figsize=(5, 5))
    xx, yy = np.meshgrid(fes.x_centres, fes.y_centres)
    cmap = plt.cm.turbo.with_extremes(over="w")
    mesh = ax.contourf(
        xx,
        yy,
        fes.energy,
        levels=20,
        vmin=0.0,
        vmax=float(max_energy),
        cmap=cmap,
    )
    ax.set_xlim(0.0, fes.grid_max)
    ax.set_ylim(0.0, fes.grid_max)
    ax.set_aspect("equal")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    if tau_a is not None:
        ax.axhline(float(tau_a), color="black", linestyle="--", linewidth=1.0)
        ax.axvline(float(tau_a), color="black", linestyle="--", linewidth=1.0)
    if cbar:
        bar = ax.figure.colorbar(mesh, ax=ax, fraction=0.046, pad=0.04)
        bar.set_label("Energy (kT)")
        bar.ax.set_ylim(0.0, float(max_energy))
    return ax


def plot_ladder_fes_grid(
    rungs: Sequence[TransferRung],
    rmsds: Sequence[np.ndarray],
    *,
    n_bins: int = 50,
    kbt: float = 1.0,
    max_energy: float = 10.0,
    path: Path | None = None,
) -> Any:
    """Five-panel apo/holo (state1/state2) RMSD FES, one axes per rung."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if len(rungs) != len(rmsds):
        raise ValueError(f"rungs ({len(rungs)}) != rmsds ({len(rmsds)})")
    fig, axes = plt.subplots(1, len(rungs), figsize=(3.6 * len(rungs), 3.8))
    axes_arr = np.atleast_1d(axes)
    for ax, rung, rmsd in zip(axes_arr, rungs, rmsds):
        arr = np.asarray(rmsd, dtype=np.float64)
        sample_max = float(np.nanmax(arr)) if arr.size else 0.0
        grid_max = max(float(rung.fes_grid_max), sample_max * 1.15 + 0.5)
        fes = estimate_rmsd_plane_fes(
            arr, grid_max=grid_max, n_bins=n_bins, kbt=kbt, max_energy=max_energy
        )
        plot_rmsd_plane_fes(
            fes,
            ax=ax,
            tau_a=rung.tau_a,
            title=f"{rung.target_id}\n$d_{{TM}}$={rung.tm_distance:.3f}",
            xlabel=rung.axis_labels[0],
            ylabel=rung.axis_labels[1],
            max_energy=max_energy,
            cbar=False,
        )
    fig.tight_layout()
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
    return fig

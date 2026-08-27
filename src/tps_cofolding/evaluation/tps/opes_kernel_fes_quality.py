"""Metrics and decision gate for OPES kernel-FES quality (phase-1 harness)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from tps_cofolding.evaluation.tps.fes_compare import (
    max_abs_df_on_common_support,
    rmse_on_common_support,
)
from tps_cofolding.evaluation.tps.oneopes_checkpoint import (
    load_bias_graph_from_checkpoint_payload,
)
from tps_cofolding.evaluation.tps.opes_convergence_freeze import series_is_plateau
from tps_cofolding.physics.bias.opes_postprocess.fes_state import (
    fes_scale_factor_from_state,
    prob_grid_from_state_cpu,
)
from tps_cofolding.workflows.viz.opes_fes import cv_axis_1d_from_bias_state

DEFAULT_EPS_PLATEAU_TOL = 1e-2
DEFAULT_EPS_PLATEAU_FRACTION_THRESHOLD = 0.05
DEFAULT_MBAR_DISAGREEMENT_KBT = 2.0
DEFAULT_KDE_NORM_TOL = 0.15
DEFAULT_QUASISTATIC_DF_TOL_KBT = 0.5
_STEP_RE = re.compile(r"step_0*(\d+)")


class PrimaryBranch(str, Enum):
    """Primary outcome from the kernel-FES quasi-static / occupancy gate."""

    EXPLORATION_LIMITED = "exploration_limited"
    STUCK = "neither_converging_nor_exploring"
    PHASE_2A_FREEZE = "phase_2a_freeze"
    BIAS_STATIC_STILL_EXPLORING = "bias_static_still_exploring"


class SecondaryBranch(str, Enum):
    """Follow-up recommendation after eps / MBAR residual checks."""

    RAISE_BARRIER = "phase_2_raise_barrier"
    PHASE_2B_PER_GROUP = "phase_2b_per_group"
    KERNEL_FES_DEFENSIBLE = "kernel_fes_defensible"
    NONE = "none"


@dataclass(frozen=True)
class DecisionGateResult:
    primary: PrimaryBranch
    secondary: SecondaryBranch
    rationale: str


def step_from_checkpoint_name(name: str) -> int:
    match = _STEP_RE.search(name)
    return int(match.group(1)) if match else -1


def _leaf_node_id(nodes: dict, node_id: str) -> str:
    seen: set[str] = set()
    current = node_id
    while current not in seen:
        seen.add(current)
        record = nodes.get(current)
        if record is None or record.inner_id is None:
            return current
        current = record.inner_id
    return node_id


def load_r0_opes_bias_state(run: Path, ck_name: str) -> dict[str, Any] | None:
    """Return the r0 / group-0 TorchOPESBias state from a OneOPES checkpoint."""
    st_path = run / "checkpoints" / ck_name / "rank_000" / "state.pt"
    if not st_path.is_file():
        return None
    payload = torch.load(st_path, map_location="cpu", weights_only=True)
    bias_graph, _completed_round, rung_of_slot = load_bias_graph_from_checkpoint_payload(
        payload,
    )
    for slot, rung in enumerate(rung_of_slot):
        if int(rung) != 0:
            continue
        node_id = bias_graph.replica_slots[slot].get("explore")
        if node_id is None:
            continue
        leaf_id = _leaf_node_id(bias_graph.nodes, node_id)
        record = bias_graph.nodes.get(leaf_id)
        if record is not None and record.node_type == "TorchOPESBias" and record.state:
            return dict(record.state)
    return None


def list_checkpoint_names(run: Path) -> list[str]:
    """Return checkpoint directory names sorted by MC step (oldest first)."""
    ck_dir = run / "checkpoints"
    if not ck_dir.is_dir():
        return []
    rows: list[tuple[int, str]] = []
    for ck_path in ck_dir.glob("step_*"):
        dump = ck_path / "all_replicas_cv_dump.json"
        state = ck_path / "rank_000" / "state.pt"
        if dump.is_file() and state.is_file():
            rows.append((step_from_checkpoint_name(ck_path.name), ck_path.name))
    rows.sort(key=lambda item: item[0])
    return [name for _, name in rows]


def _prob_on_query_grid(
    bias_state: Mapping[str, Any],
    grid_cv: np.ndarray,
    *,
    cv_index: int = 0,
    n_marginal_points: int = 80,
) -> np.ndarray:
    """Evaluate ``prob`` on grid points, marginalizing when ``ndim > 1`` and grid is 1D."""
    grid = np.asarray(grid_cv, dtype=np.float64)
    ndim = int(bias_state.get("ndim", 1))
    if grid.ndim == 1:
        grid = grid.reshape(-1, 1)

    if ndim <= 1:
        if grid.shape[1] != 1:
            grid = grid.reshape(-1, 1)
        return prob_grid_from_state_cpu(dict(bias_state), grid)

    if grid.shape[1] == ndim:
        return prob_grid_from_state_cpu(dict(bias_state), grid.reshape(-1, ndim))

    if grid.shape[1] != 1:
        raise ValueError(
            f"grid with shape {grid.shape} is incompatible with bias ndim={ndim}",
        )

    axis = grid[:, 0]
    other_indices = [d for d in range(ndim) if d != cv_index]
    other_axis = cv_axis_1d_from_bias_state(
        dict(bias_state),
        cv_index=other_indices[0],
        n_points=n_marginal_points,
    )
    n_a, n_o = len(axis), len(other_axis)
    aa, oo = np.meshgrid(axis, other_axis, indexing="ij")
    flat = np.zeros((n_a * n_o, ndim), dtype=np.float64)
    flat[:, cv_index] = aa.ravel()
    for dim in other_indices:
        flat[:, dim] = oo.ravel()
    prob = prob_grid_from_state_cpu(dict(bias_state), flat).reshape(n_a, n_o)
    d_other = float(other_axis[1] - other_axis[0]) if n_o > 1 else 1.0
    return prob.sum(axis=1) * d_other


def compute_epsilon_plateau_metrics(
    bias_state: Mapping[str, Any],
    grid_cv: np.ndarray,
    *,
    tol: float = DEFAULT_EPS_PLATEAU_TOL,
    cv_index: int = 0,
    n_marginal_points: int = 80,
) -> dict[str, float | np.ndarray]:
    """Fraction of grid at the epsilon floor and the resulting FES ceiling."""
    prob = _prob_on_query_grid(
        bias_state,
        grid_cv,
        cv_index=cv_index,
        n_marginal_points=n_marginal_points,
    )
    epsilon = float(bias_state["epsilon"])
    plateau = prob <= (1.0 + float(tol)) * epsilon
    max_prob = float(np.max(prob))
    gamma = fes_scale_factor_from_state(dict(bias_state))
    ratio = max(max_prob / max(epsilon, np.finfo(np.float64).tiny), 1.0)
    return {
        "eps_plateau_fraction": float(np.mean(plateau)),
        "epsilon": epsilon,
        "max_prob": max_prob,
        "eps_plateau_ceiling_kbt": float(gamma * math.log(ratio)),
        "plateau_mask": plateau,
    }


def compute_kde_norm_consistency(bias_state: Mapping[str, Any]) -> float:
    """Audit ``sum(h_k) / (counter * mean(prod(sigma_0/sigma)))`` (expect ~1)."""
    kernels = list(bias_state.get("kernels") or [])
    if not kernels:
        return float("nan")
    heights = np.asarray([float(k["height"]) for k in kernels], dtype=np.float64)
    sigmas = np.asarray([k["sigma"] for k in kernels], dtype=np.float64)
    if sigmas.ndim == 1:
        sigmas = sigmas.reshape(-1, 1)
    fixed = bias_state.get("fixed_sigma")
    if fixed is None:
        sigma0 = sigmas[0]
    else:
        sigma0 = np.asarray(fixed, dtype=np.float64)
        if sigma0.ndim == 0:
            sigma0 = np.full(sigmas.shape[1], float(sigma0))
    ratio = np.prod(sigma0.reshape(1, -1) / np.maximum(sigmas, 1e-300), axis=1)
    counter = float(bias_state.get("counter", len(kernels)))
    denom = counter * float(np.mean(ratio))
    if denom <= 0.0:
        return float("nan")
    return float(np.sum(heights) / denom)


def compute_kernel_resolution_stats(
    bias_state: Mapping[str, Any],
    *,
    grid_spacing: Sequence[float] | None = None,
) -> dict[str, float]:
    """Kernel count, merge ratio, and sigma percentiles versus CV spacing."""
    kernels = list(bias_state.get("kernels") or [])
    counter = float(bias_state.get("counter", len(kernels)))
    n_kernels = len(kernels)
    merge_ratio = counter / max(n_kernels, 1)
    stats: dict[str, float] = {
        "n_kernels": float(n_kernels),
        "counter": counter,
        "merge_ratio": float(merge_ratio),
    }
    if not kernels:
        stats.update(
            {
                "sigma_p10": float("nan"),
                "sigma_p50": float("nan"),
                "sigma_p90": float("nan"),
                "sigma_to_spacing_min": float("nan"),
            },
        )
        return stats
    sigmas = np.asarray([k["sigma"] for k in kernels], dtype=np.float64)
    if sigmas.ndim == 2:
        sigma_eff = np.prod(sigmas, axis=1) ** (1.0 / sigmas.shape[1])
    else:
        sigma_eff = sigmas.reshape(-1)
    stats["sigma_p10"] = float(np.percentile(sigma_eff, 10))
    stats["sigma_p50"] = float(np.percentile(sigma_eff, 50))
    stats["sigma_p90"] = float(np.percentile(sigma_eff, 90))
    if grid_spacing is not None and len(grid_spacing) > 0:
        spacing = min(float(s) for s in grid_spacing if float(s) > 0.0)
        stats["sigma_to_spacing_min"] = float(np.min(sigma_eff) / spacing)
    else:
        stats["sigma_to_spacing_min"] = float("nan")
    return stats


def consecutive_kernel_fes_stability(
    fes_series: Sequence[dict[str, Any]],
    *,
    support_masks: Sequence[np.ndarray | None] | None = None,
    fes_clip: float = 25.0,
) -> list[dict[str, float]]:
    """Max |ΔF| and RMSE between consecutive kernel-FES 1D curves."""
    out: list[dict[str, float]] = []
    for idx in range(1, len(fes_series)):
        left = fes_series[idx - 1]
        right = fes_series[idx]
        mask = None
        if support_masks is not None and idx < len(support_masks):
            mask = support_masks[idx]
        out.append(
            {
                "max_abs_df_kbt": max_abs_df_on_common_support(
                    left,
                    right,
                    fes_clip=fes_clip,
                    support_mask=mask,
                ),
                "rmse_kbt": rmse_on_common_support(
                    left,
                    right,
                    fes_clip=fes_clip,
                    support_mask=mask,
                ),
            },
        )
    return out


def occupancy_growth_rate(steps: Sequence[int], occupancies: Sequence[float]) -> float:
    """Linear slope of r0 occupancy versus MC step (per 100 steps)."""
    xs = np.asarray(steps, dtype=np.float64)
    ys = np.asarray(occupancies, dtype=np.float64)
    mask = np.isfinite(xs) & np.isfinite(ys)
    if int(np.count_nonzero(mask)) < 2:
        return float("nan")
    xs = xs[mask]
    ys = ys[mask]
    slope, _intercept = np.polyfit(xs, ys, 1)
    return float(slope * 100.0)


def occupancy_is_rising(
    steps: Sequence[int],
    occupancies: Sequence[float],
    *,
    min_slope_per_100: float = 0.005,
) -> bool:
    slope = occupancy_growth_rate(steps, occupancies)
    return bool(np.isfinite(slope) and slope > float(min_slope_per_100))


def kernel_fes_is_quasistatic(
    max_abs_df_series: Sequence[float],
    *,
    min_points: int = 3,
    tol_kbt: float = DEFAULT_QUASISTATIC_DF_TOL_KBT,
) -> bool:
    finite = [float(v) for v in max_abs_df_series if np.isfinite(v)]
    return series_is_plateau(
        finite,
        min_points=int(min_points),
        tol=float(tol_kbt),
        mode="absolute",
    )


def classify_kernel_fes_decision_gate(
    *,
    kernel_fes_quasistatic: bool,
    occupancy_rising: bool,
    occupancy_plateaued: bool,
    eps_plateau_fraction: float,
    kernel_mbar_max_abs_df: float,
    kde_norm_consistency: float,
    eps_plateau_threshold: float = DEFAULT_EPS_PLATEAU_FRACTION_THRESHOLD,
    mbar_disagreement_threshold: float = DEFAULT_MBAR_DISAGREEMENT_KBT,
    kde_norm_tol: float = DEFAULT_KDE_NORM_TOL,
) -> DecisionGateResult:
    """Apply the phase-1 decision flowchart to measured checkpoint metrics."""
    if not kernel_fes_quasistatic:
        if occupancy_rising:
            primary = PrimaryBranch.EXPLORATION_LIMITED
            rationale = (
                "Kernel FES still drifting and r0 occupancy is rising; "
                "runs are exploration-limited — do not tighten OPES yet."
            )
        else:
            primary = PrimaryBranch.STUCK
            rationale = (
                "Kernel FES still drifting but occupancy is not rising; "
                "likely a CV / sampling problem rather than OPES hyperparameters."
            )
        return DecisionGateResult(primary=primary, secondary=SecondaryBranch.NONE, rationale=rationale)

    if occupancy_plateaued:
        primary = PrimaryBranch.PHASE_2A_FREEZE
        rationale = "Kernel FES quasi-static and occupancy plateaued; explore-then-freeze is warranted."
    else:
        primary = PrimaryBranch.BIAS_STATIC_STILL_EXPLORING
        rationale = "Kernel FES quasi-static but occupancy still climbing; keep running and recheck."

    if float(eps_plateau_fraction) >= float(eps_plateau_threshold):
        return DecisionGateResult(
            primary=primary,
            secondary=SecondaryBranch.RAISE_BARRIER,
            rationale=(
                f"{rationale} Large epsilon plateau ({eps_plateau_fraction:.3f}); "
                "raising barrier lowers epsilon with low risk."
            ),
        )

    kde_ok = np.isfinite(kde_norm_consistency) and abs(float(kde_norm_consistency) - 1.0) <= float(
        kde_norm_tol,
    )
    mbar_disagrees = (
        np.isfinite(kernel_mbar_max_abs_df)
        and float(kernel_mbar_max_abs_df) > float(mbar_disagreement_threshold)
    )
    if mbar_disagrees and kde_ok:
        return DecisionGateResult(
            primary=primary,
            secondary=SecondaryBranch.PHASE_2B_PER_GROUP,
            rationale=(
                f"{rationale} Kernel FES disagrees with MBAR (ΔF_max="
                f"{kernel_mbar_max_abs_df:.2f} kBT) while KDE normalization is clean; "
                "residual likely pooled-vs-r0 ensemble mismatch."
            ),
        )

    return DecisionGateResult(
        primary=primary,
        secondary=SecondaryBranch.KERNEL_FES_DEFENSIBLE,
        rationale=f"{rationale} Kernel FES is defensible on current non-plateau support.",
    )

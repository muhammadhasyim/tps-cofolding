#!/usr/bin/env python3
"""Plot heatmaps from perturbation-matrix audit inventory JSON.

Reads the JSON produced by ``scripts/audit_perturbation_matrix.py`` and
generates one PNG heatmap per metric:

  - completion_fraction   (latest_step / n_rounds)
  - grid_coverage         (fraction of bias-grid bins occupied)
  - ess_over_n_pooled     (pooled post-transient ESS/n)
  - diversity_tier        (categorical: green / yellow / grid_mismatch / red / no_data)
  - fes_ess               (ESS from 1-D FES reweighting, first CV)
  - fes_support           (support fraction of 1-D FES, first CV)

Example::

    pixi run python scripts/plot_perturbation_matrix_heatmaps.py \\
        --inventory outputs/analysis/perturbation_matrix_inventory.json \\
        --out-dir outputs/analysis/heatmaps
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

_TIER_COLORS = {
    "green": "#2ca02c",
    "yellow": "#ff7f0e",
    "grid_mismatch": "#9467bd",
    "red": "#d62728",
    "no_data": "#cccccc",
    "unknown": "#aaaaaa",
}
_TIER_ORDER = ["green", "yellow", "grid_mismatch", "red", "no_data", "unknown"]


def _tier_numeric(tier: str) -> float:
    return {t: i for i, t in enumerate(_TIER_ORDER)}.get(tier, len(_TIER_ORDER))


def _build_matrix(
    cells: list[dict],
    models: list[str],
    targets: list[str],
    metric_fn,
    *,
    default=float("nan"),
):
    """Return a 2D array (n_models × n_targets) for a given metric accessor function."""
    mi = {m: i for i, m in enumerate(models)}
    ti = {t: j for j, t in enumerate(targets)}
    mat = np.full((len(models), len(targets)), float("nan"))
    for c in cells:
        m, t = c.get("model"), c.get("target")
        if m in mi and t in ti:
            val = metric_fn(c)
            mat[mi[m], ti[t]] = float(val) if val is not None and not _is_nan(val) else float("nan")
    return mat


def _is_nan(v) -> bool:
    try:
        return float(v) != float(v)
    except (TypeError, ValueError):
        return True


def _heatmap(
    mat: np.ndarray,
    models: list[str],
    targets: list[str],
    *,
    title: str,
    out_path: Path,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: str = "RdYlGn",
    fmt: str = ".2f",
    annotate: bool = True,
    nan_color: str = "#cccccc",
):
    n_models, n_targets = len(models), len(targets)
    fig_w = max(10, n_targets * 0.9)
    fig_h = max(4, n_models * 0.7)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), constrained_layout=True)

    cmap_obj = plt.colormaps[cmap].copy()
    cmap_obj.set_bad(color=nan_color)

    im = ax.imshow(mat, cmap=cmap_obj, vmin=vmin, vmax=vmax, aspect="auto")
    plt.colorbar(im, ax=ax, fraction=0.025, pad=0.02)

    ax.set_xticks(range(n_targets))
    ax.set_xticklabels(targets, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(n_models))
    ax.set_yticklabels(models, fontsize=9)
    ax.set_title(title, fontsize=11, pad=8)

    if annotate:
        for i in range(n_models):
            for j in range(n_targets):
                val = mat[i, j]
                if not np.isnan(val):
                    ax.text(
                        j, i,
                        format(val, fmt),
                        ha="center", va="center",
                        fontsize=6,
                        color="black" if 0.2 < val < 0.8 else "white",
                    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _tier_heatmap(
    cells: list[dict],
    models: list[str],
    targets: list[str],
    *,
    title: str,
    out_path: Path,
):
    mi = {m: i for i, m in enumerate(models)}
    ti = {t: j for j, t in enumerate(targets)}
    n_m, n_t = len(models), len(targets)
    tier_mat = np.full((n_m, n_t), len(_TIER_ORDER), dtype=float)
    for c in cells:
        m, t = c.get("model"), c.get("target")
        if m in mi and t in ti:
            tier_mat[mi[m], ti[t]] = _tier_numeric(c.get("diversity_tier", "unknown"))

    # Build a custom colormap from tier colors
    from matplotlib.colors import ListedColormap, BoundaryNorm
    colors = [_TIER_COLORS[t] for t in _TIER_ORDER] + [_TIER_COLORS["unknown"]]
    cmap = ListedColormap(colors)
    bounds = list(range(len(colors) + 1))
    norm = BoundaryNorm(bounds, cmap.N)

    fig_w = max(10, n_t * 0.9)
    fig_h = max(4, n_m * 0.7)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), constrained_layout=True)
    im = ax.imshow(tier_mat, cmap=cmap, norm=norm, aspect="auto")

    ax.set_xticks(range(n_t))
    ax.set_xticklabels(targets, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(n_m))
    ax.set_yticklabels(models, fontsize=9)
    ax.set_title(title, fontsize=11, pad=8)

    # Text labels
    for i in range(n_m):
        for j in range(n_t):
            tier_i = int(tier_mat[i, j])
            tier_label = _TIER_ORDER[tier_i] if tier_i < len(_TIER_ORDER) else "?"
            short = {
                "green": "G", "yellow": "Y", "grid_mismatch": "GM",
                "red": "R", "no_data": "-", "unknown": "?",
            }.get(tier_label, "?")
            ax.text(j, i, short, ha="center", va="center", fontsize=7,
                    color="white" if tier_label in ("red", "no_data") else "black")

    # Legend
    from matplotlib.patches import Patch
    legend = [Patch(facecolor=_TIER_COLORS[t], label=t) for t in _TIER_ORDER]
    ax.legend(handles=legend, loc="upper right", fontsize=7, framealpha=0.8,
               bbox_to_anchor=(1.18, 1.0))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inventory",
        type=Path,
        default=Path("outputs/analysis/perturbation_matrix_inventory.json"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/analysis/heatmaps"),
    )
    args = parser.parse_args(argv)

    inv_path = args.inventory
    if not inv_path.is_absolute():
        from tps_cofolding.paths import repo_root
        inv_path = repo_root() / inv_path
    data = json.loads(inv_path.read_text())
    cells = data["cells"]

    out_dir = args.out_dir
    if not out_dir.is_absolute():
        from tps_cofolding.paths import repo_root
        out_dir = repo_root() / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Determine canonical model/target ordering from inventory
    seen_models: list[str] = []
    seen_targets: list[str] = []
    for c in cells:
        m, t = c.get("model", ""), c.get("target", "")
        if m and m not in seen_models:
            seen_models.append(m)
        if t and t not in seen_targets:
            seen_targets.append(t)
    models = sorted(set(seen_models))
    targets = sorted(set(seen_targets))

    generated: list[Path] = []

    # 1. Completion fraction
    mat = _build_matrix(cells, models, targets, lambda c: c.get("completion_fraction"))
    p = _heatmap(mat, models, targets,
                 title="Completion fraction (latest_step / n_rounds)",
                 out_path=out_dir / "completion_fraction.png",
                 vmin=0, vmax=1, fmt=".2f")
    generated.append(p)
    print(f"wrote {p}")

    # 2. Grid coverage
    mat = _build_matrix(cells, models, targets, lambda c: c.get("grid_coverage"))
    p = _heatmap(mat, models, targets,
                 title="Grid coverage fraction (occupied bias-grid bins)",
                 out_path=out_dir / "grid_coverage.png",
                 vmin=0, vmax=1, fmt=".2f")
    generated.append(p)
    print(f"wrote {p}")

    # 3. Pooled ESS/n
    mat = _build_matrix(cells, models, targets, lambda c: c.get("ess_over_n_pooled"))
    p = _heatmap(mat, models, targets,
                 title="Pooled post-transient ESS/n (thresholds: 0.05 calib, 0.20 stage-B)",
                 out_path=out_dir / "ess_over_n_pooled.png",
                 vmin=0, vmax=0.5, fmt=".3f")
    generated.append(p)
    print(f"wrote {p}")

    # 4. Diversity tier (categorical)
    p = _tier_heatmap(cells, models, targets,
                      title="Diversity tier (G=green, Y=yellow, GM=grid_mismatch, R=red, -=no_data)",
                      out_path=out_dir / "diversity_tier.png")
    generated.append(p)
    print(f"wrote {p}")

    # 5. FES ESS (first CV)
    def _fes_ess(c):
        fes_list = c.get("fes_1d", [])
        return fes_list[0].get("ess") if fes_list else None

    mat = _build_matrix(cells, models, targets, _fes_ess)
    # Log-scale: clip to [0, 5000]
    mat_log = np.where(np.isfinite(mat), np.log10(np.clip(mat, 1, 5000)), float("nan"))
    p = _heatmap(mat_log, models, targets,
                 title="FES ESS (log10, first CV); NaN=not computed",
                 out_path=out_dir / "fes_ess_log10.png",
                 vmin=0, vmax=4, cmap="Blues", fmt=".1f")
    generated.append(p)
    print(f"wrote {p}")

    # 6. FES support fraction (first CV)
    def _fes_supp(c):
        fes_list = c.get("fes_1d", [])
        return fes_list[0].get("support_fraction") if fes_list else None

    mat = _build_matrix(cells, models, targets, _fes_supp)
    p = _heatmap(mat, models, targets,
                 title="FES support fraction (first CV); 1.0=full support",
                 out_path=out_dir / "fes_support.png",
                 vmin=0, vmax=1, fmt=".2f")
    generated.append(p)
    print(f"wrote {p}")

    # 7. Reversible transitions
    mat = _build_matrix(cells, models, targets, lambda c: c.get("reversible_transitions"))
    p = _heatmap(mat, models, targets,
                 title="Reversible transitions (target ≥ 4); NaN=no data",
                 out_path=out_dir / "reversible_transitions.png",
                 vmin=0, vmax=float(np.nanmax(mat)) if np.any(np.isfinite(mat)) else 200,
                 cmap="YlGn", fmt=".0f")
    generated.append(p)
    print(f"wrote {p}")

    print(f"\nWrote {len(generated)} heatmaps to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Build a histogram IID model FES on the prod campaign dump grid.

Reads ``cv_samples.npy`` (columns match ``bias.cvs`` order) and the matching
``oneopes_*_score_tempering_prod.yaml`` ``study.fes`` dump grid. Writes JSON +
PNG under ``model_fes/`` beside the samples.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from tps_cofolding.evaluation.tps.studies.oneopes import load_campaign_yaml
from tps_cofolding.paths import repo_root


def histogram_fes_2d(
    xy: np.ndarray,
    *,
    grid_min: tuple[float, float],
    grid_max: tuple[float, float],
    n_bins: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (axis0, axis1, fes_kbt) with min subtracted."""
    h, xedges, yedges = np.histogram2d(
        xy[:, 0],
        xy[:, 1],
        bins=n_bins,
        range=[[grid_min[0], grid_max[0]], [grid_min[1], grid_max[1]]],
    )
    prob = h.T.astype(np.float64)
    total = prob.sum()
    if total <= 0.0:
        raise ValueError("no samples fall inside the dump grid")
    prob /= total
    with np.errstate(divide="ignore", invalid="ignore"):
        fes = -np.log(np.maximum(prob, 0.0))
    finite = np.isfinite(fes)
    if finite.any():
        fes = fes - float(np.min(fes[finite]))
        fes = np.where(finite, fes, np.nan)
    ax0 = 0.5 * (xedges[:-1] + xedges[1:])
    ax1 = 0.5 * (yedges[:-1] + yedges[1:])
    return ax0, ax1, fes


def plot_iid_fes_from_prod_yaml(
    *,
    input_dir: Path,
    prod_yaml: Path,
    output_dir: Path | None = None,
) -> dict[str, object]:
    """Write IID histogram FES artifacts; return summary dict."""
    in_dir = input_dir.expanduser().resolve()
    out_dir = (output_dir or in_dir / "model_fes").expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cvs_path = in_dir / "cv_samples.npy"
    if not cvs_path.is_file():
        raise FileNotFoundError(f"missing {cvs_path}")

    yaml_path = prod_yaml if prod_yaml.is_absolute() else repo_root() / prod_yaml
    campaign = load_campaign_yaml(yaml_path)
    fes_cfg = (campaign.get("study") or {}).get("fes") or {}
    dump_cvs = list(fes_cfg.get("dump_cvs") or (campaign.get("bias") or {}).get("cvs") or [])
    if len(dump_cvs) < 2:
        raise ValueError(f"{yaml_path.name}: need at least two dump CVs")

    grid_min = fes_cfg.get("dump_grid_min")
    grid_max = fes_cfg.get("dump_grid_max")
    n_bins = fes_cfg.get("dump_n_bins")
    if grid_min is None or grid_max is None or n_bins is None:
        raise ValueError(f"{yaml_path.name}: missing dump_grid_min/max or dump_n_bins")
    g0 = (float(grid_min[0]), float(grid_min[1]))
    g1 = (float(grid_max[0]), float(grid_max[1]))
    nb = (int(n_bins[0]), int(n_bins[1]))

    cvs = np.load(cvs_path)
    if cvs.ndim != 2 or cvs.shape[1] < 2:
        raise ValueError(f"expected (N, >=2) CV array; got {cvs.shape}")
    ax0, ax1, fes = histogram_fes_2d(cvs[:, :2], grid_min=g0, grid_max=g1, n_bins=nb)

    label = f"{dump_cvs[0]}_{dump_cvs[1]}"
    json_path = out_dir / f"iid_fes_2d_{label}.json"
    png_path = out_dir / f"iid_fes_2d_{label}.png"
    payload = {
        "source": "iid_histogram",
        "n_samples": int(cvs.shape[0]),
        "cv_names": dump_cvs[:2],
        "grid_min": list(g0),
        "grid_max": list(g1),
        "n_bins": list(nb),
        "grid0": ax0.tolist(),
        "grid1": ax1.tolist(),
        "fes_kbt": fes.tolist(),
        "support_fraction": float(np.isfinite(fes).mean()),
        "prod_yaml": str(yaml_path),
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    vmax = float(np.nanpercentile(fes, 95)) if np.isfinite(fes).any() else 20.0
    fig, ax = plt.subplots(figsize=(5.5, 4.8), constrained_layout=True)
    im = ax.imshow(
        fes.T,
        origin="lower",
        aspect="auto",
        extent=(ax0[0], ax0[-1], ax1[0], ax1[-1]),
        vmin=0.0,
        vmax=max(vmax, 5.0),
        cmap="viridis",
    )
    ax.scatter(cvs[:, 0], cvs[:, 1], s=3, c="white", alpha=0.25, linewidths=0)
    ax.set_xlabel(dump_cvs[0])
    ax.set_ylabel(dump_cvs[1])
    ax.set_title(f"IID histogram FES  n={cvs.shape[0]}")
    plt.colorbar(im, ax=ax, label=r"$F/k_{\mathrm{B}}T$")
    fig.savefig(png_path, dpi=160)
    plt.close(fig)

    payload["json"] = str(json_path)
    payload["png"] = str(png_path)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-i", "--input-dir", type=Path, required=True)
    parser.add_argument("--prod-yaml", type=Path, required=True)
    parser.add_argument("-o", "--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    summary = plot_iid_fes_from_prod_yaml(
        input_dir=args.input_dir,
        prod_yaml=args.prod_yaml,
        output_dir=args.output_dir,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

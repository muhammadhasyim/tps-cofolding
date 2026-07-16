#!/usr/bin/env python3
"""OneOPES Ramachandran diagnostic: state FES + kernel centres + replica-0 samples.

Four panels on a shared φ–ψ grid:
  (a) OPES state FES from deposited kernels (ε-floor masked)
  (b) same FES + kernel centre scatter
  (c) same FES + replica-0 sample histogram overlay
  (d) combined: FES + kernels + sample hexbin

Usage:
  pixi run python scripts/plot_alanine_oneopes_fes_kernels_samples.py \\
    --checkpoint-dir outputs/oneopes/alanine_explore_v2_cuda1/checkpoints
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from tps_cofolding.evaluation.tps.oneopes_fes import (
    Replica0Sample,
    ReplicaCVSample,
    filter_replica_samples,
    samples_to_arrays,
)
from tps_cofolding.physics.bias.opes_postprocess.fes_state import (
    fes_state_grid_2d,
    prob_grid_from_state_cpu,
)
from tps_cofolding.paths import repo_root

PERIOD = 2.0 * math.pi


def _load_checkpoint(checkpoint_dir: Path) -> tuple[dict[str, Any], str]:
    latest = checkpoint_dir / "LATEST"
    if not latest.is_file():
        raise FileNotFoundError(f"Missing {latest}")
    gen = latest.read_text(encoding="utf-8").strip()
    state_path = checkpoint_dir / gen / "rank_000" / "state.pt"
    st = torch.load(state_path, map_location="cpu", weights_only=False)
    return st, gen


def _shared_explore_state_dict(st: dict[str, Any]) -> dict[str, Any]:
    bg = st.get("bias_graph") or {}
    nodes = bg.get("nodes") or {}
    slots = bg.get("replica_slots") or []
    if not nodes:
        raise ValueError("checkpoint has no bias_graph.nodes")

    if slots and slots[0].get("explore"):
        explore_id = slots[0]["explore"]
        node = nodes.get(explore_id) or {}
        inner_id = node.get("inner_id")
        if inner_id and nodes.get(inner_id, {}).get("state") is not None:
            return dict(nodes[inner_id]["state"])
        if node.get("state") is not None:
            return dict(node["state"])

    for node in nodes.values():
        state = node.get("state")
        if isinstance(state, dict) and ("kernels" in state or "ndim" in state):
            return dict(state)
    raise ValueError("no shared TorchOPESBias state found in bias_graph")


def _load_cv_samples(
    st: dict[str, Any],
    *,
    scope: str,
    burnin_fraction: float,
) -> tuple[np.ndarray, np.ndarray, int, int, str]:
    """Return phi, psi, n_used, n_total, label for the requested sample scope."""
    all_rows = filter_replica_samples(st.get("all_replica_samples") or [])
    replica0_rows = filter_replica_samples(st.get("replica0_samples") or [], replica_idx=0)

    if scope == "all" and all_rows:
        rows = all_rows
        label = f"all replicas (n={len({r.replica_idx for r in rows})})"
    elif scope == "both" and all_rows:
        rows = all_rows
        label = f"all replicas pooled (n={len({r.replica_idx for r in rows})})"
    else:
        rows = replica0_rows
        label = "replica 0 only"

    _, cv, _ = samples_to_arrays(rows)
    n_total = int(cv.shape[0])
    if n_total == 0 or cv.shape[1] < 2:
        return np.empty(0), np.empty(0), 0, n_total, label
    start = min(n_total, max(0, int(math.ceil(float(burnin_fraction) * n_total))))
    cv = cv[start:]
    return cv[:, 0], cv[:, 1], int(cv.shape[0]), n_total, label


def _replica0_phi_psi(
    st: dict[str, Any],
    *,
    burnin_fraction: float,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    phi, psi, n_used, n_total, _ = _load_cv_samples(
        st,
        scope="replica0",
        burnin_fraction=burnin_fraction,
    )
    return phi, psi, n_used, n_total


def _kernel_arrays(bias_state: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    kernels = bias_state.get("kernels") or []
    if not kernels:
        return np.empty((0, 2)), np.empty(0)
    centers = np.asarray([k["center"] for k in kernels], dtype=np.float64)
    heights = np.asarray([k["height"] for k in kernels], dtype=np.float64)
    if centers.ndim == 1:
        centers = centers.reshape(-1, 1)
    return centers[:, :2], heights


def _state_fes(
    bias_state: dict[str, Any],
    *,
    n_bins: int,
    eps_rel: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    kernels = bias_state.get("kernels") or []
    if not kernels:
        raise ValueError("shared OPES explore bias has zero kernels deposited")
    axis = np.linspace(-np.pi, np.pi, n_bins)
    fes = fes_state_grid_2d(
        bias_state,
        axis,
        axis,
        device="cpu",
        mintozero=True,
        cv_period=np.asarray(bias_state.get("cv_period") or [PERIOD, PERIOD], dtype=np.float64),
    )
    period = np.asarray(bias_state.get("cv_period") or [PERIOD, PERIOD], dtype=np.float64)
    grid = np.stack(np.meshgrid(axis, axis, indexing="xy"), axis=-1).reshape(-1, 2)
    prob = prob_grid_from_state_cpu(bias_state, grid, period=period).reshape(n_bins, n_bins)
    eps = float(bias_state["epsilon"])
    supported = prob > eps * (1.0 + float(eps_rel))
    out = np.asarray(fes, dtype=np.float64).copy()
    out[~supported] = np.nan
    f_sup = float(np.nanmax(out)) if np.isfinite(out).any() else float("nan")
    meta = {
        "n_kernels": len(kernels),
        "epsilon": eps,
        "frac_supported": float(supported.mean()),
        "f_max_supported": f_sup,
        "biasfactor": bias_state.get("biasfactor"),
        "barrier": bias_state.get("barrier"),
    }
    return axis, axis, out, meta


def _sample_hist2d(
    phi: np.ndarray,
    psi: np.ndarray,
    *,
    n_bins: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    if phi.size == 0:
        return centres, centres, np.full((n_bins, n_bins), np.nan)
    hist, _, _ = np.histogram2d(phi, psi, bins=[edges, edges])
    return centres, centres, hist.T.astype(np.float64)


def _base_cmap():
    try:
        cmap = plt.colormaps["viridis"].copy()
    except AttributeError:
        import matplotlib.cm as cm

        cmap = cm.get_cmap("viridis").copy()
    cmap.set_bad(color="#d9d9d9")
    return cmap


def _plot_fes_panel(
    ax,
    *,
    x: np.ndarray,
    y: np.ndarray,
    fes: np.ndarray,
    title: str,
    vmax: float,
    cmap,
):
    xx, yy = np.meshgrid(x, y, indexing="xy")
    im = ax.pcolormesh(xx, yy, fes, shading="auto", cmap=cmap, vmin=0.0, vmax=vmax)
    ax.set_xlim(-np.pi, np.pi)
    ax.set_ylim(-np.pi, np.pi)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$\phi$ (rad)")
    ax.set_ylabel(r"$\psi$ (rad)")
    ax.set_title(title, fontsize=9)
    return im


def main(argv: list[str] | None = None) -> int:
    root = repo_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=root / "outputs/oneopes/alanine_explore_v2_cuda1/checkpoints",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--n-bins", type=int, default=100)
    parser.add_argument("--sample-bins", type=int, default=48)
    parser.add_argument("--burnin-fraction", type=float, default=0.1)
    parser.add_argument(
        "--samples",
        choices=("auto", "replica0", "all"),
        default="auto",
        help="Sample overlay scope: auto prefers all replicas when logged",
    )
    parser.add_argument("--eps-rel", type=float, default=1e-3)
    parser.add_argument(
        "--state-vmax",
        type=float,
        default=None,
        help="FES color scale max (kBT); default auto from supported cells",
    )
    args = parser.parse_args(argv)

    if args.output is None:
        args.output = (
            args.checkpoint_dir.parent
            / "ramachandran_oneopes_fes_kernels_samples_4panel.png"
        )

    st, gen = _load_checkpoint(args.checkpoint_dir)
    bias_state = _shared_explore_state_dict(st)
    completed_round = int(st.get("completed_round", 0))
    sample_scope = args.samples
    if sample_scope == "auto":
        sample_scope = "all" if st.get("all_replica_samples") else "replica0"
    x, y, fes, meta = _state_fes(
        bias_state,
        n_bins=args.n_bins,
        eps_rel=args.eps_rel,
    )
    centers, heights = _kernel_arrays(bias_state)
    phi, psi, n_used, n_total, sample_label = _load_cv_samples(
        st,
        scope=sample_scope,
        burnin_fraction=args.burnin_fraction,
    )
    sx, sy, sample_hist = _sample_hist2d(phi, psi, n_bins=args.sample_bins)

    f_sup = meta["f_max_supported"]
    if args.state_vmax is not None:
        vmax = float(args.state_vmax)
    elif np.isfinite(f_sup) and f_sup > 0:
        vmax = max(1.0, float(math.ceil(f_sup * 20.0) / 20.0))
    else:
        vmax = 8.0

    cmap = _base_cmap()
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 10.0), constrained_layout=True)

    titles = [
        (
            f"(a) OPES state FES (kernels)\n"
            f"round={completed_round}  n_kernels={meta['n_kernels']}  "
            f"γ={meta['biasfactor']}  supported={100*meta['frac_supported']:.1f}%"
        ),
        f"(b) FES + kernel centres\nn_kernels={centers.shape[0]}",
        (
            f"(c) FES + sample histogram ({sample_label})\n"
            f"n={n_used} (burn-in {args.burnin_fraction:.0%} of {n_total})"
        ),
        f"(d) FES + kernels + sample hexbin ({sample_label})",
    ]

    im_fes = _plot_fes_panel(
        axes[0, 0],
        x=x,
        y=y,
        fes=fes,
        title=titles[0],
        vmax=vmax,
        cmap=cmap,
    )
    for ax, title in zip(axes.ravel()[1:], titles[1:], strict=True):
        _plot_fes_panel(
            ax,
            x=x,
            y=y,
            fes=fes,
            title=title,
            vmax=vmax,
            cmap=cmap,
        )

    # (b) kernel centres
    ax_k = axes[0, 1]
    if centers.size:
        sizes = 8.0 + 40.0 * np.sqrt(np.clip(heights / max(heights.max(), 1e-12), 0, None))
        ax_k.scatter(
            centers[:, 0],
            centers[:, 1],
            s=sizes,
            c="none",
            edgecolors="#ff7f0e",
            linewidths=0.6,
            alpha=0.75,
            zorder=5,
        )

    # (c) sample histogram overlay
    ax_s = axes[1, 0]
    if phi.size:
        xx_s, yy_s = np.meshgrid(sx, sy, indexing="xy")
        sample_masked = np.ma.masked_where(sample_hist <= 0, sample_hist)
        ax_s.pcolormesh(
            xx_s,
            yy_s,
            sample_masked,
            shading="auto",
            cmap="magma",
            alpha=0.55,
            vmin=0,
            zorder=4,
        )
        cbar_s = fig.colorbar(
            plt.cm.ScalarMappable(cmap="magma"),
            ax=ax_s,
            fraction=0.035,
            pad=0.02,
        )
        cbar_s.set_label("sample counts", fontsize=8)

    # (d) combined
    ax_c = axes[1, 1]
    if centers.size:
        ax_c.scatter(
            centers[:, 0],
            centers[:, 1],
            s=10,
            c="none",
            edgecolors="#ff7f0e",
            linewidths=0.5,
            alpha=0.6,
            zorder=5,
            label=f"kernels ({centers.shape[0]})",
        )
    if phi.size and sample_scope == "all":
        all_rows = filter_replica_samples(st.get("all_replica_samples") or [])
        rep_ids = sorted({row.replica_idx for row in all_rows})
        cmap_rep = plt.colormaps.get_cmap("tab10")
        for rep_id in rep_ids:
            rep_rows = filter_replica_samples(all_rows, replica_idx=rep_id)
            _, rep_cv, _ = samples_to_arrays(rep_rows)
            n_rep = int(rep_cv.shape[0])
            if n_rep == 0 or rep_cv.shape[1] < 2:
                continue
            start = min(n_rep, max(0, int(math.ceil(float(args.burnin_fraction) * n_rep))))
            rep_cv = rep_cv[start:]
            ax_c.scatter(
                rep_cv[:, 0],
                rep_cv[:, 1],
                s=8,
                c=[cmap_rep(rep_id % 10)],
                edgecolors="none",
                alpha=0.45,
                zorder=6,
                label=f"rep {rep_id}",
            )
    elif phi.size:
        ax_c.scatter(
            phi,
            psi,
            s=6,
            c="white",
            edgecolors="k",
            linewidths=0.2,
            alpha=0.35,
            zorder=6,
            label=f"samples ({n_used})",
        )
    if phi.size:
        hb = ax_c.hexbin(
            phi,
            psi,
            gridsize=max(12, min(28, int(math.sqrt(max(n_used, 1))) + 6)),
            cmap="PuRd",
            mincnt=1,
            alpha=0.65,
            linewidths=0.0,
            zorder=4,
            extent=(-np.pi, np.pi, -np.pi, np.pi),
        )
        fig.colorbar(hb, ax=ax_c, fraction=0.035, pad=0.02, label="hex counts")
        ax_c.legend(fontsize=7, loc="upper right", markerscale=0.8)

    cbar = fig.colorbar(
        im_fes,
        ax=axes[:2, :].ravel().tolist(),
        shrink=0.92,
        pad=0.02,
    )
    cbar.set_label(r"$F / k_{\mathrm{B}}T$ (OPES state)")

    fig.suptitle(
        f"OneOPES explore diagnostic — {args.checkpoint_dir.parent.name}\n"
        f"checkpoint={gen}  barrier={meta.get('barrier')}  ε={meta['epsilon']:.2e}",
        fontsize=11,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)

    summary = {
        "checkpoint_gen": gen,
        "completed_round": completed_round,
        "n_kernels": int(meta["n_kernels"]),
        "n_replica0_used": n_used,
        "n_replica0_total": n_total,
        "sample_scope": sample_scope,
        "sample_label": sample_label,
        "frac_supported": meta["frac_supported"],
        "f_max_supported_kbt": meta["f_max_supported"],
        "vmax_plot": vmax,
        "output": str(args.output),
    }
    summary_path = args.output.with_suffix(".json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"round={completed_round} gen={gen} "
        f"n_kernels={meta['n_kernels']} n_samples={n_used}/{n_total} "
        f"frac_supported={meta['frac_supported']:.3f} vmax={vmax:.2g}",
    )
    print(f"Wrote {args.output}")
    print(f"Wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

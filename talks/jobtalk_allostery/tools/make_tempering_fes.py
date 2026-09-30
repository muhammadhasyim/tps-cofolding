#!/usr/bin/env python
"""Two-panel FES for the tempering results slide: i.i.d. vs TPS-OPES-PT.

Reuses the ablation FES board (scripts/plot_ablation_5x11_system_fes.py): the
i.i.d. panel is its KDE FES from the active run tree, the TPS-OPES-PT panel its
composite REWEIGHT FES (SNIS weights, rung prefix chosen by pooled ESS/N).
Composite cells sampled before the score-tempering v2 merge live in the legacy
tree, so the two panels can come from different run roots. Both panels share
the CV box and the colour scale.

    pixi run python talks/jobtalk_allostery/tools/make_tempering_fes.py \
        --target cryptic --method composite_metad
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import plot_ablation_5x11_system_fes as board  # noqa: E402

TALK = Path(__file__).resolve().parents[1]


def load_panel(target: str, method: str, spec) -> board.LoadedPanel:
    """The board's REWEIGHT (i.i.d.: plain KDE) FES on a grid covering every sample.

    The board crops its analysis grid to the bulk of the samples, which cuts
    a basin off at a box edge; here the grid runs to the outermost sample plus
    four kernel widths, at the board's bin width. Composite cells keep the
    board's rung prefix r0..rk (largest with pooled ESS/N >= 0.1).
    """
    cell_dir = board.decode_pair(target, method).output_dir
    cut = None
    if method in board.COMPOSITE_METHODS:
        cut = board._resolve_composite_replica_cap(
            cell_dir, spec, hard_max=board.DEFAULT_COMPOSITE_REPLICA_IDX_MAX,
            ess_min=board.DEFAULT_COMPOSITE_ESS_MIN,
        )
    dump_path, rows, log_w, _ = board._dump_rows_and_logw(
        cell_dir, spec, replica_idx_max=None if cut is None else int(cut.replica_idx_max),
    )
    spec_use, diag = board.refine_analysis_spec(spec, rows, log_w)
    p4 = board._shoot_fes()
    cv, _ = p4._finite_cv_weights(list(rows), log_w, spec_use)
    sig = np.asarray(spec_use.sigma_2d)
    lo, hi = cv[:, :2].min(0) - 4 * sig, cv[:, :2].max(0) + 4 * sig
    old = np.array([np.ptp(spec_use.grid_x), np.ptp(spec_use.grid_y)])
    n_bins = int(np.ceil(spec_use.n_bins_2d * np.max((hi - lo) / old)))
    spec_use = replace(
        spec_use,
        grid_x=(float(lo[0]), float(hi[0])),
        grid_y=(float(lo[1]), float(hi[1])),
        n_bins_2d=n_bins,
        n_bins_kernel_2d=n_bins,
    )
    x, y, fes = p4._sample_fes_2d(rows, log_w, spec_use)
    panel = board.LoadedPanel(
        method, x, y, fes, method=method, note=board._bandwidth_note(dump_path.parent.name, diag),
        smoothed_isoline_mask=True, bandwidth_diag=diag, analysis_spec=spec_use,
    )
    if cut is not None:
        panel.composite_ess_cut = cut
    return panel


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default="cryptic")
    ap.add_argument("--method", default="composite_metad")
    ap.add_argument("--iid-root", type=Path, default=REPO / "outputs/ablation_5x11_adaptive_sigma")
    ap.add_argument(
        "--tempering-root", type=Path, default=REPO / "outputs/ablation_5x11_adaptive_sigma_legacy_composite"
    )
    ap.add_argument("--left-title", default="i.i.d. sampling")
    ap.add_argument("--right-title", default="TPS-OPES-PT")
    ap.add_argument("--xlabel", default="RMSD to apo (nm)")
    ap.add_argument("--ylabel", default=r"$R_g$ (nm)")
    ap.add_argument("--vmax", type=float, default=board.DEFAULT_FES_VMAX_KBT)
    ap.add_argument("--out", type=Path, default=TALK / "figures/results/tempering_fes_cryptic.png")
    args = ap.parse_args(argv)

    board.apply_board_plot_style()
    spec = board.fes_spec_from_campaign(board.campaign_yaml_for(args.target, "iid"))

    board.apply_run_root(args.iid_root)
    iid = load_panel(args.target, "iid", spec)
    board.apply_run_root(args.tempering_root)
    pt = load_panel(args.target, args.method, spec)
    panels = [iid, pt]
    for p in panels:
        if p.fes is None:
            raise SystemExit(f"{p.title}: {p.note}")
    iid.title = args.left_title
    pt.title = args.right_title

    color_vmax = board.shared_board_color_vmax(panels, display_cap_kbt=args.vmax)
    view_x, view_y = board.shared_xy_view_limits(
        panels,
        sample_xy=np.empty((0, 2)),
        vmax=args.vmax,
        fallback_x=spec.grid_x,
        fallback_y=spec.grid_y,
    )

    fig = plt.figure(figsize=(10.0, 4.3))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.05], wspace=0.22)
    mesh = None
    axes = []
    for i, p in enumerate(panels):
        ax = fig.add_subplot(gs[0, i])
        m = board._draw_fes_ax(
            ax,
            p,
            spec=spec,
            display_cap_kbt=args.vmax,
            color_vmax_kbt=color_vmax,
            view_x=view_x,
            view_y=view_y,
            show_overlays=False,
        )
        mesh = m if m is not None else mesh
        axes.append(ax)
        ax.set_xlabel(args.xlabel)
        if i == 0:
            ax.set_ylabel(args.ylabel)
    cax = fig.add_subplot(gs[0, 2])
    cbar = fig.colorbar(mesh, cax=cax)
    cbar.set_label(r"$F/k_{\mathrm{B}}T$")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Same bounding box for both files, so the i.i.d.-only copy (the slide's
    # first reveal) lines up exactly under the two-panel one.
    bbox = fig.get_tightbbox(fig.canvas.get_renderer()).padded(0.05)
    fig.savefig(args.out, dpi=220, bbox_inches=bbox)
    axes[1].set_visible(False)
    fig.savefig(args.out.with_name(args.out.stem + "_iid_only.png"), dpi=220, bbox_inches=bbox)
    plt.close(fig)

    meta = {
        "target": args.target,
        "method": args.method,
        "iid_root": str(args.iid_root),
        "tempering_root": str(args.tempering_root),
        "view_x": list(view_x),
        "view_y": list(view_y),
        "color_vmax_kbt": color_vmax,
        "panels": [{"title": p.title, "note": p.note} for p in panels],
    }
    if pt.composite_ess_cut is not None:
        meta["composite_replica_max"] = int(pt.composite_ess_cut.replica_idx_max)
        meta["composite_ess_over_n"] = float(pt.composite_ess_cut.ess_over_n)
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

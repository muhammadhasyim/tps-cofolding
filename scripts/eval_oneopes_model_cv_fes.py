#!/usr/bin/env python3
"""Model-law FES panels on OneOPES dump CVs (Nature Protocol–style axes).

Reads a score-tempering (or CV-tempering) checkpoint, reweights samples to
``P_model`` via

    log w = V_explore / kBT + log W_γ

and writes 1-D / 2-D diagnostic FES along named dump columns — not only the
OPES bias CVs. For trypsin this includes ligand–pocket distance, orientation
(``ligand_phi``), and contacts (Nat. Protocols Fig. 6 style distance × torsion
analogue). For chignolin: Hill distances plus ``rg`` / ``end_to_end``.

Outputs are **model diagnostics**, not physical Boltzmann free energies.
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
import yaml

from tps_cofolding.evaluation.tps.model_cv_fes import (
    compute_model_fes_1d,
    compute_model_fes_2d,
    resolve_cv_column,
    stored_cv_names_from_campaign,
)
from tps_cofolding.evaluation.tps.oneopes_fes import (
    filter_replica_samples,
    reweight_log_weights_for_samples,
    samples_to_arrays,
)
from tps_cofolding.physics.bias.opes_postprocess.fes_reweight import (
    effective_sample_size_np,
)
from tps_cofolding.physics.bias.opes_postprocess.fes_state import (
    fes_state_grid_2d,
    prob_grid_from_state_cpu,
)
from tps_cofolding.paths import repo_root


def _load_checkpoint_state(checkpoint_dir: Path) -> tuple[dict[str, Any], str]:
    latest = checkpoint_dir / "LATEST"
    if not latest.is_file():
        raise FileNotFoundError(f"Missing {latest}")
    gen = latest.read_text(encoding="utf-8").strip()
    state_path = checkpoint_dir / gen / "rank_000" / "state.pt"
    if not state_path.is_file():
        raise FileNotFoundError(state_path)
    st = torch.load(state_path, map_location="cpu", weights_only=False)
    return st, gen


def _default_model_fes_spec(benchmark: str) -> dict[str, Any]:
    """Built-in Nature Protocol / structural CV panels when YAML omits them."""
    pi = math.pi
    if benchmark in {"trypsin", "trypsin_benzamidine", "benzamidine"}:
        return {
            "tempering_mode": "score_tempering",
            "burnin_fraction": 0.1,
            "profiles_1d": [
                {
                    "cv": "ligand_pocket_dist",
                    "grid_min": 0.0,
                    "grid_max": 2.5,
                    "n_bins": 100,
                    "sigma": 0.05,
                },
                {
                    "cv": "ligand_phi",
                    "grid_min": -pi,
                    "grid_max": pi,
                    "n_bins": 72,
                    "sigma": 0.25,
                    "period": 2.0 * pi,
                },
                {
                    "cv": "ligand_contacts",
                    "grid_min": 0.0,
                    "grid_max": 40.0,
                    "n_bins": 80,
                    "sigma": 1.0,
                },
                {
                    "cv": "funnel_proj",
                    "grid_min": 0.0,
                    "grid_max": 2.5,
                    "n_bins": 100,
                    "sigma": 0.02,
                },
            ],
            "profiles_2d": [
                {
                    "cvs": ["ligand_pocket_dist", "ligand_phi"],
                    "grid_min": [0.0, -pi],
                    "grid_max": [2.5, pi],
                    "n_bins": [72, 72],
                    "sigma": [0.05, 0.25],
                    "period": [None, 2.0 * pi],
                    "label": "natprot_distance_orientation",
                },
                {
                    "cvs": ["ligand_pocket_dist", "ligand_contacts"],
                    "grid_min": [0.0, 0.0],
                    "grid_max": [2.5, 40.0],
                    "n_bins": [72, 72],
                    "sigma": [0.05, 1.0],
                    "label": "distance_contacts",
                },
            ],
        }
    if benchmark in {"chignolin", "torchmd_chignolin"}:
        return {
            "tempering_mode": "score_tempering",
            "burnin_fraction": 0.1,
            "profiles_1d": [
                {
                    "cv": "d_asp3n_gly7o",
                    "grid_min": 0.0,
                    "grid_max": 50.0,
                    "n_bins": 120,
                    "sigma": 0.5,
                },
                {
                    "cv": "d_asp3n_thr8o",
                    "grid_min": 0.0,
                    "grid_max": 50.0,
                    "n_bins": 120,
                    "sigma": 0.5,
                },
                {
                    "cv": "rg",
                    "grid_min": 0.0,
                    "grid_max": 20.0,
                    "n_bins": 80,
                    "sigma": 0.3,
                },
                {
                    "cv": "end_to_end",
                    "grid_min": 0.0,
                    "grid_max": 40.0,
                    "n_bins": 80,
                    "sigma": 0.5,
                },
            ],
            "profiles_2d": [
                {
                    "cvs": ["d_asp3n_gly7o", "d_asp3n_thr8o"],
                    "grid_min": [0.0, 0.0],
                    "grid_max": [50.0, 50.0],
                    "n_bins": [100, 100],
                    "sigma": [0.5, 0.5],
                    "label": "hill_plane",
                },
                {
                    "cvs": ["rg", "end_to_end"],
                    "grid_min": [0.0, 0.0],
                    "grid_max": [20.0, 40.0],
                    "n_bins": [72, 72],
                    "sigma": [0.3, 0.5],
                    "label": "rg_end_to_end",
                },
            ],
        }
    raise ValueError(f"no default model_fes spec for benchmark={benchmark!r}")


def _model_fes_spec_from_campaign(campaign: dict[str, Any]) -> dict[str, Any]:
    study = campaign.get("study") or {}
    fes = study.get("fes") or {}
    block = fes.get("model_fes")
    benchmark = str((campaign.get("system") or {}).get("benchmark", "")).strip().lower()
    if isinstance(block, dict) and (block.get("profiles_1d") or block.get("profiles_2d")):
        # Campaigns like kinase/cryptic use benchmark=pilot with an explicit
        # model_fes block; do not require a named default for that benchmark.
        try:
            out = dict(_default_model_fes_spec(benchmark))
        except ValueError:
            out = {
                "tempering_mode": "score_tempering",
                "burnin_fraction": 0.1,
                "profiles_1d": [],
                "profiles_2d": [],
            }
        out.update(block)
        return out
    return _default_model_fes_spec(benchmark)


def _plot_1d(out: dict[str, Any], path: Path, *, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.0), constrained_layout=True)
    ax.plot(out["grid"], out["fes_kbt"], color="#1f4e79", lw=2.0)
    ax.set_xlabel(str(out["cv_name"]))
    ax.set_ylabel(r"$F/k_{\mathrm{B}}T$ (model diagnostic)")
    ax.set_title(title)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_2d(out: dict[str, Any], path: Path, *, title: str) -> None:
    gx = np.asarray(out["grid_x"], dtype=np.float64)
    gy = np.asarray(out["grid_y"], dtype=np.float64)
    fes = np.asarray(out["fes_kbt"], dtype=np.float64)
    extent = [float(gx[0]), float(gx[-1]), float(gy[0]), float(gy[-1])]
    fig, ax = plt.subplots(figsize=(6.2, 5.0), constrained_layout=True)
    im = ax.imshow(
        fes,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap="viridis",
    )
    ax.set_xlabel(str(out["cv_x"]))
    ax.set_ylabel(str(out["cv_y"]))
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=r"$F/k_{\mathrm{B}}T$")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _shared_explore_state_dict(st: dict[str, Any]) -> dict[str, Any] | None:
    bg = st.get("bias_graph") or {}
    nodes = bg.get("nodes") or {}
    slots = bg.get("replica_slots") or []
    if not nodes:
        return None

    def _resolve_from(node_id: str | None) -> dict[str, Any] | None:
        seen: set[str] = set()
        current = node_id
        while current and current not in seen:
            seen.add(current)
            node = nodes.get(current) or {}
            state = node.get("state")
            if isinstance(state, dict) and state.get("kernels") is not None:
                return dict(state)
            current = node.get("inner_id")
        return None

    if slots and slots[0].get("explore"):
        resolved = _resolve_from(str(slots[0]["explore"]))
        if resolved is not None:
            return resolved
    for node in nodes.values():
        state = node.get("state")
        if isinstance(state, dict) and state.get("kernels"):
            return dict(state)
    return None


def _kernel_arrays(bias_state: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    kernels = bias_state.get("kernels") or []
    if not kernels:
        return np.empty((0, 2), dtype=np.float64), np.empty(0, dtype=np.float64)
    centers = np.asarray([k["center"] for k in kernels], dtype=np.float64)
    heights = np.asarray([k["height"] for k in kernels], dtype=np.float64)
    if centers.ndim == 1:
        centers = centers.reshape(-1, 1)
    if centers.shape[1] < 2:
        return np.empty((0, 2), dtype=np.float64), np.empty(0, dtype=np.float64)
    return centers[:, :2], heights


def _state_fes_masked(
    bias_state: dict[str, Any],
    *,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    eps_rel: float = 1e-3,
) -> tuple[np.ndarray, dict[str, Any]]:
    """OPES state FES on ``grid_x × grid_y``, ε-unsupported cells → NaN."""
    raw_period = bias_state.get("cv_period")
    period = (
        np.asarray(raw_period, dtype=np.float64)
        if raw_period is not None
        else None
    )
    fes = fes_state_grid_2d(
        bias_state,
        grid_x,
        grid_y,
        device="cpu",
        mintozero=True,
        cv_period=period,
    )
    grid = np.stack(np.meshgrid(grid_x, grid_y, indexing="xy"), axis=-1).reshape(-1, 2)
    prob = prob_grid_from_state_cpu(bias_state, grid, period=period).reshape(
        grid_y.size,
        grid_x.size,
    )
    eps = float(bias_state.get("epsilon", 0.0))
    supported = prob > eps * (1.0 + float(eps_rel))
    out = np.asarray(fes, dtype=np.float64).copy()
    out[~supported] = np.nan
    meta = {
        "n_kernels": len(bias_state.get("kernels") or []),
        "epsilon": eps,
        "frac_supported": float(supported.mean()),
        "biasfactor": bias_state.get("biasfactor"),
        "barrier": bias_state.get("barrier"),
    }
    return out, meta


def _base_cmap():
    try:
        cmap = plt.colormaps["viridis"].copy()
    except AttributeError:
        import matplotlib.cm as cm

        cmap = cm.get_cmap("viridis").copy()
    cmap.set_bad(color="#d9d9d9")
    return cmap


def _plot_diagnostic_4panel(
    *,
    path: Path,
    cv_x: str,
    cv_y: str,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    fes_bg: np.ndarray,
    sample_x: np.ndarray,
    sample_y: np.ndarray,
    replica_idx: np.ndarray,
    sample_weights: np.ndarray | None,
    centers: np.ndarray,
    heights: np.ndarray,
    completed_round: int,
    n_total: int,
    burnin_fraction: float,
    bg_kind: str,
    state_meta: dict[str, Any] | None,
    study_name: str,
) -> None:
    """Classic OneOPES 4-panel: FES / +kernels / +hist / +kernels+replica samples."""
    cmap = _base_cmap()
    finite = fes_bg[np.isfinite(fes_bg)]
    vmax = float(np.nanpercentile(finite, 98)) if finite.size else 8.0
    vmax = max(vmax, 1.0)

    n_used = int(sample_x.size)
    ess = None
    if sample_weights is not None and sample_weights.size:
        ess = float(effective_sample_size_np(sample_weights))

    n_rep = int(len(np.unique(replica_idx))) if replica_idx.size else 0
    sample_label = f"all replicas (n={n_rep})" if n_rep else "samples"

    if bg_kind == "opes_state" and state_meta is not None:
        title_a = (
            f"(a) OPES state FES (kernels)\n"
            f"round={completed_round}  n_kernels={state_meta.get('n_kernels', 0)}  "
            f"γ={state_meta.get('biasfactor')}  "
            f"supported={100.0 * float(state_meta.get('frac_supported', 0.0)):.1f}%"
        )
        cbar_label = r"$F/k_{\mathrm{B}}T$ (OPES state)"
    else:
        title_a = (
            f"(a) Model-reweighted FES\n"
            f"round={completed_round}  n={n_used}  "
            + (f"ESS={ess:.1f}" if ess is not None else "")
        )
        cbar_label = r"$F/k_{\mathrm{B}}T$ (model diagnostic)"

    title_b = (
        f"(b) FES + kernel centres\nn_kernels={centers.shape[0]}"
        if centers.size
        else "(b) FES + kernel centres\n(kernels N/A — not bias CV axes)"
    )
    title_c = (
        f"(c) FES + sample histogram ({sample_label})\n"
        f"n={n_used} (burn-in {burnin_fraction:.0%} of {n_total})"
        + (f"  ESS={ess:.1f}" if ess is not None else "")
    )
    title_d = f"(d) FES + kernels + samples ({sample_label})"

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 10.0), constrained_layout=True)
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]
    xx, yy = np.meshgrid(grid_x, grid_y, indexing="xy")

    im = None
    for ax, title in (
        (ax_a, title_a),
        (ax_b, title_b),
        (ax_c, title_c),
        (ax_d, title_d),
    ):
        im = ax.pcolormesh(
            xx,
            yy,
            fes_bg,
            shading="auto",
            cmap=cmap,
            vmin=0.0,
            vmax=vmax,
        )
        ax.set_xlim(float(grid_x.min()), float(grid_x.max()))
        ax.set_ylim(float(grid_y.min()), float(grid_y.max()))
        ax.set_xlabel(cv_x)
        ax.set_ylabel(cv_y)
        ax.set_title(title, fontsize=9)

    if centers.size:
        sizes = 8.0 + 40.0 * np.sqrt(
            np.clip(heights / max(float(heights.max()), 1e-12), 0, None),
        )
        for ax in (ax_b, ax_d):
            ax.scatter(
                centers[:, 0],
                centers[:, 1],
                s=sizes if ax is ax_b else 10,
                c="none",
                edgecolors="#ff7f0e",
                linewidths=0.55,
                alpha=0.7,
                zorder=5,
                label=f"kernels ({centers.shape[0]})" if ax is ax_d else None,
            )

    if sample_x.size:
        n_bins = min(48, max(12, int(np.sqrt(n_used))))
        x_edges = np.linspace(float(grid_x.min()), float(grid_x.max()), n_bins + 1)
        y_edges = np.linspace(float(grid_y.min()), float(grid_y.max()), n_bins + 1)
        hist, _, _ = np.histogram2d(
            sample_x,
            sample_y,
            bins=[x_edges, y_edges],
            weights=sample_weights,
        )
        hist_t = hist.T
        sx = 0.5 * (x_edges[:-1] + x_edges[1:])
        sy = 0.5 * (y_edges[:-1] + y_edges[1:])
        xx_s, yy_s = np.meshgrid(sx, sy, indexing="xy")
        masked = np.ma.masked_where(hist_t <= 0, hist_t)
        ax_c.pcolormesh(
            xx_s,
            yy_s,
            masked,
            shading="auto",
            cmap="magma",
            alpha=0.55,
            vmin=0,
            zorder=4,
        )

        # Replica-colored scatter on panel (d)
        cmap_rep = plt.get_cmap("tab10")
        for ri in sorted(set(int(r) for r in replica_idx.tolist())):
            m = replica_idx == ri
            ax_d.scatter(
                sample_x[m],
                sample_y[m],
                s=8,
                c=[cmap_rep(ri % 10)],
                alpha=0.55,
                zorder=6,
                label=f"rep {ri}",
                edgecolors="none",
            )
        ax_d.legend(fontsize=7, loc="upper right", framealpha=0.85, markerscale=1.4)

    if im is not None:
        fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.03, pad=0.02, label=cbar_label)

    fig.suptitle(
        f"OneOPES diagnostic — {study_name}\n"
        f"{cv_x} × {cv_y}   checkpoint round={completed_round}",
        fontsize=11,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


def main(argv: list[str] | None = None) -> int:
    root = repo_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        required=True,
        help="Study checkpoints/ directory (contains LATEST)",
    )
    parser.add_argument(
        "--campaign-yaml",
        type=Path,
        default=None,
        help="Campaign YAML used for the run (for dump CV names + model_fes spec)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: <study>/model_cv_fes)",
    )
    parser.add_argument("--kbt", type=float, default=None)
    args = parser.parse_args(argv)

    ckpt = args.checkpoint_dir
    study_dir = ckpt.parent if ckpt.name == "checkpoints" else ckpt
    out_dir = args.output_dir or (study_dir / "model_cv_fes")
    out_dir.mkdir(parents=True, exist_ok=True)

    campaign_path = args.campaign_yaml
    if campaign_path is None:
        # Infer from common dumpwide layouts.
        candidates = [
            root / "data/campaigns/studies/oneopes_trypsin_score_tempering_aggressive.yaml",
            root / "data/campaigns/studies/oneopes_chignolin_score_tempering_aggressive.yaml",
        ]
        # Prefer sidecar if present.
        sidecar = study_dir / "campaign.yaml"
        if sidecar.is_file():
            campaign_path = sidecar
        else:
            name = study_dir.name.lower()
            if "chignolin" in name:
                campaign_path = candidates[1]
            else:
                campaign_path = candidates[0]

    campaign = yaml.safe_load(campaign_path.read_text(encoding="utf-8")) or {}
    stored = stored_cv_names_from_campaign(campaign)
    spec = _model_fes_spec_from_campaign(campaign)
    kbt = float(
        args.kbt
        if args.kbt is not None
        else (campaign.get("bias") or {}).get("kbt", 2.4943398),
    )
    tempering = str(spec.get("tempering_mode") or "score_tempering")
    burnin = float(spec.get("burnin_fraction", 0.1))

    st, gen = _load_checkpoint_state(ckpt)
    completed_round = int(st.get("completed_round", 0))
    rows = filter_replica_samples(
        st.get("all_replica_samples") or st.get("replica0_samples") or [],
    )
    if not rows:
        raise RuntimeError(f"no samples in checkpoint {gen}")

    sample_len = len(rows[0].cv)
    if sample_len != len(stored):
        print(
            f"warning: sample cv width={sample_len} vs stored names={len(stored)} "
            f"{stored}; using min length alignment",
        )
        stored = stored[:sample_len]

    summary: dict[str, Any] = {
        "diagnostic_only": True,
        "checkpoint_gen": gen,
        "completed_round": completed_round,
        "campaign_yaml": str(campaign_path),
        "stored_cv_names": stored,
        "sample_cv_len": sample_len,
        "n_samples": len(rows),
        "kbt": kbt,
        "tempering_mode": tempering,
        "profiles_1d": [],
        "profiles_2d": [],
    }

    for prof in spec.get("profiles_1d") or []:
        cv = str(prof["cv"])
        if cv not in stored:
            print(f"skip 1D {cv}: not in stored columns {stored}")
            continue
        out = compute_model_fes_1d(
            rows,
            cv_name=cv,
            stored_cv_names=stored,
            kbt=kbt,
            grid_min=float(prof["grid_min"]),
            grid_max=float(prof["grid_max"]),
            n_bins=int(prof.get("n_bins", 100)),
            sigma=float(prof.get("sigma", 0.05)),
            burnin_fraction=float(prof.get("burnin_fraction", burnin)),
            period=prof.get("period"),
            tempering_mode=tempering,
        )
        stem = f"model_fes_1d_{cv}"
        png = out_dir / f"{stem}.png"
        js = out_dir / f"{stem}.json"
        _plot_1d(
            out,
            png,
            title=(
                f"Model FES — {cv}  round={completed_round}  "
                f"n={out['n_samples']}  ESS={out['effective_sample_size']:.1f}"
            ),
        )
        js.write_text(json.dumps(_jsonable(out), indent=2), encoding="utf-8")
        summary["profiles_1d"].append({"cv": cv, "png": str(png), "json": str(js)})
        print(f"wrote {png}")

    bias_cvs = [str(c) for c in ((campaign.get("bias") or {}).get("cvs") or [])]
    bias_state = _shared_explore_state_dict(st)
    centers_bias = np.empty((0, 2), dtype=np.float64)
    heights_bias = np.empty(0, dtype=np.float64)
    if bias_state is not None:
        centers_bias, heights_bias = _kernel_arrays(bias_state)

    # Burn-in-sliced arrays for diagnostic overlays (all replicas).
    n_total_rows = len(rows)
    start = min(
        n_total_rows,
        max(0, int(math.ceil(float(burnin) * n_total_rows))),
    )
    rows_plot = rows[start:]
    _, cv_all, _ = samples_to_arrays(rows_plot)
    rep_all = np.asarray([r.replica_idx for r in rows_plot], dtype=np.int64)
    log_w_all = reweight_log_weights_for_samples(
        rows_plot,
        kbt0=kbt,
        tempering_mode=tempering,
    )
    w_all = np.exp(np.clip(log_w_all, -700.0, 700.0))
    study_name = str(campaign.get("name") or study_dir.name)

    for prof in spec.get("profiles_2d") or []:
        cvs = list(prof["cvs"])
        if len(cvs) != 2:
            raise ValueError(f"profiles_2d.cvs must have length 2; got {cvs}")
        if cvs[0] not in stored or cvs[1] not in stored:
            print(f"skip 2D {cvs}: not in stored columns {stored}")
            continue
        period = prof.get("period")
        out = compute_model_fes_2d(
            rows,
            cv_x=str(cvs[0]),
            cv_y=str(cvs[1]),
            stored_cv_names=stored,
            kbt=kbt,
            grid_min=list(prof["grid_min"]),
            grid_max=list(prof["grid_max"]),
            n_bins=list(prof.get("n_bins", [72, 72])),
            sigma=list(prof.get("sigma", [0.05, 0.05])),
            period=list(period) if period is not None else None,
            burnin_fraction=float(prof.get("burnin_fraction", burnin)),
            tempering_mode=tempering,
        )
        label = str(prof.get("label") or f"{cvs[0]}__{cvs[1]}")
        stem = f"model_fes_2d_{label}"
        png = out_dir / f"{stem}.png"
        png4 = out_dir / f"{stem}_4panel.png"
        js = out_dir / f"{stem}.json"
        _plot_2d(
            out,
            png,
            title=(
                f"Model FES — {cvs[0]} × {cvs[1]}  round={completed_round}  "
                f"n={out['n_samples']}  ESS={out['effective_sample_size']:.1f}"
            ),
        )

        ix = resolve_cv_column(str(cvs[0]), stored, sample_cv_len=int(cv_all.shape[1]))
        iy = resolve_cv_column(str(cvs[1]), stored, sample_cv_len=int(cv_all.shape[1]))
        sample_x = cv_all[:, ix]
        sample_y = cv_all[:, iy]

        # Kernels / OPES-state background only when this plane is the bias CV plane.
        is_bias_plane = (
            len(bias_cvs) >= 2
            and str(cvs[0]) == bias_cvs[0]
            and str(cvs[1]) == bias_cvs[1]
        )
        gx = np.asarray(out["grid_x"], dtype=np.float64)
        gy = np.asarray(out["grid_y"], dtype=np.float64)
        fes_bg = np.asarray(out["fes_kbt"], dtype=np.float64)
        centers = np.empty((0, 2), dtype=np.float64)
        heights = np.empty(0, dtype=np.float64)
        state_meta = None
        bg_kind = "model_reweight"
        if is_bias_plane and bias_state is not None and centers_bias.size:
            try:
                fes_state, state_meta = _state_fes_masked(
                    bias_state,
                    grid_x=gx,
                    grid_y=gy,
                )
                fes_bg = fes_state
                centers = centers_bias
                heights = heights_bias
                bg_kind = "opes_state"
            except Exception as exc:  # noqa: BLE001 — diagnostic fallback
                print(f"warning: OPES state FES failed for {cvs}: {exc}; using model FES")

        _plot_diagnostic_4panel(
            path=png4,
            cv_x=str(cvs[0]),
            cv_y=str(cvs[1]),
            grid_x=gx,
            grid_y=gy,
            fes_bg=fes_bg,
            sample_x=sample_x,
            sample_y=sample_y,
            replica_idx=rep_all,
            sample_weights=w_all,
            centers=centers,
            heights=heights,
            completed_round=completed_round,
            n_total=n_total_rows,
            burnin_fraction=float(prof.get("burnin_fraction", burnin)),
            bg_kind=bg_kind,
            state_meta=state_meta,
            study_name=study_name,
        )
        js.write_text(json.dumps(_jsonable(out), indent=2), encoding="utf-8")
        summary["profiles_2d"].append(
            {
                "cvs": cvs,
                "label": label,
                "png": str(png),
                "png_4panel": str(png4),
                "json": str(js),
                "diagnostic_bg": bg_kind,
            },
        )
        print(f"wrote {png}")
        print(f"wrote {png4}")

    summary_path = out_dir / "model_cv_fes_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

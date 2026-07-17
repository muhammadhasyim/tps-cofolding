#!/usr/bin/env python3
"""Three-panel Ramachandran FES: MD | Boltz i.i.d. | OneOPES.

Left:   histogram FES from FAB Zenodo alanine MD (φ/ψ).
Middle: histogram FES from unbiased Boltz i.i.d. samples.
Right:  OneOPES FES from State (kernels) by default — the deposited explore bias.
  Use ``--method reweight`` only for an optional sample-reweighted diagnostic.

MD is shown in the **PLUMED-aligned** frame by default: φ_PLUMED ≈ −φ_mdtraj and
ψ_PLUMED ≈ −ψ_mdtraj on the same ACE–ALA–NME atom labels, so the left panel is
comparable to Boltz / OneOPES (middle and right).

Explore-mode ``FES_from_State`` saturates at a low ε-floor (~1–2 kBT early on).
Unexplored cells (prob ≈ ε) are masked grey. Non-AMARO runs use vmax=8 kBT on
the state panel to match MD / Boltz; AMARO thermal runs auto-scale.

Usage:
  pixi run python scripts/plot_alanine_md_vs_oneopes_2panel.py
  pixi run python scripts/plot_alanine_md_vs_oneopes_2panel.py --method reweight
  pixi run python scripts/plot_alanine_md_vs_oneopes_2panel.py --md-convention mdtraj
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from tps_cofolding.evaluation.tps.oneopes_fes import (
    Replica0Sample,
    ReplicaCVSample,
    compute_samples_reweight_fes_2d,
    filter_replica_samples,
    has_thermal_tempering_metadata,
)
from tps_cofolding.physics.bias.opes_postprocess.fes_state import (
    fes_state_grid_2d,
    meshgrid_2d,
    prob_grid_from_state_cpu,
)
from tps_cofolding.paths import repo_root

PERIOD = 2.0 * math.pi
COMPARE_VMAX_KBT = 8.0  # shared MD / Boltz / non-AMARO OneOPES comparison scale


def _wrap_pi(angles: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sin(angles), np.cos(angles))


def _align_mdtraj_to_plumed(
    phi: np.ndarray,
    psi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Map mdtraj Ramachandran angles to the PLUMED / Boltz sign convention."""
    phi = np.asarray(phi, dtype=np.float64).ravel()
    psi = np.asarray(psi, dtype=np.float64).ravel()
    return _wrap_pi(-phi), _wrap_pi(-psi)


def _load_checkpoint(checkpoint_dir: Path) -> tuple[dict[str, Any], str]:
    latest = checkpoint_dir / "LATEST"
    if not latest.is_file():
        raise FileNotFoundError(f"Missing {latest}")
    gen = latest.read_text(encoding="utf-8").strip()
    state_path = checkpoint_dir / gen / "rank_000" / "state.pt"
    st = torch.load(state_path, map_location="cpu", weights_only=False)
    return st, gen


def _optional_float(item: dict[str, Any], key: str) -> float | None:
    val = item.get(key)
    return float(val) if val is not None else None


def _replica0_samples(st: dict[str, Any]) -> tuple[list[Replica0Sample], int]:
    samples: list[Replica0Sample] = []
    for item in st.get("replica0_samples") or []:
        if isinstance(item, Replica0Sample):
            samples.append(item)
        elif isinstance(item, dict):
            samples.append(
                Replica0Sample(
                    mc_step=int(item["mc_step"]),
                    cv=tuple(float(v) for v in item["cv"]),
                    explore_bias_kbt=float(item["explore_bias_kbt"]),
                    physical_energy=_optional_float(item, "physical_energy"),
                    replica_kbt=_optional_float(item, "replica_kbt"),
                ),
            )
    return samples, int(st.get("completed_round", 0))


def _samples_for_reweight(st: dict[str, Any]) -> tuple[list[ReplicaCVSample], str]:
    """Prefer pooled all-replica samples when thermal metadata is present."""
    all_rows = filter_replica_samples(st.get("all_replica_samples") or [])
    if all_rows and has_thermal_tempering_metadata(all_rows):
        return all_rows, "all replicas (thermal)"
    replica0_rows = filter_replica_samples(st.get("replica0_samples") or [], replica_idx=0)
    if replica0_rows:
        return replica0_rows, "replica 0"
    return [], "none"


def _shared_explore_state_dict(st: dict[str, Any]) -> dict[str, Any]:
    """Return the shared TorchOPESBias ``state_dict`` from the bias graph."""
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


def _hist_fes_phi_psi(
    phi: np.ndarray,
    psi: np.ndarray,
    *,
    n_bins: int,
    smooth_sigma: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Periodic 2D histogram FES in kBT, mintozero; empty bins → NaN."""
    edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    hist, _, _ = np.histogram2d(
        np.asarray(phi, dtype=np.float64).ravel(),
        np.asarray(psi, dtype=np.float64).ravel(),
        bins=[edges, edges],
    )
    hist = hist.T.astype(np.float64)
    if smooth_sigma > 0:
        hist = gaussian_filter(hist, sigma=float(smooth_sigma))
    # Mask bins that are effectively empty before / after smooth.
    supported = hist > max(hist.max() * 1e-6, 1e-12)
    rho = np.where(supported, hist / max(hist.max(), 1e-300), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        fes = np.where(np.isfinite(rho) & (rho > 0), -np.log(np.clip(rho, 1e-300, None)), np.nan)
    if np.isfinite(fes).any():
        fes = fes - np.nanmin(fes)
    return centres, centres, fes


def _md_fes_phi_psi(
    h5: Path,
    pdb: Path,
    *,
    n_bins: int,
    max_frames: int,
    smooth_sigma: float,
    md_convention: str = "plumed_aligned",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, str]:
    import mdtraj
    from openmm.app import PDBFile

    top = mdtraj.Topology.from_openmm(PDBFile(str(pdb)).topology)
    traj = mdtraj.load(str(h5))
    n = min(int(max_frames), int(traj.n_frames))
    traj = mdtraj.Trajectory(traj.xyz[:n], top)
    phi = mdtraj.compute_phi(traj)[1].reshape(-1)
    psi = mdtraj.compute_psi(traj)[1].reshape(-1)
    if md_convention == "plumed_aligned":
        phi, psi = _align_mdtraj_to_plumed(phi, psi)
        subtitle = "PLUMED-aligned (−φ_mdtraj, −ψ_mdtraj)"
    elif md_convention == "mdtraj":
        subtitle = "mdtraj native"
    else:
        raise ValueError(f"unknown md_convention: {md_convention!r}")
    x, y, fes = _hist_fes_phi_psi(phi, psi, n_bins=n_bins, smooth_sigma=smooth_sigma)
    return x, y, fes, n, subtitle


def _iid_fes_phi_psi(
    iid_dir: Path,
    *,
    n_bins: int,
    smooth_sigma: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    phi = np.load(iid_dir / "phi_samples.npy")
    psi = np.load(iid_dir / "psi_samples.npy")
    n = int(min(phi.size, psi.size))
    phi = phi[:n]
    psi = psi[:n]
    x, y, fes = _hist_fes_phi_psi(phi, psi, n_bins=n_bins, smooth_sigma=smooth_sigma)
    return x, y, fes, n


def _oneopes_reweight_fes(
    samples: list[ReplicaCVSample] | list[Replica0Sample],
    *,
    kbt0: float,
    n_bins: int,
    sigma: float,
    burnin_fraction: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    x, y, fes, meta = compute_samples_reweight_fes_2d(
        samples,
        kbt0=float(kbt0),
        n_bins=n_bins,
        sigma=sigma,
        burnin_fraction=burnin_fraction,
        mintozero=True,
    )
    return x, y, fes, meta


def _mask_epsilon_floor(
    fes: np.ndarray,
    bias_state: dict[str, Any],
    axis: np.ndarray,
    *,
    eps_rel: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Mask cells where OPES prob ≈ ε (unexplored explore-mode floor)."""
    flat, shape = meshgrid_2d(axis, axis)
    period = np.asarray(bias_state.get("cv_period") or [PERIOD, PERIOD], dtype=np.float64)
    grid = flat.detach().cpu().numpy() if hasattr(flat, "detach") else np.asarray(flat)
    prob = prob_grid_from_state_cpu(bias_state, grid, period=period).reshape(shape)
    eps = float(bias_state["epsilon"])
    # Supported = KDE contribution meaningfully above ε.
    supported = prob > eps * (1.0 + float(eps_rel))
    out = np.asarray(fes, dtype=np.float64).copy()
    out[~supported] = np.nan
    meta = {
        "epsilon": eps,
        "frac_supported": float(supported.mean()),
        "f_max_supported": float(np.nanmax(out)) if np.isfinite(out).any() else float("nan"),
        "f_max_raw": float(np.nanmax(fes)) if np.isfinite(fes).any() else float("nan"),
    }
    return out, meta


def _oneopes_state_fes(
    bias_state: dict[str, Any],
    *,
    n_bins: int,
    mask_epsilon: bool,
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
    meta: dict[str, Any] = {
        "n_kernels": int(len(kernels)),
        "explore": bool(bias_state.get("explore", False)),
        "biasfactor": bias_state.get("biasfactor"),
        "zed": float(bias_state.get("zed", 0.0)),
        "epsilon": float(bias_state.get("epsilon", 0.0)),
    }
    if mask_epsilon:
        fes, mask_meta = _mask_epsilon_floor(fes, bias_state, axis, eps_rel=eps_rel)
        meta.update(mask_meta)
    else:
        meta["f_max_raw"] = float(np.nanmax(fes)) if np.isfinite(fes).any() else float("nan")
        meta["f_max_supported"] = meta["f_max_raw"]
        meta["frac_supported"] = 1.0
    return axis, axis, np.asarray(fes, dtype=np.float64), meta


def _plot_panel(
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
    im = ax.pcolormesh(
        xx,
        yy,
        fes,
        shading="auto",
        cmap=cmap,
        vmin=0.0,
        vmax=vmax,
    )
    ax.set_xlim(-np.pi, np.pi)
    ax.set_ylim(-np.pi, np.pi)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$\phi$ (rad)")
    ax.set_ylabel(r"$\psi$ (rad)")
    ax.set_title(title, fontsize=10)
    return im


def main(argv: list[str] | None = None) -> int:
    root = repo_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=root / "outputs/oneopes/alanine_1m_cuda1/checkpoints",
    )
    parser.add_argument(
        "--iid-dir",
        type=Path,
        default=root / "outputs/boltz_iid/alanine_cuda1",
        help="Directory with phi_samples.npy / psi_samples.npy",
    )
    parser.add_argument(
        "--method",
        choices=("state", "reweight"),
        default="state",
        help="OneOPES panel estimator (default: state / kernels)",
    )
    parser.add_argument(
        "--md-h5",
        type=Path,
        default=Path(
            "/scratch/mh7373/cofolding-boltzmann/data/external/"
            "alanine_dipeptide_zenodo/train.h5"
        ),
    )
    parser.add_argument(
        "--md-pdb",
        type=Path,
        default=Path(
            "/scratch/mh7373/cofolding-boltzmann/tests/fixtures/alanine_dipeptide.pdb"
        ),
    )
    parser.add_argument(
        "--md-convention",
        choices=("plumed_aligned", "mdtraj"),
        default="plumed_aligned",
        help="MD φ/ψ frame: plumed_aligned (default) negates mdtraj for Boltz axes",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--n-bins", type=int, default=100)
    parser.add_argument("--md-max-frames", type=int, default=200_000)
    parser.add_argument("--md-smooth", type=float, default=1.0)
    parser.add_argument("--iid-smooth", type=float, default=1.0)
    parser.add_argument("--sigma", type=float, default=0.2)
    parser.add_argument("--burnin-fraction", type=float, default=0.1)
    parser.add_argument(
        "--vmax",
        type=float,
        default=8.0,
        help="Color scale max for MD and i.i.d. panels (kBT)",
    )
    parser.add_argument(
        "--state-vmax",
        type=float,
        default=None,
        help="Color scale max for OneOPES state panel; default=auto from supported F",
    )
    parser.add_argument(
        "--reweight-vmax",
        type=float,
        default=None,
        help="Color scale max for OneOPES reweight panel; default=auto from FES",
    )
    parser.add_argument(
        "--no-mask-epsilon",
        action="store_true",
        help="Do not grey-out ε-floor (unexplored) cells on the state panel",
    )
    parser.add_argument(
        "--eps-rel",
        type=float,
        default=1e-3,
        help="Relative threshold above ε to count as supported (state mask)",
    )
    args = parser.parse_args(argv)

    if args.output is None:
        suffix = "state" if args.method == "state" else "reweight"
        args.output = (
            root
            / "outputs/oneopes/alanine_1m_cuda1"
            / f"ramachandran_compare_md_iid_oneopes_{suffix}_3panel.png"
        )

    st, gen = _load_checkpoint(args.checkpoint_dir)
    samples, completed_round = _replica0_samples(st)
    reweight_samples, reweight_label = _samples_for_reweight(st)
    bias_state_for_kbt = None
    try:
        bias_state_for_kbt = _shared_explore_state_dict(st)
    except ValueError:
        pass
    kbt0 = float((bias_state_for_kbt or {}).get("kbt") or 2.4943398)
    thermal_run = has_thermal_tempering_metadata(
        filter_replica_samples(st.get("all_replica_samples") or [])
        or filter_replica_samples(st.get("replica0_samples") or []),
    )

    x_md, y_md, fes_md, n_md, md_subtitle = _md_fes_phi_psi(
        args.md_h5,
        args.md_pdb,
        n_bins=args.n_bins,
        max_frames=args.md_max_frames,
        smooth_sigma=args.md_smooth,
        md_convention=args.md_convention,
    )
    x_iid, y_iid, fes_iid, n_iid = _iid_fes_phi_psi(
        args.iid_dir,
        n_bins=args.n_bins,
        smooth_sigma=args.iid_smooth,
    )

    if args.method == "state":
        bias_state = _shared_explore_state_dict(st)
        x_op, y_op, fes_op, meta = _oneopes_state_fes(
            bias_state,
            n_bins=args.n_bins,
            mask_epsilon=not args.no_mask_epsilon,
            eps_rel=args.eps_rel,
        )
        f_sup = meta.get("f_max_supported", float("nan"))
        if args.state_vmax is not None:
            vmax_op = float(args.state_vmax)
        elif not thermal_run:
            vmax_op = COMPARE_VMAX_KBT
        elif np.isfinite(f_sup) and f_sup > 0:
            # Pad slightly; keep at least 1 kBT so tiny runs don't oversaturate.
            vmax_op = max(1.0, float(math.ceil(f_sup * 20.0) / 20.0))
        else:
            vmax_op = float(args.vmax)
        right_title = (
            f"OneOPES FES from State (kernels)\n"
            f"round={completed_round}  n_kernels={meta['n_kernels']}  "
            f"γ={meta['biasfactor']}  "
            f"supported={100.0 * meta.get('frac_supported', 1.0):.1f}%\n"
            f"ε-floor masked; vmax={vmax_op:.2g} (raw max≈{meta.get('f_max_raw', float('nan')):.2g})"
        )
        print(
            f"OneOPES STATE FES: round={completed_round} gen={gen} "
            f"n_kernels={meta['n_kernels']} zed={meta['zed']:.4g} "
            f"frac_supported={meta.get('frac_supported', float('nan')):.3f} "
            f"f_max_supported={f_sup:.4g} vmax_op={vmax_op:.4g}",
        )
    else:
        if not reweight_samples:
            raise SystemExit(f"No samples for reweighting at round {completed_round}")
        x_op, y_op, fes_op, meta = _oneopes_reweight_fes(
            reweight_samples,
            kbt0=kbt0,
            n_bins=args.n_bins,
            sigma=args.sigma,
            burnin_fraction=args.burnin_fraction,
        )
        f_rw_max = float(np.nanmax(fes_op)) if np.isfinite(fes_op).any() else float("nan")
        if args.reweight_vmax is not None:
            vmax_op = float(args.reweight_vmax)
        elif not thermal_run:
            vmax_op = COMPARE_VMAX_KBT
        elif np.isfinite(f_rw_max) and f_rw_max > 0:
            vmax_op = max(1.0, float(math.ceil(f_rw_max * 20.0) / 20.0))
        else:
            vmax_op = float(args.vmax)
        mode_label = meta.get("reweight_mode", "cv_tempering")
        right_title = (
            f"OneOPES sample reweight ({reweight_label})\n"
            f"round={completed_round}  n={meta['n_used']}  "
            f"ESS={meta['ess']:.1f}  mode={mode_label}\n"
            f"vmax={vmax_op:.2g} (raw max≈{f_rw_max:.2g})"
        )
        print(
            f"OneOPES REWEIGHT FES: round={completed_round} "
            f"n_total={meta['n_total']} n_used={meta['n_used']} "
            f"ESS={meta['ess']:.1f} mode={mode_label} vmax_op={vmax_op:.4g}",
        )

    try:
        cmap = plt.colormaps["viridis"].copy()
    except AttributeError:
        import matplotlib.cm as cm

        cmap = cm.get_cmap("viridis").copy()
    cmap.set_bad(color="#d9d9d9")

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), constrained_layout=True)
    im0 = _plot_panel(
        axes[0],
        x=x_md,
        y=y_md,
        fes=fes_md,
        title=f"MD reference (FAB Zenodo)\n{md_subtitle}\n$n={n_md:,}$",
        vmax=args.vmax,
        cmap=cmap,
    )
    im1 = _plot_panel(
        axes[1],
        x=x_iid,
        y=y_iid,
        fes=fes_iid,
        title=f"Boltz i.i.d. (unbiased)\n$n={n_iid:,}$",
        vmax=args.vmax,
        cmap=cmap,
    )
    im2 = _plot_panel(
        axes[2],
        x=x_op,
        y=y_op,
        fes=fes_op,
        title=right_title,
        vmax=vmax_op,
        cmap=cmap,
    )

    # Shared colorbar for MD + i.i.d.; separate for OneOPES if scale differs.
    cbar01 = fig.colorbar(im1, ax=axes[:2].tolist(), shrink=0.92, pad=0.02)
    cbar01.set_label(r"$F / k_{\mathrm{B}}T$")
    if abs(vmax_op - args.vmax) > 1e-6 or args.method == "state":
        cbar2 = fig.colorbar(im2, ax=axes[2], shrink=0.92, pad=0.02)
        cbar2.set_label(r"$F / k_{\mathrm{B}}T$ (OneOPES)")
    else:
        del im0  # silence unused if single scale
        cbar2 = fig.colorbar(im2, ax=axes[2], shrink=0.92, pad=0.02)
        cbar2.set_label(r"$F / k_{\mathrm{B}}T$")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

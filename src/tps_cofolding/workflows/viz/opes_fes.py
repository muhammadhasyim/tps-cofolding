"""Plot OPES bias and FES surfaces from pool adjoint checkpoints.

GPU hot path: one batched grid evaluation on device, single CPU transfer for matplotlib.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tps_cofolding.physics.bias.opes_postprocess.fes_state import (
    fes_state_grid_2d,
    fes_scale_factor_from_state,
    zed_denominator_from_state,
)

# Re-export for tests and callers
fes_scale_factor = fes_scale_factor_from_state


def target_label(target_key: str) -> str:
    """Short name from a pool target key (Boltz YAML path)."""
    return Path(target_key).stem.replace(".yaml", "")


def cv_axes_from_bias_state(
    bias_state: dict[str, Any],
    *,
    cv_names: tuple[str, str] = ("rmsd", "rg"),
    padding_frac: float = 0.15,
    n_points: int = 80,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build 1D CV axes from kernel centers with fractional padding."""
    kernels = bias_state.get("kernels") or []
    ndim = int(bias_state.get("ndim", 2))
    if not kernels:
        mins = np.array([5.0, 8.0], dtype=np.float64)[:ndim]
        maxs = np.array([12.0, 14.0], dtype=np.float64)[:ndim]
    else:
        centers = np.asarray([k["center"] for k in kernels], dtype=np.float64)
        if centers.ndim == 1:
            centers = centers.reshape(-1, 1)
        mins = centers.min(axis=0)
        maxs = centers.max(axis=0)
        span = (maxs - mins).clip(min=1e-3)
        mins = mins - padding_frac * span
        maxs = maxs + padding_frac * span

    names = list(cv_names[:ndim])
    axes = [np.linspace(float(mins[d]), float(maxs[d]), n_points) for d in range(ndim)]
    if ndim < 2:
        return axes[0], axes[0], names
    return axes[0], axes[1], names


def evaluate_fes_kbt_grid(
    bias_state: dict[str, Any],
    rmsd_axis: np.ndarray,
    rg_axis: np.ndarray,
    *,
    mintozero: bool = True,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """F/kBT grid via GPU-batched kernel sum (one host copy)."""
    return fes_state_grid_2d(
        bias_state, rmsd_axis, rg_axis, device=device, mintozero=mintozero,
    )


def evaluate_v_kbt_grid(
    opes_bias: Any,
    rmsd_axis: np.ndarray,
    rg_axis: np.ndarray,
) -> np.ndarray:
    """V/kBT on 2D grid via :meth:`TorchOPESBias.bias_grid` (batched, one sync)."""
    from tps_cofolding.physics.bias.opes_postprocess.fes_state import meshgrid_2d

    flat, shape = meshgrid_2d(rmsd_axis, rg_axis)
    grid_t = torch.as_tensor(
        flat, device=opes_bias.device, dtype=opes_bias.dtype,
    )
    vkbt = opes_bias.bias_grid(grid_t) / float(opes_bias.kbt)
    return vkbt.detach().cpu().numpy().reshape(shape)


def prob_at_cv_from_state(bias_state: dict[str, Any], cv: np.ndarray) -> float:
    """Scalar prob at one CV (small probe; uses CPU reference)."""
    from tps_cofolding.physics.bias.opes_postprocess.fes_state import (
        prob_grid_from_state_cpu,
    )

    cv = np.asarray(cv, dtype=np.float64).reshape(1, -1)
    return float(prob_grid_from_state_cpu(bias_state, cv)[0])


def cv_axis_1d_from_bias_state(
    bias_state: dict[str, Any],
    *,
    cv_index: int = 0,
    padding_frac: float = 0.15,
    n_points: int = 120,
    axis_range: tuple[float, float] | None = None,
) -> np.ndarray:
    """1-D CV linspace spanning the kernel centers along ``cv_index``."""
    if axis_range is not None:
        return np.linspace(float(axis_range[0]), float(axis_range[1]), n_points)
    kernels = bias_state.get("kernels") or []
    if not kernels:
        return np.linspace(0.0, 1.0, n_points)
    centers = np.asarray([k["center"] for k in kernels], dtype=np.float64)
    if centers.ndim == 1:
        centers = centers.reshape(-1, 1)
    col = centers[:, min(cv_index, centers.shape[1] - 1)]
    lo, hi = float(col.min()), float(col.max())
    span = max(hi - lo, 1e-3)
    return np.linspace(lo - padding_frac * span, hi + padding_frac * span, n_points)


def evaluate_pmf_1d(
    bias_state: dict[str, Any],
    *,
    cv_index: int = 0,
    n_points: int = 120,
    n_marginal_points: int = 80,
    padding_frac: float = 0.15,
    axis_range: tuple[float, float] | None = None,
    mintozero: bool = True,
    device: str | torch.device = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(cv_axis, F/kBT)`` 1-D PMF from an OPES bias ``state_dict``.

    For a 1-D bias the FES is read directly from the kernels.  For a >=2-D bias
    the PMF is the *marginal* free energy along ``cv_index``: the Boltzmann
    factor ``prob(cv, other)`` is integrated over the remaining CV(s) before
    taking ``-sf * log``.  (For ndim > 2 the extra dims are integrated over a
    single shared marginal axis built from their combined kernel-center span.)
    """
    from tps_cofolding.physics.bias.opes_postprocess.fes_state import (
        fes_state_grid,
        prob_grid_from_state,
    )

    ndim = int(bias_state.get("ndim", 1))
    axis = cv_axis_1d_from_bias_state(
        bias_state,
        cv_index=cv_index,
        padding_frac=padding_frac,
        n_points=n_points,
        axis_range=axis_range,
    )

    sf = fes_scale_factor_from_state(bias_state)

    if ndim <= 1:
        grid_t = torch.as_tensor(
            axis.reshape(-1, 1), device=device, dtype=torch.float64,
        )
        fes = fes_state_grid(bias_state, grid_t, mintozero=mintozero)
        return axis, fes.detach().cpu().numpy().astype(np.float64)

    # Marginalize the Boltzmann factor over every CV except ``cv_index``.
    other_indices = [d for d in range(ndim) if d != cv_index]
    other_axis = cv_axis_1d_from_bias_state(
        bias_state,
        cv_index=other_indices[0],
        padding_frac=padding_frac,
        n_points=n_marginal_points,
    )
    n_a, n_o = len(axis), len(other_axis)
    aa, oo = np.meshgrid(axis, other_axis, indexing="ij")  # (n_a, n_o)
    flat = np.zeros((n_a * n_o, ndim), dtype=np.float64)
    flat[:, cv_index] = aa.ravel()
    for d in other_indices:
        flat[:, d] = oo.ravel()
    grid_t = torch.as_tensor(flat, device=device, dtype=torch.float64)
    prob = prob_grid_from_state(bias_state, grid_t).detach().cpu().numpy()
    prob = prob.reshape(n_a, n_o)
    d_other = float(other_axis[1] - other_axis[0]) if n_o > 1 else 1.0
    marginal = prob.sum(axis=1) * d_other
    ref = float(marginal.max()) if mintozero else 1.0
    ref = max(ref, np.finfo(np.float64).tiny)
    fes = (-sf * np.log(np.clip(marginal, np.finfo(np.float64).tiny, None) / ref))
    return axis, fes.astype(np.float64)


def plot_opes_pmf_1d(
    *,
    checkpoint: Path,
    output_dir: Path,
    cv_names: tuple[str, ...] = ("rmsd", "rg"),
    cv_index: int = 0,
    n_points: int = 120,
    device: str | torch.device = "cpu",
) -> list[Path]:
    """Write a 1-D PMF curve (txt + PNG) per target from an adjoint checkpoint.

    Reads ``per_target_opes_state`` (pool) or ``opes_bias_state`` (single
    target).  Read-only diagnostic; no training state is modified.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    biases = load_any_opes_biases_from_checkpoint(checkpoint)
    output_dir.mkdir(parents=True, exist_ok=True)
    cv_label = cv_names[cv_index] if cv_index < len(cv_names) else f"cv{cv_index}"
    written: list[Path] = []

    for target_key, state in sorted(biases.items(), key=lambda kv: target_label(kv[0])):
        label = target_label(target_key)
        axis, fes = evaluate_pmf_1d(
            state, cv_index=cv_index, n_points=n_points, device=device,
        )
        n_kernels = len(state.get("kernels") or [])

        txt_path = output_dir / f"pmf_{label}.txt"
        header = f"{cv_label}\tF_per_kBT  (n_kernels={n_kernels})"
        np.savetxt(txt_path, np.column_stack([axis, fes]), header=header, fmt="%.6g")
        written.append(txt_path)

        fig, ax = plt.subplots(figsize=(5.0, 3.6), constrained_layout=True)
        ax.plot(axis, fes, lw=2.0, color="C0")
        ax.set_xlabel(f"{cv_label} (Å)" if cv_label in ("rmsd", "rg") else cv_label)
        ax.set_ylabel(r"$F/k_{\mathrm{B}}T$")
        ax.set_title(f"{label} 1-D PMF ({n_kernels} kernels)")
        ax.grid(alpha=0.3)
        png_path = output_dir / f"pmf_{label}.png"
        fig.savefig(png_path, dpi=160)
        plt.close(fig)
        written.append(png_path)

    return written


def load_any_opes_biases_from_checkpoint(
    checkpoint: Path,
) -> dict[str, dict[str, Any]]:
    """Return ``{target_key -> bias state}`` for pool or single-target checkpoints."""
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    pool_state = ckpt.get("per_target_opes_state")
    if pool_state and isinstance(pool_state, dict):
        biases = pool_state.get("biases")
        if biases:
            if not isinstance(biases, dict):
                raise ValueError(
                    "per_target_opes_state['biases'] must be a dict, "
                    f"got {type(biases).__name__}"
                )
            return dict(biases)
    single = ckpt.get("opes_bias_state")
    if single:
        return {"single": single}
    raise ValueError(
        f"No opes_bias_state or per_target_opes_state in {checkpoint}; "
        "use an OPES adjoint checkpoint."
    )


def load_pool_biases_from_checkpoint(
    checkpoint: Path,
) -> tuple[dict[str, dict[str, Any]], int]:
    """Return (target_key -> bias state_dict, outer_round index)."""
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    outer_round = int(ckpt.get("outer_round", -1))
    pool_state = ckpt.get("per_target_opes_state")
    if not pool_state or "biases" not in pool_state:
        raise ValueError(
            f"No per_target_opes_state in {checkpoint}; use an FKC+OPES pool checkpoint."
        )
    biases = pool_state["biases"]
    if not isinstance(biases, dict):
        raise ValueError(
            "per_target_opes_state['biases'] must be a dict, "
            f"got {type(biases).__name__}"
        )
    if not biases:
        raise ValueError("Checkpoint has empty OPES biases dict.")
    return dict(biases), outer_round


def plot_opes_bias_landscapes(
    *,
    checkpoint: Path,
    output: Path,
    cv_names: tuple[str, str] = ("rmsd", "rg"),
    n_points: int = 80,
    per_target_dir: Path | None = None,
    show_neg_bias: bool = False,
    surface: str = "fes",
    device: str | torch.device = "cpu",
) -> Path:
    """Plot 4×N grid of F/kBT and/or V/kBT for all targets in a pool checkpoint."""
    from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias

    biases, outer_round = load_pool_biases_from_checkpoint(checkpoint)
    targets = sorted(biases.keys(), key=target_label)
    n = len(targets)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    surface = surface.lower()
    if surface not in ("fes", "bias", "both"):
        raise ValueError(f"surface must be fes, bias, or both; got {surface!r}")

    ncols = 4
    nrows = int(math.ceil(n / ncols))
    row_mult = 2 if surface == "both" else 1
    fig, axes = plt.subplots(
        nrows * row_mult,
        ncols,
        figsize=(4.2 * ncols, 3.6 * nrows * row_mult),
        constrained_layout=True,
        squeeze=False,
    )
    bias_cbar = r"$-V/k_{\mathrm{B}}T$" if show_neg_bias else r"$V/k_{\mathrm{B}}T$"
    fes_cbar = r"$F/k_{\mathrm{B}}T$"

    if per_target_dir is not None:
        per_target_dir.mkdir(parents=True, exist_ok=True)

    for t_idx, target_key in enumerate(targets):
        state = biases[target_key]
        rmsd_ax, rg_ax, names = cv_axes_from_bias_state(
            state, cv_names=cv_names, n_points=n_points,
        )
        xx, yy = np.meshgrid(rmsd_ax, rg_ax)
        kernels = state.get("kernels") or []
        centers = None
        if kernels:
            centers = np.asarray([k["center"] for k in kernels], dtype=np.float64)
            if centers.ndim == 1:
                centers = centers.reshape(-1, 1)

        label = target_label(target_key)
        col = t_idx % ncols
        base_row = (t_idx // ncols) * row_mult

        panels: list[tuple[int, np.ndarray, str]] = []
        if surface in ("fes", "both"):
            panels.append((
                base_row,
                evaluate_fes_kbt_grid(state, rmsd_ax, rg_ax, device=device),
                fes_cbar,
            ))
        if surface in ("bias", "both"):
            bias = TorchOPESBias.from_state_dict(
                state, device=device, dtype=torch.float64,
            )
            vkbt = evaluate_v_kbt_grid(bias, rmsd_ax, rg_ax)
            if show_neg_bias:
                vkbt = -vkbt
            row = base_row + (1 if surface == "both" else 0)
            panels.append((row, vkbt, bias_cbar))

        for row, grid, cbar_label in panels:
            ax = axes[row, col]
            cf = ax.contourf(xx, yy, grid, levels=24, cmap="viridis")
            fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04, label=cbar_label)
            if centers is not None and centers.shape[1] >= 2:
                ax.scatter(
                    centers[:, 0],
                    centers[:, 1],
                    s=8,
                    c="white",
                    edgecolors="k",
                    linewidths=0.3,
                    alpha=0.85,
                )
            kind = "FES" if cbar_label == fes_cbar else "bias"
            ax.set_title(f"{label} ({kind})\n({len(kernels)} kernels)", fontsize=9)
            xlab = names[0] if names else "cv0"
            ylab = names[1] if len(names) > 1 else "cv1"
            ax.set_xlabel(f"{xlab} (Å)" if xlab in ("rmsd", "rg") else xlab)
            ax.set_ylabel(f"{ylab} (Å)" if ylab in ("rmsd", "rg") else ylab)

            if per_target_dir is not None:
                suffix = "fes" if kind == "FES" else "bias"
                solo_path = per_target_dir / f"{label}_opes_{suffix}.png"
                _save_single_target_panel(
                    rmsd_ax, rg_ax, grid, centers,
                    names, f"{label} ({kind})", len(kernels), solo_path, cbar_label,
                )

    for t_idx in range(len(targets), nrows * ncols):
        col = t_idx % ncols
        base_row = (t_idx // ncols) * row_mult
        for r in range(row_mult):
            axes[base_row + r, col].set_visible(False)

    any_explore = any(bool(biases[k].get("explore", False)) for k in targets)
    if surface == "bias":
        mode_note = "explore bias V/kBT (FKC: b=-V/kBT)" if any_explore else "OPES bias V/kBT"
        title_prefix = "OPES bias potential"
    elif surface == "fes":
        mode_note = (
            "FES from kernels (PLUMED FES_from_State; explore sf=γ)"
            if any_explore
            else "FES from kernels (PLUMED FES_from_State)"
        )
        title_prefix = "OPES FES estimate"
    else:
        mode_note = "FES (kernels) + bias V/kBT"
        title_prefix = "OPES FES and bias"
    title = (
        f"{title_prefix} — {checkpoint.name}\n"
        f"outer_round={outer_round + 1}  |  n_targets={n}  |  {mode_note}"
    )
    fig.suptitle(title, fontsize=11)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output


def _save_single_target_panel(
    rmsd_ax: np.ndarray,
    rg_ax: np.ndarray,
    vkbt: np.ndarray,
    centers: np.ndarray | None,
    names: list[str],
    label: str,
    n_kernels: int,
    path: Path,
    cbar_label: str,
) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.5, 4.0), constrained_layout=True)
    xx, yy = np.meshgrid(rmsd_ax, rg_ax)
    cf = ax.contourf(xx, yy, vkbt, levels=24, cmap="viridis")
    fig.colorbar(cf, ax=ax, label=cbar_label)
    if centers is not None and centers.shape[1] >= 2:
        ax.scatter(
            centers[:, 0], centers[:, 1],
            s=12, c="white", edgecolors="k", linewidths=0.4,
        )
    ax.set_title(f"{label} ({n_kernels} kernels)")
    xlab = names[0] if names else "cv0"
    ylab = names[1] if len(names) > 1 else "cv1"
    ax.set_xlabel(f"{xlab} (Å)" if xlab in ("rmsd", "rg") else xlab)
    ax.set_ylabel(f"{ylab} (Å)" if ylab in ("rmsd", "rg") else ylab)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--checkpoint", "-c", type=Path, required=True,
        help="Adjoint checkpoint with per_target_opes_state.",
    )
    ap.add_argument(
        "-o", "--output", type=Path, default=None,
        help="Output PNG (default: outputs/adjoint_sde/<ckpt_stem>_opes_fes.png).",
    )
    ap.add_argument("--n-points", type=int, default=80, help="Grid points per CV axis.")
    ap.add_argument(
        "--cv-names", nargs=2, default=("rmsd", "rg"), metavar=("CV0", "CV1"),
    )
    ap.add_argument(
        "--per-target-dir", type=Path, default=None,
        help="Also write one PNG per target into this directory.",
    )
    ap.add_argument(
        "--show-neg-bias", action="store_true",
        help="Plot -V/kBT (exploration drive) instead of V/kBT.",
    )
    ap.add_argument(
        "--surface",
        choices=("fes", "bias", "both"),
        default="fes",
        help="Plot F/kBT from kernels (PLUMED FES_from_State), V/kBT bias, or both.",
    )
    ap.add_argument(
        "--device", type=str, default="cpu",
        help="Torch device for batched FES/bias grids (e.g. cuda:0).",
    )
    args = ap.parse_args(argv)

    out = args.output
    if out is None:
        out = Path("outputs/adjoint_sde") / f"{args.checkpoint.stem}_opes_fes.png"

    path = plot_opes_bias_landscapes(
        checkpoint=args.checkpoint,
        output=out,
        cv_names=(str(args.cv_names[0]), str(args.cv_names[1])),
        n_points=int(args.n_points),
        per_target_dir=args.per_target_dir,
        show_neg_bias=bool(args.show_neg_bias),
        surface=str(args.surface),
        device=args.device,
    )
    print(f"Wrote {path.resolve()}")


def pmf_main(argv: list[str] | None = None) -> None:
    """CLI entry for 1-D PMF-from-checkpoint diagnostic (``plot opes-pmf``)."""
    import argparse

    ap = argparse.ArgumentParser(
        description="Write 1-D PMF (F/kBT) curves per target from an OPES checkpoint.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--checkpoint", "-c", type=Path, required=True,
        help="Adjoint checkpoint with opes_bias_state or per_target_opes_state.",
    )
    ap.add_argument(
        "-o", "--output-dir", type=Path, default=None,
        help="Directory for pmf_<target>.txt/.png (default: outputs/adjoint_sde/<stem>_pmf).",
    )
    ap.add_argument("--n-points", type=int, default=120, help="Points along the CV axis.")
    ap.add_argument(
        "--cv-names", nargs="+", default=("rmsd", "rg"),
        help="CV names (ordered as the bias dims).",
    )
    ap.add_argument(
        "--cv-index", type=int, default=0,
        help="Index of the CV to plot the PMF along (others are marginalized).",
    )
    ap.add_argument("--device", type=str, default="cpu", help="Torch device for grids.")
    args = ap.parse_args(argv)

    out_dir = args.output_dir
    if out_dir is None:
        out_dir = Path("outputs/adjoint_sde") / f"{args.checkpoint.stem}_pmf"

    written = plot_opes_pmf_1d(
        checkpoint=args.checkpoint,
        output_dir=out_dir,
        cv_names=tuple(str(c) for c in args.cv_names),
        cv_index=int(args.cv_index),
        n_points=int(args.n_points),
        device=args.device,
    )
    for path in written:
        print(f"Wrote {path.resolve()}")


if __name__ == "__main__":
    main()

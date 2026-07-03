#!/usr/bin/env python3
"""Export and plot Boltz-2 chignolin terminal structure (vanilla campaign settings)."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from tps_cofolding.config.yaml_config import load_yaml
from tps_cofolding.core.inference.boltz_eval_session import build_boltz_eval_session
from tps_cofolding.evaluation.chignolin_hill_cvs import (
    atom_keys_from_boltz_bundle,
    make_chignolin_hill_cv_fn,
    native_hill_cv,
    resolve_chignolin_hill_indices,
)
from tps_cofolding.evaluation.tps.backend_setup import build_eval_tps_kernel, resolve_cli_backend
from tps_cofolding.io.boltz_npz_export import coords_centered_for_pdb_export, load_topo
from tps_cofolding.physics.openmm.boltz_pdb import boltz_coords_to_pdb_string


def _resolve_n_sde(cfg: dict) -> int:
    sys_cfg = cfg.get("system") or {}
    rollout = cfg.get("rollout") or {}
    return min(
        int(sys_cfg.get("diffusion_steps", 200)),
        int(rollout.get("n_sde_steps", 200)),
    )


def _terminal_coords(path) -> np.ndarray:
    term = path.terminal.detach().cpu().numpy()
    if term.ndim == 3:
        term = term[0]
    return term.astype(np.float64)


def _write_pdb(coords: np.ndarray, topo_npz: Path, out_pdb: Path, *, n_real: int) -> None:
    structure, n_struct = load_topo(topo_npz)
    fc = coords[:n_struct]
    fc, com = coords_centered_for_pdb_export(fc)
    pdb = boltz_coords_to_pdb_string(structure, n_struct, fc)
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    remark = f"REMARK   1 COM shift (Å): {com[0]:.3f} {com[1]:.3f} {com[2]:.3f}\n"
    out_pdb.write_text(remark + pdb)


def _plot_structure(
    coords: np.ndarray,
    *,
    hill_indices,
    native_cv: tuple[float, float],
    cv_terminal: tuple[float, float],
    out_png: Path,
    n_real: int,
) -> None:
    xyz = coords[:n_real]

    fig = plt.figure(figsize=(12, 5), layout="constrained")
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax2d = fig.add_subplot(1, 2, 2)

    pts = xyz
    ax3d.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c="#4C72B0", s=8, alpha=0.5, depthshade=True)

    hi = hill_indices
    labels = ["Asp3 N", "Gly7 O", "Thr8 O"]
    idxs = [hi.asp3_n, hi.gly7_o, hi.thr8_o]
    colors = ["#C44E52", "#55A868", "#8172B3"]
    for i, lab, col in zip(idxs, labels, colors, strict=True):
        p = xyz[i]
        ax3d.scatter(*p, c=col, s=80, label=lab, edgecolors="k", linewidths=0.4)
        ax2d.scatter(p[0], p[1], c=col, s=80, label=lab, edgecolors="k", linewidths=0.4)

    p1, p2, p3 = xyz[hi.asp3_n], xyz[hi.gly7_o], xyz[hi.thr8_o]
    for a, b, col in ((p1, p2, "#DD8452"), (p1, p3, "#937860")):
        ax3d.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]], c=col, lw=2)
        ax2d.plot([a[0], b[0]], [a[1], b[1]], c=col, lw=2)

    ax3d.set_xlabel("x (Å)")
    ax3d.set_ylabel("y (Å)")
    ax3d.set_zlabel("z (Å)")
    ax3d.set_title("Boltz-2 terminal (heavy atoms)")
    ax3d.legend(loc="upper left", fontsize=8)

    ax2d.set_xlabel("x (Å)")
    ax2d.set_ylabel("y (Å)")
    ax2d.set_title("XY projection + Hill CV distances")
    ax2d.legend(loc="upper right", fontsize=8)
    ax2d.set_aspect("equal", adjustable="box")
    ax2d.text(
        0.02,
        0.02,
        f"CV1 Asp3N–Gly7O: {cv_terminal[0]:.2f} Å\n"
        f"CV2 Asp3N–Thr8O: {cv_terminal[1]:.2f} Å\n"
        f"(native ref: {native_cv[0]:.2f}, {native_cv[1]:.2f} Å)",
        transform=ax2d.transAxes,
        fontsize=8,
        va="bottom",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--yaml",
        type=Path,
        default=Path("data/campaigns/eval/chignolin_hill_boltz_amaro.yaml"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/chignolin_hill_fes/boltz2_amaro/viz"),
    )
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    cfg = load_yaml(args.yaml.resolve())
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    session = build_boltz_eval_session(
        args.yaml.resolve(),
        out_dir=out,
        device=args.device,
        cfg=cfg,
    )
    n_sde = _resolve_n_sde(cfg)
    kernel = build_eval_tps_kernel(session, resolve_cli_backend(backend="boltz2"), n_sde_steps=n_sde)
    path = kernel.generate_path(batch_size=1)
    coords = _terminal_coords(path)

    topo_npz = session.bundle.topo_npz
    if topo_npz is None or not Path(topo_npz).is_file():
        raise FileNotFoundError(f"Boltz topology NPZ missing: {topo_npz}")

    atom_keys = atom_keys_from_boltz_bundle(session.bundle)
    cv_fn, _, hill_indices = make_chignolin_hill_cv_fn(atom_keys)
    cv_t = cv_fn(path.terminal).detach().cpu().numpy().reshape(-1)
    native_cv = native_hill_cv(coords, hill_indices)

    pdb_path = out / "chignolin_boltz2_terminal.pdb"
    png_path = out / "chignolin_boltz2_terminal.png"
    _write_pdb(coords, Path(topo_npz), pdb_path, n_real=session.n_real)
    _plot_structure(
        coords,
        hill_indices=hill_indices,
        native_cv=(float(native_cv[0]), float(native_cv[1])),
        cv_terminal=(float(cv_t[0]), float(cv_t[1])),
        out_png=png_path,
        n_real=session.n_real,
    )
    print(f"Wrote {pdb_path}")
    print(f"Wrote {png_path}")
    print(f"n_sde_steps={n_sde} n_real={session.n_real} CV={cv_t.tolist()}")


if __name__ == "__main__":
    main()

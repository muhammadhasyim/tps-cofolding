#!/usr/bin/env python3
"""FES from OPES kernel STATE / checkpoint (PLUMED FES_from_State parity)."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.bias.opes_postprocess.fes_state import fes_state_grid_2d
from tps_cofolding.physics.bias.opes_postprocess.state_io import load_plumed_state


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--state", "-f", type=Path, default=None,
        help="PLUMED STATE file.",
    )
    ap.add_argument(
        "--checkpoint", "-c", type=Path, default=None,
        help="Adjoint checkpoint (single target or use --target-key).",
    )
    ap.add_argument("--target-key", type=str, default=None)
    ap.add_argument("-o", "--outfile", type=Path, default=Path("fes.dat"))
    kt = ap.add_mutually_exclusive_group(required=True)
    kt.add_argument("--kt", type=float)
    kt.add_argument("--temp", type=float, help="Kelvin; kBT in kJ/mol")
    ap.add_argument("--min", dest="grid_min", type=str)
    ap.add_argument("--max", dest="grid_max", type=str)
    ap.add_argument("--bin", dest="grid_bin", type=str, default="100,100")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--nomintozero", action="store_true")
    args = ap.parse_args(argv)

    kbt = args.kt if args.kt is not None else args.temp * 0.0083144621

    if args.checkpoint is not None:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        pool = ckpt.get("per_target_opes_state")
        if pool and isinstance(pool, dict) and pool.get("biases"):
            biases = pool["biases"]
            if args.target_key:
                state = biases[args.target_key]
            elif len(biases) == 1:
                state = next(iter(biases.values()))
            else:
                raise SystemExit("Pass --target-key for multi-target checkpoints.")
        elif ckpt.get("opes_bias_state"):
            state = ckpt["opes_bias_state"]
        else:
            raise SystemExit(
                "Checkpoint has no opes_bias_state or per_target_opes_state."
            )
        bias = TorchOPESBias.from_state_dict(
            state, device=args.device, dtype=torch.float64,
        )
    elif args.state is not None:
        bias = TorchOPESBias.from_state_dict(
            load_plumed_state(args.state), device=args.device, dtype=torch.float64,
        )
    else:
        raise SystemExit("Provide --state or --checkpoint.")

    bins = [int(x) + 1 for x in args.grid_bin.split(",")]
    if bias.ndim == 1:
        bins = bins[:1]
    centers = bias._active_centers().detach().cpu().numpy() if bias.n_kernels else None
    if args.grid_min is None:
        ax0 = (
            float(centers[:, 0].min()) - 1.0
            if centers is not None
            else 0.0
        )
        ax1 = (
            float(centers[:, 1].min()) - 1.0
            if centers is not None and bias.ndim > 1
            else ax0
        )
    else:
        parts = args.grid_min.split(",")
        ax0 = float(parts[0])
        ax1 = float(parts[1]) if len(parts) > 1 else ax0
    if args.grid_max is None:
        ax0_hi = float(centers[:, 0].max()) + 1.0 if centers is not None else 1.0
        ax1_hi = (
            float(centers[:, 1].max()) + 1.0
            if centers is not None and bias.ndim > 1
            else ax0_hi
        )
    else:
        parts = args.grid_max.split(",")
        ax0_hi = float(parts[0])
        ax1_hi = float(parts[1]) if len(parts) > 1 else ax0_hi

    rmsd_ax = np.linspace(ax0, ax0_hi, bins[0])
    if bias.ndim >= 2:
        rg_ax = np.linspace(ax1, ax1_hi, bins[1] if len(bins) > 1 else bins[0])
        fes_kbt = fes_state_grid_2d(
            bias, rmsd_ax, rg_ax, device=args.device, mintozero=not args.nomintozero,
        )
        fes = fes_kbt * kbt
        with args.outfile.open("w", encoding="utf-8") as out:
            out.write("#! FIELDS rmsd rg file.free\n")
            for i, y in enumerate(rg_ax):
                for j, x in enumerate(rmsd_ax):
                    out.write(f"{x:12.6f} {y:12.6f} {fes[i, j]:12.6f}\n")
                out.write("\n")
    else:
        fes_kbt = fes_state_grid_2d(
            bias, rmsd_ax, rmsd_ax, device=args.device, mintozero=not args.nomintozero,
        ).ravel()
        fes = fes_kbt * kbt
        with args.outfile.open("w", encoding="utf-8") as out:
            out.write("#! FIELDS cv0 file.free\n")
            for x, val in zip(rmsd_ax, fes):
                out.write(f"{x:12.6f} {val:12.6f}\n")
    print(f"Wrote {args.outfile.resolve()}")


if __name__ == "__main__":
    main()

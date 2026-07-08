#!/usr/bin/env python3
"""Generate committed OPES parity golden fixtures from live PLUMED."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from tests.parity.opes_parity_utils import (  # noqa: E402
    GOLDEN_DIR,
    bias_grid_plumed,
    build_plumed_bias,
    build_torch_bias,
    default_scenarios,
    drive_cv_stream_plumed,
    drive_cv_stream_torch,
    golden_path,
    kernel_arrays_torch,
    make_bias_grid_1d,
    save_golden,
    scalars_torch,
)
from tests.plumed_helpers import opes_available  # noqa: E402


def _generate_one(scenario_name: str | None, out_dir: Path) -> list[Path]:
    if not opes_available():
        print("PLUMED/Opes.so not available; cannot generate goldens.", file=sys.stderr)
        return []

    written: list[Path] = []
    scenarios = default_scenarios()
    if scenario_name is not None:
        scenarios = [s for s in scenarios if s.name == scenario_name]
        if not scenarios:
            raise SystemExit(f"Unknown scenario {scenario_name!r}")

    for scenario in scenarios:
        with tempfile.TemporaryDirectory(prefix=f"opes_parity_{scenario.name}_") as tmp:
            work = Path(tmp)

            torch_bias = build_torch_bias(scenario)
            drive_cv_stream_torch(torch_bias, scenario)

            with build_plumed_bias(scenario, work) as plumed_bias:
                drive_cv_stream_plumed(plumed_bias, scenario)
                if scenario.ndim == 1:
                    grid = make_bias_grid_1d(0.05, 0.45, 41)
                else:
                    import torch

                    xs = torch.linspace(0.2, 0.8, 15)
                    ys = torch.linspace(0.7, 1.3, 15)
                    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
                    grid = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1)
                bias_grid = bias_grid_plumed(plumed_bias, grid)
                plumed_bias.save_state(work / "STATE")
                kernels_copy = work / "KERNELS_export"
                plumed_bias.export_kernels(kernels_copy)

            tk = kernel_arrays_torch(torch_bias)
            payload = {
                "bias_grid": bias_grid,
                "grid": grid.detach().cpu().numpy() if hasattr(grid, "detach") else np.asarray(grid),
                "kernels_centers": tk["centers"],
                "kernels_sigmas": tk["sigmas"],
                "kernels_heights": tk["heights"],
                "cv_stream": np.asarray(scenario.cv_stream, dtype=np.float64),
            }
            path = save_golden(
                scenario,
                {
                    **payload,
                    "scalars": scalars_torch(torch_bias),
                    "config": {
                        "name": scenario.name,
                        "ndim": scenario.ndim,
                        "kbt": scenario.kbt,
                        "barrier": scenario.barrier,
                        "biasfactor": scenario.biasfactor,
                        "explore": scenario.explore,
                    },
                },
                out_dir / f"{scenario.name}.npz",
            )
            written.append(path)
            print(f"Wrote {path}")
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", type=str, default=None, help="Single scenario name")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=GOLDEN_DIR,
        help="Output directory for .npz goldens",
    )
    args = parser.parse_args(argv)
    paths = _generate_one(args.scenario, args.out_dir)
    return 0 if paths or not opes_available() else 1


if __name__ == "__main__":
    raise SystemExit(main())

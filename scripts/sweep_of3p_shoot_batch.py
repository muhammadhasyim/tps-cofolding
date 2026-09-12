#!/usr/bin/env python
"""Sweep the OF3p cross-replica shoot batch and size the ConforNet ladder.

``n_sde_steps`` is fixed at 200 by the convergence gate, so the only lever left
for throughput is how many walkers share one denoiser call. This runs
``bench_oneopes_round.py`` once per batch size in a fresh process -- a single
process would carry the previous size's allocator arena into the next
measurement, and peak VRAM is half the answer here -- then reports round time,
peak VRAM, and the 10,000-round projection that decides the rung count.

An OOM is a result, not a failure: it brackets the batch size from above. The
sweep records it and continues.

Usage::

    pixi run -e of3p python scripts/sweep_of3p_shoot_batch.py \
        --yaml data/campaigns/studies/ablation_5x11/oneopes_confornets_PF0708_opes_composite_pt_metad.yaml \
        --batches 8 16 32 74 148 --report-dir outputs/profile/of3p_pf0708

    pixi run python scripts/sweep_of3p_shoot_batch.py report \
        --report-dir outputs/profile/of3p_pf0708
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger("of3p_sweep")

#: PF0708 composite cell. The composite arm is the most expensive of the five
#: methods, so sizing against it keeps the other four inside the same budget.
DEFAULT_YAML = Path(
    "data/campaigns/studies/ablation_5x11/"
    "oneopes_confornets_PF0708_opes_composite_pt_metad.yaml",
)
DEFAULT_BATCHES = (8, 16, 32, 74, 148)
DEFAULT_REPORT_DIR = Path("outputs/profile/of3p_pf0708")

#: Campaign round budget. Sets what a per-round cost means in wall-clock terms.
CAMPAIGN_ROUNDS = 10_000

#: gpu48 wall limit in hours. A cell slower than this per 10k rounds needs
#: resubmission, which is supported but worth knowing about before launch.
QOS_WALL_HOURS = 47.0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        nargs="?",
        default="sweep",
        choices=("sweep", "report"),
        help="sweep runs the benchmarks; report re-tabulates existing results",
    )
    parser.add_argument("--yaml", type=Path, default=DEFAULT_YAML)
    parser.add_argument(
        "--batches",
        type=int,
        nargs="+",
        default=list(DEFAULT_BATCHES),
        help="TPS_CROSS_REPLICA_SHOOT_BATCH values to try, ascending",
    )
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--rounds", type=int, default=5, help="measured rounds")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--pixi-env", default="of3p")
    return parser.parse_args(argv)


def _cell_dir(report_dir: Path, batch: int) -> Path:
    return report_dir / f"shoot_batch_{batch:04d}"


def run_one(args: argparse.Namespace, batch: int) -> dict[str, Any]:
    """Benchmark one batch size in a fresh process.

    Parameters
    ----------
    args
        Parsed CLI namespace.
    batch
        ``TPS_CROSS_REPLICA_SHOOT_BATCH`` value (walkers per denoiser call).

    Returns
    -------
    dict
        Row with ``shoot_batch`` plus either the benchmark summary fields or an
        ``error`` describing why the size is unusable.
    """
    out_dir = _cell_dir(args.report_dir, batch)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["TPS_CROSS_REPLICA_SHOOT_BATCH"] = str(batch)
    env.setdefault("TPS_PHASE_TIMING", "1")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    cmd = [
        "pixi", "run", "--frozen", "-e", args.pixi_env, "python",
        "scripts/bench_oneopes_round.py",
        "--yaml", str(args.yaml),
        "--rounds", str(args.rounds),
        "--warmup", str(args.warmup),
        "--device", args.device,
        "--report-dir", str(out_dir),
        "--no-trace",
    ]
    logger.info("shoot_batch=%d: %s", batch, " ".join(cmd))
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    (out_dir / "stdout.txt").write_text(proc.stdout, encoding="utf-8")
    (out_dir / "stderr.txt").write_text(proc.stderr, encoding="utf-8")

    summary_path = out_dir / "summary.json"
    if proc.returncode != 0 or not summary_path.is_file():
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()
        reason = "out of memory" if _looks_like_oom(proc) else "failed"
        logger.warning("shoot_batch=%d %s (rc=%d)", batch, reason, proc.returncode)
        return {
            "shoot_batch": batch,
            "error": reason,
            "returncode": proc.returncode,
            "tail": tail[-3:],
        }
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return {
        "shoot_batch": batch,
        "wall_ms_per_round": summary["wall_ms_per_round"],
        "device_ms_per_round": summary["device_ms_per_round"],
        "gpu_busy_fraction": summary["gpu_busy_fraction"],
        "peak_alloc_gib": summary["peak_alloc_gib"],
        "peak_reserved_gib": summary["peak_reserved_gib"],
        "kernels_per_round": summary["kernels_per_round"],
    }


def _looks_like_oom(proc: subprocess.CompletedProcess[str]) -> bool:
    blob = f"{proc.stdout}\n{proc.stderr}".lower()
    return "out of memory" in blob or "cuda oom" in blob


def campaign_hours(wall_ms_per_round: float, rounds: int = CAMPAIGN_ROUNDS) -> float:
    """Wall-clock hours for ``rounds`` at a measured per-round cost."""
    return wall_ms_per_round * rounds / 1000.0 / 3600.0


def print_table(rows: list[dict[str, Any]]) -> None:
    header = (
        f"{'batch':>6} {'wall ms':>9} {'device ms':>10} {'busy':>6} "
        f"{'peak GiB':>9} {'resv GiB':>9} {'10k rounds (h)':>15} {'wall fits':>10}"
    )
    print(f"\nOF3p shoot-batch sweep, {CAMPAIGN_ROUNDS} rounds at 200 SDE steps")
    print(header)
    print("-" * len(header))
    for row in rows:
        if "error" in row:
            print(f"{row['shoot_batch']:6d} {row['error']:>9}")
            continue
        hours = campaign_hours(float(row["wall_ms_per_round"]))
        fits = "yes" if hours <= QOS_WALL_HOURS else f"{hours / QOS_WALL_HOURS:.1f}x over"
        print(
            f"{row['shoot_batch']:6d} {row['wall_ms_per_round']:9.1f} "
            f"{row['device_ms_per_round']:10.1f} {row['gpu_busy_fraction']:6.3f} "
            f"{row['peak_alloc_gib']:9.2f} {row['peak_reserved_gib']:9.2f} "
            f"{hours:15.1f} {fits:>10}",
        )


def recommend(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Largest batch that ran, which is the one that amortizes the trunk best.

    Batching walkers into one denoiser call is the only throughput lever left
    once ``n_sde_steps`` is fixed, and the trunk cost per call is nearly
    independent of batch until VRAM runs out. So the answer is the top of the
    range that did not OOM, unless a smaller size is actually faster per round.
    """
    usable = [row for row in rows if "error" not in row]
    if not usable:
        return None
    return min(usable, key=lambda row: float(row["wall_ms_per_round"]))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args.report_dir.mkdir(parents=True, exist_ok=True)
    rows_path = args.report_dir / "shoot_batch_sweep.json"

    if args.mode == "sweep":
        if not args.yaml.is_file():
            raise SystemExit(f"missing campaign YAML: {args.yaml}")
        rows: list[dict[str, Any]] = []
        for batch in sorted(args.batches):
            rows.append(run_one(args, batch))
            rows_path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    else:
        if not rows_path.is_file():
            raise SystemExit(f"no sweep results at {rows_path}; run the sweep first")
        rows = json.loads(rows_path.read_text(encoding="utf-8"))

    print_table(rows)
    best = recommend(rows)
    if best is None:
        logger.error("every batch size failed; nothing to recommend")
        return 1
    hours = campaign_hours(float(best["wall_ms_per_round"]))
    print(
        f"\nrecommended shoot_batch={best['shoot_batch']}: "
        f"{best['wall_ms_per_round']:.1f} ms/round, "
        f"{best['peak_alloc_gib']:.2f} GiB peak, "
        f"{hours:.1f} h per {CAMPAIGN_ROUNDS} rounds",
    )
    print(f"wrote {rows_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

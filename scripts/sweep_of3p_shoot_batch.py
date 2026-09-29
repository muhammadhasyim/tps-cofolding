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
import contextlib
import gc
import io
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

#: Prefer batches that keep the denoiser busy. Below this, nvidia-smi util
#: on a wrap node can fall under the 75% keep-alive floor.
BUSY_FRACTION_FLOOR = 0.85

#: Treat wall time within this relative band of the fastest saturated batch
#: as a non-regression so we can take the larger (more saturating) size.
WALL_REGRESSION_TOL = 0.05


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
    parser.add_argument(
        "--rounds", type=int, default=2, help="measured sizing rounds (default 2)",
    )
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument(
        "--confirm-rounds",
        type=int,
        default=5,
        help="measured rounds for the final selected batch (default 5)",
    )
    parser.add_argument(
        "--confirm-warmup",
        type=int,
        default=3,
        help="warmup rounds for the final selected batch (default 3)",
    )
    parser.add_argument(
        "--no-confirm-best",
        action="store_true",
        help="skip the longer confirmation run of the selected batch",
    )
    parser.add_argument(
        "--in-process",
        action="store_true",
        help=(
            "reuse one loaded OF3p trunk across batch sizes; CUDA OOM candidates "
            "are retried in an isolated subprocess"
        ),
    )
    parser.add_argument(
        "--compile-mode",
        choices=("eager", "compiled", "campaign"),
        default="eager",
        help=(
            "OF3p denoiser mode for the sweep; eager is the measured-safe "
            "default, compiled enables fp32 torch.compile (default eager)"
        ),
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--pixi-env", default="of3p")
    return parser.parse_args(argv)


def _cell_dir(report_dir: Path, batch: int) -> Path:
    return report_dir / f"shoot_batch_{batch:04d}"


def _benchmark_command(
    args: argparse.Namespace,
    *,
    batch: int,
    out_dir: Path,
    rounds: int | None = None,
    warmup: int | None = None,
) -> list[str]:
    """Build the profiler-free benchmark command for one candidate batch."""
    del batch
    return [
        "pixi", "run", "--frozen", "-e", args.pixi_env, "python",
        "scripts/bench_oneopes_round.py",
        "--yaml", str(args.yaml),
        "--rounds", str(args.rounds if rounds is None else rounds),
        "--warmup", str(args.warmup if warmup is None else warmup),
        "--device", args.device,
        "--report-dir", str(out_dir),
        "--collect-replica0-interval", "10",
        "--structure-dump-interval", str(
            (args.rounds if rounds is None else rounds)
            + (args.warmup if warmup is None else warmup)
            + 1
        ),
        "--no-profiler",
        "--no-trace",
    ]


def _benchmark_environment(
    args: argparse.Namespace,
    *,
    batch: int,
) -> dict[str, str]:
    """Environment contract for a stable candidate batch shape."""
    compile_flag = {
        "eager": "0",
        "compiled": "1",
        "campaign": "",
    }[args.compile_mode]
    # Campaign YAMLs already request reduce-overhead compile; pad so the
    # captured graph matches production ``TPS_COMPILE_BATCH_PAD``.
    pad_batch = args.compile_mode in {"compiled", "campaign"}
    return {
        "TPS_CROSS_REPLICA_SHOOT_BATCH": str(batch),
        # Padding only helps a compiled graph. Eager padding wastes FLOPs.
        "TPS_COMPILE_BATCH_PAD": str(batch) if pad_batch else "",
        "TPS_COMPILE_BATCH_BUCKETS": "4",
        "TPS_OF3P_COMPILE": compile_flag,
        "TPS_PHASE_TIMING": "1",
        "TPS_ASYNC_CHECKPOINT": "1",
        "PYTORCH_CUDA_ALLOC_CONF": os.environ.get(
            "PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True",
        ),
    }


@contextlib.contextmanager
def _temporary_environment(updates: dict[str, str]):
    """Temporarily set environment values and restore them exactly."""
    previous = {key: os.environ.get(key) for key in updates}
    os.environ.update(updates)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _summary_row(batch: int, summary_path: Path) -> dict[str, Any]:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return {
        "shoot_batch": batch,
        "wall_ms_per_round": summary["wall_ms_per_round"],
        "device_ms_per_round": summary["device_ms_per_round"],
        "gpu_busy_fraction": summary["gpu_busy_fraction"],
        "launch_gap_ms_per_round": summary["launch_gap_ms_per_round"],
        "peak_alloc_gib": summary["peak_alloc_gib"],
        "peak_reserved_gib": summary["peak_reserved_gib"],
        "kernels_per_round": summary["kernels_per_round"],
    }


def run_one(
    args: argparse.Namespace,
    batch: int,
    *,
    rounds: int | None = None,
    warmup: int | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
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
    out_dir = out_dir or _cell_dir(args.report_dir, batch)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env.update(_benchmark_environment(args, batch=batch))
    cmd = _benchmark_command(
        args,
        batch=batch,
        out_dir=out_dir,
        rounds=rounds,
        warmup=warmup,
    )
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
    return _summary_row(batch, summary_path)


def run_one_in_process(
    args: argparse.Namespace,
    batch: int,
    *,
    rounds: int | None = None,
    warmup: int | None = None,
) -> dict[str, Any]:
    """Run one candidate while retaining the immutable OF3p trunk cache."""
    from bench_oneopes_round import main as benchmark_main

    out_dir = _cell_dir(args.report_dir, batch)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    command = _benchmark_command(
        args,
        batch=batch,
        out_dir=out_dir,
        rounds=rounds,
        warmup=warmup,
    )
    # Drop the launcher prefix and pass only benchmark arguments.
    benchmark_argv = command[7:]
    stdout = io.StringIO()
    stderr = io.StringIO()
    updates = _benchmark_environment(args, batch=batch)
    updates["TPS_OF3P_REUSE_TRUNK"] = "1"
    returncode = 0
    try:
        with (
            _temporary_environment(updates),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            returncode = int(benchmark_main(benchmark_argv))
    except (RuntimeError, MemoryError) as exc:
        stderr.write(f"\n{type(exc).__name__}: {exc}\n")
        returncode = 1
    finally:
        (out_dir / "stdout.txt").write_text(stdout.getvalue(), encoding="utf-8")
        (out_dir / "stderr.txt").write_text(stderr.getvalue(), encoding="utf-8")
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:  # pragma: no cover - benchmark requires torch
            pass

    summary_path = out_dir / "summary.json"
    if returncode != 0 or not summary_path.is_file():
        blob = f"{stdout.getvalue()}\n{stderr.getvalue()}"
        reason = "out of memory" if "out of memory" in blob.lower() else "failed"
        return {
            "shoot_batch": batch,
            "error": reason,
            "returncode": returncode,
            "tail": blob.strip().splitlines()[-3:],
        }
    return _summary_row(batch, summary_path)


def _looks_like_oom(proc: subprocess.CompletedProcess[str]) -> bool:
    blob = f"{proc.stdout}\n{proc.stderr}".lower()
    return "out of memory" in blob or "cuda oom" in blob


def campaign_hours(wall_ms_per_round: float, rounds: int = CAMPAIGN_ROUNDS) -> float:
    """Wall-clock hours for ``rounds`` at a measured per-round cost."""
    return wall_ms_per_round * rounds / 1000.0 / 3600.0


def print_table(rows: list[dict[str, Any]]) -> None:
    header = (
        f"{'batch':>6} {'wall ms':>9} {'device ms':>10} {'busy':>6} "
        f"{'gap ms':>8} {'peak GiB':>9} {'resv GiB':>9} "
        f"{'10k rounds (h)':>15} {'wall fits':>10}"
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
            f"{float(row.get('launch_gap_ms_per_round', 0.0)):8.1f} "
            f"{row['peak_alloc_gib']:9.2f} {row['peak_reserved_gib']:9.2f} "
            f"{hours:15.1f} {fits:>10}",
        )


def recommend(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Largest saturated batch whose wall time does not regress.

    Among non-OOM rows, keep those with ``gpu_busy_fraction`` at or above
    :data:`BUSY_FRACTION_FLOOR`. If none qualify, keep the highest busy
    fraction instead. Then take the largest ``shoot_batch`` whose wall time
    stays within :data:`WALL_REGRESSION_TOL` of the fastest row in that pool.
    """
    usable = [row for row in rows if "error" not in row]
    if not usable:
        return None

    def _busy(row: dict[str, Any]) -> float:
        value = row.get("gpu_busy_fraction")
        return float(value) if value is not None else 0.0

    saturated = [row for row in usable if _busy(row) >= BUSY_FRACTION_FLOOR]
    if saturated:
        pool = saturated
    else:
        max_busy = max(_busy(row) for row in usable)
        pool = [row for row in usable if _busy(row) >= max_busy - 1e-12]
    best_wall = min(float(row["wall_ms_per_round"]) for row in pool)
    ceiling = best_wall * (1.0 + WALL_REGRESSION_TOL)
    candidates = [
        row for row in pool if float(row["wall_ms_per_round"]) <= ceiling
    ]
    return max(candidates, key=lambda row: int(row["shoot_batch"]))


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
            row = (
                run_one_in_process(args, batch)
                if args.in_process
                else run_one(args, batch)
            )
            if args.in_process and row.get("error") == "out of memory":
                logger.warning(
                    "in-process batch %d OOM; retrying in isolated subprocess",
                    batch,
                )
                row = run_one(args, batch)
            rows.append(row)
            rows_path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
        best_sizing = recommend(rows)
        if best_sizing is not None and not args.no_confirm_best:
            batch = int(best_sizing["shoot_batch"])
            logger.info(
                "confirming shoot_batch=%d with %d warmup + %d measured rounds",
                batch,
                args.confirm_warmup,
                args.confirm_rounds,
            )
            runner = run_one_in_process if args.in_process else run_one
            confirmed = runner(
                args, batch, rounds=args.confirm_rounds, warmup=args.confirm_warmup,
            )
            rows = [
                confirmed if int(row["shoot_batch"]) == batch else row
                for row in rows
            ]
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
        f"busy={best.get('gpu_busy_fraction')}, "
        f"{best['peak_alloc_gib']:.2f} GiB peak, "
        f"{hours:.1f} h per {CAMPAIGN_ROUNDS} rounds "
        f"(largest saturated batch within {100.0 * WALL_REGRESSION_TOL:.0f}% "
        f"of the fastest, busy floor {BUSY_FRACTION_FLOOR:.2f})",
    )
    print(f"wrote {rows_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

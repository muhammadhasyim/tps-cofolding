#!/usr/bin/env python
"""Profile K real OneOPES rounds and attribute the round time.

Runs the ordinary study entry point with a small round budget under
``torch.profiler``, advancing the profiler schedule on round boundaries via the
round-observer hook in :mod:`tps_cofolding.evaluation.tps.phase_timing`. The
warmup rounds absorb Boltz load, schedule construction, and any ``torch.compile``
work, so the active window measures steady-state rounds.

Outputs, all under ``--report-dir``:

- ``trace.json``       chrome trace for the active rounds
- ``kernels.csv``      every device op, sorted by self device time
- ``summary.json``     top-30 kernels, kernel count per round, launch-gap totals
- ``phase_timing.jsonl`` per-round phase split (shoot / exchange / regrow / ...)

Example (cryptic on GPU 1, 3 warmup + 5 measured rounds)::

    CUDA_VISIBLE_DEVICES=1 TPS_CROSS_REPLICA_SHOOT_BATCH=58 \
      pixi run python scripts/bench_oneopes_round.py \
        --yaml data/campaigns/studies/oneopes_cryptic_stochastic_heun_dense_regrow_path_weight.yaml \
        --rounds 5 --warmup 3 --report-dir outputs/profile/cryptic_round
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import logging
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

logger = logging.getLogger("bench_oneopes_round")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--yaml",
        default="data/campaigns/studies/oneopes_cryptic_stochastic_heun_dense_regrow_path_weight.yaml",
        help="campaign YAML to profile (default: the cryptic 58-rung path_weight cell)",
    )
    p.add_argument("--rounds", type=int, default=5, help="measured rounds (default 5)")
    p.add_argument(
        "--warmup",
        type=int,
        default=3,
        help="rounds before the profiler turns on; absorbs load and compile (default 3)",
    )
    p.add_argument("--device", default="cuda:0", help="torch device (default cuda:0)")
    p.add_argument("--integrator", default="stochastic_heun")
    p.add_argument("--seed", type=int, default=20260724)
    p.add_argument(
        "--reshuffle-prob",
        type=float,
        default=None,
        help="override study.reshuffle_prob; default: read from campaign YAML",
    )
    p.add_argument(
        "--report-dir",
        default="outputs/profile/oneopes_round",
        help="where the trace, kernel table, and summary are written",
    )
    p.add_argument(
        "--study-output",
        default=None,
        help="study output dir; a temp dir that is deleted afterwards when unset",
    )
    p.add_argument("--top", type=int, default=30, help="kernels listed in the summary (default 30)")
    p.add_argument(
        "--no-trace",
        action="store_true",
        help="skip the chrome trace (it is large for a 58-replica round)",
    )
    p.add_argument(
        "--no-profiler",
        action="store_true",
        help=(
            "skip torch.profiler and derive device/launch-gap timing from "
            "TPS phase timers; avoids profiler RAM growth in sizing sweeps"
        ),
    )
    p.add_argument(
        "--collect-replica0-interval",
        type=int,
        default=1,
        help="collect replica-0 samples every N rounds (default 1)",
    )
    p.add_argument(
        "--structure-dump-interval",
        type=int,
        default=None,
        help=(
            "all-walker structure dump cadence passed to the study; "
            "default is one past the last bench round so dumps never fire"
        ),
    )
    return p.parse_args(argv)


def _kernel_rows(prof: Any) -> list[dict[str, Any]]:
    """Device ops from a finished profile, sorted by self device time descending."""
    rows: list[dict[str, Any]] = []
    for evt in prof.key_averages():
        # ``self_device_time_total`` was ``self_cuda_time_total`` before torch 2.1.
        self_us = getattr(evt, "self_device_time_total", None)
        if self_us is None:
            self_us = getattr(evt, "self_cuda_time_total", 0.0)
        total_us = getattr(evt, "device_time_total", None)
        if total_us is None:
            total_us = getattr(evt, "cuda_time_total", 0.0)
        if not self_us:
            continue
        rows.append(
            {
                "name": evt.key,
                "count": int(evt.count),
                "self_device_ms": float(self_us) / 1e3,
                "device_ms": float(total_us) / 1e3,
            },
        )
    rows.sort(key=lambda r: r["self_device_ms"], reverse=True)
    return rows


def _write_kernel_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["name", "count", "self_device_ms", "device_ms"])
        writer.writeheader()
        writer.writerows(rows)


def _device_metrics_without_profiler(
    *,
    wall_ms_per_round: float,
    phase_summary: dict[str, dict[str, float]],
) -> tuple[float, float | None, float]:
    """Derive device occupancy from phase CUDA events without torch.profiler.

    ``deposit`` is nested inside ``shoot`` and is therefore omitted from the
    sum, matching :class:`RoundPhaseTimer`'s round-total convention.
    """
    device_ms = sum(
        float(payload.get("device_ms_per_round", 0.0))
        for name, payload in phase_summary.items()
        if name != "deposit"
    )
    busy_fraction = (
        min(max(device_ms / wall_ms_per_round, 0.0), 1.0)
        if wall_ms_per_round > 0.0
        else None
    )
    return device_ms, busy_fraction, max(wall_ms_per_round - device_ms, 0.0)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    import torch
    from tps_cofolding.evaluation.tps import phase_timing
    from tps_cofolding.evaluation.tps.studies import oneopes

    if args.rounds < 1:
        raise SystemExit("--rounds must be >= 1")
    if args.warmup < 0:
        raise SystemExit("--warmup must be >= 0")
    if args.collect_replica0_interval < 1:
        raise SystemExit("--collect-replica0-interval must be >= 1")

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    jsonl = report_dir / "phase_timing.jsonl"
    if jsonl.exists():
        jsonl.unlink()

    tmp_output: str | None = None
    if args.study_output:
        study_output = Path(args.study_output)
    else:
        tmp_output = tempfile.mkdtemp(prefix="bench_oneopes_")
        study_output = Path(tmp_output)

    total_rounds = args.warmup + args.rounds
    profiler_context: Any
    if args.no_profiler:
        profiler_context = contextlib.nullcontext(None)
    else:
        from torch.profiler import ProfilerActivity, profile, schedule

        # ``wait`` covers warmup; the active window measures only the tail.
        prof_schedule = schedule(
            wait=max(args.warmup - 1, 0),
            warmup=min(args.warmup, 1),
            active=args.rounds,
            repeat=1,
        )
        activities = [ProfilerActivity.CPU]
        if torch.cuda.is_available():
            activities.append(ProfilerActivity.CUDA)
        profiler_context = profile(
            activities=activities,
            schedule=prof_schedule,
            record_shapes=False,
            profile_memory=False,
            with_stack=False,
        )

    round_walls: list[float] = []
    state = {"last": time.perf_counter()}

    # Reset after the profiler is configured but before any round runs, so the
    # peak reflects steady-state rounds rather than model load. Sizing a ladder
    # needs the headroom number, not just the time per round.
    cuda_active = torch.cuda.is_available() and str(args.device).startswith("cuda")
    cuda_idx: int | None = None
    if cuda_active:
        dev = torch.device(args.device)
        torch.cuda.set_device(dev)
        cuda_idx = int(torch.cuda.current_device())
        torch.cuda.reset_peak_memory_stats()

    with phase_timing.phase_timing_enabled(path=jsonl) as timer, profiler_context as prof:

        def on_round(mc_step: int) -> None:
            now = time.perf_counter()
            round_walls.append(now - state["last"])
            state["last"] = now
            if prof is not None:
                prof.step()

        phase_timing.add_round_observer(on_round)
        try:
            study_argv = [
                "--yaml", str(args.yaml),
                "--output", str(study_output),
                "--n-rounds", str(total_rounds),
                "--device", str(args.device),
                "--integrator", str(args.integrator),
                "--seed", str(args.seed),
                "--resume", "never",
                *(
                    ["--reshuffle-prob", str(args.reshuffle_prob)]
                    if args.reshuffle_prob is not None
                    else []
                ),
                "--checkpoint-interval", str(total_rounds + 1),
                "--collect-replica0-interval", str(args.collect_replica0_interval),
                "--structure-dump-interval", str(
                    args.structure_dump_interval
                    if args.structure_dump_interval is not None
                    else total_rounds + 1
                ),
            ]
            logger.info("running %d rounds (%d warmup + %d measured)", total_rounds, args.warmup, args.rounds)
            rc = oneopes.main(study_argv)
            if rc != 0:
                logger.error("study exited with code %d", rc)
                return rc
        finally:
            phase_timing.remove_round_observer(on_round)

    rows = _kernel_rows(prof) if prof is not None else []
    _write_kernel_csv(rows, report_dir / "kernels.csv")
    if prof is not None and not args.no_trace:
        prof.export_chrome_trace(str(report_dir / "trace.json"))

    measured_walls = round_walls[args.warmup:] or round_walls
    wall_ms_per_round = 1e3 * sum(measured_walls) / max(len(measured_walls), 1)
    n = max(len(measured_walls), 1)
    phase_summary = timer.summary()
    if prof is None:
        (
            device_ms_per_round,
            gpu_busy_fraction,
            launch_gap_ms_per_round,
        ) = _device_metrics_without_profiler(
            wall_ms_per_round=wall_ms_per_round,
            phase_summary=phase_summary,
        )
        kernel_count = 0
    else:
        device_ms_total = sum(r["self_device_ms"] for r in rows)
        kernel_count = sum(r["count"] for r in rows)
        device_ms_per_round = device_ms_total / n
        gpu_busy_fraction = (
            device_ms_per_round / wall_ms_per_round if wall_ms_per_round else None
        )
        launch_gap_ms_per_round = wall_ms_per_round - device_ms_per_round
    summary = {
        "yaml": str(args.yaml),
        "rounds_measured": len(measured_walls),
        "rounds_warmup": args.warmup,
        "wall_ms_per_round": round(wall_ms_per_round, 2),
        "device_ms_per_round": round(device_ms_per_round, 2),
        # Everything the GPU was not busy for: launch gaps, host syncs, Python.
        "launch_gap_ms_per_round": round(launch_gap_ms_per_round, 2),
        "gpu_busy_fraction": (
            round(gpu_busy_fraction, 4) if gpu_busy_fraction is not None else None
        ),
        "kernels_per_round": round(kernel_count / n, 1),
        "distinct_kernels": len(rows),
        "shoot_batch": os.environ.get("TPS_CROSS_REPLICA_SHOOT_BATCH"),
        # allocated is what the ladder has to fit in; reserved is what the
        # caching allocator is holding and is the number that OOMs a neighbour.
        "peak_alloc_gib": (
            round(torch.cuda.max_memory_allocated(cuda_idx) / 1024**3, 3)
            if cuda_active
            else None
        ),
        "peak_reserved_gib": (
            round(torch.cuda.max_memory_reserved(cuda_idx) / 1024**3, 3)
            if cuda_active
            else None
        ),
        "top_kernels": rows[: args.top],
        "phase_summary": phase_summary,
        "profiler_enabled": prof is not None,
    }
    (report_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"\nwall  {summary['wall_ms_per_round']:10.1f} ms/round")
    print(f"device{summary['device_ms_per_round']:10.1f} ms/round  "
          f"({summary['gpu_busy_fraction']} busy)")
    print(f"gaps  {summary['launch_gap_ms_per_round']:10.1f} ms/round")
    if summary["peak_alloc_gib"] is not None:
        print(
            f"vram  {summary['peak_alloc_gib']:10.2f} GiB allocated, "
            f"{summary['peak_reserved_gib']:.2f} GiB reserved",
        )
    print(f"kernels {summary['kernels_per_round']:.0f}/round over {len(rows)} distinct ops\n")
    print(f"{'self ms':>10}  {'count':>8}  kernel")
    for row in rows[: args.top]:
        print(f"{row['self_device_ms']:10.2f}  {row['count']:8d}  {row['name'][:90]}")
    print(f"\nwrote {report_dir}/summary.json, kernels.csv, phase_timing.jsonl")

    if tmp_output is not None and not os.environ.get("BENCH_KEEP_OUTPUT"):
        shutil.rmtree(tmp_output, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

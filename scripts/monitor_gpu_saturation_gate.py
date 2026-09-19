#!/usr/bin/env python
"""Poll nvidia-smi util and fail if any 1-minute rolling average drops below 75%.

Wrap nodes on this cluster die if GPU util stays under 75% for ten consecutive
minutes. This gate records a series, evaluates every one-minute window, and
writes ``gpu_util_gate.json`` plus a CSV of the samples.

Usage::

    python scripts/monitor_gpu_saturation_gate.py \\
        --gpu 0 --duration-sec 600 --min-util 75 \\
        --out-dir outputs/profile/confornet_vram/PF0708
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Sequence

DEFAULT_DURATION_SEC = 600
DEFAULT_MIN_UTIL = 75.0
DEFAULT_INTERVAL_SEC = 5.0
DEFAULT_WINDOW_SEC = 60.0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0, help="nvidia-smi GPU index")
    parser.add_argument(
        "--duration-sec",
        type=float,
        default=DEFAULT_DURATION_SEC,
        help="how long to poll (default 600 = 10 min)",
    )
    parser.add_argument(
        "--min-util",
        type=float,
        default=DEFAULT_MIN_UTIL,
        help="minimum 1-minute rolling average (default 75)",
    )
    parser.add_argument(
        "--interval-sec",
        type=float,
        default=DEFAULT_INTERVAL_SEC,
        help="poll period in seconds (default 5)",
    )
    parser.add_argument(
        "--window-sec",
        type=float,
        default=DEFAULT_WINDOW_SEC,
        help="rolling-average window in seconds (default 60)",
    )
    parser.add_argument(
        "--skip-sec",
        type=float,
        default=0.0,
        help="warmup seconds to exclude before evaluating rolling averages (default 0)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("."),
        help="directory for gpu_util_gate.json and gpu_util_samples.csv",
    )
    parser.add_argument(
        "--samples",
        type=Path,
        default=None,
        help="optional pre-recorded util series (one percent per line); skip nvidia-smi",
    )
    return parser.parse_args(argv)


def rolling_means(samples: Sequence[float], window: int) -> list[float]:
    """Return successive arithmetic means of ``window`` consecutive samples."""
    if window <= 0:
        raise ValueError(f"window must be positive, got {window}")
    if len(samples) < window:
        return []
    acc = float(sum(samples[:window]))
    means = [acc / window]
    for idx in range(window, len(samples)):
        acc += float(samples[idx]) - float(samples[idx - window])
        means.append(acc / window)
    return means


def evaluate_gate(
    samples: Sequence[float],
    *,
    min_util: float = DEFAULT_MIN_UTIL,
    interval_sec: float = DEFAULT_INTERVAL_SEC,
    window_sec: float = DEFAULT_WINDOW_SEC,
) -> tuple[bool, dict[str, Any]]:
    """Decide whether every rolling one-minute average stays at ``min_util``.

    Parameters
    ----------
    samples
        GPU utilization percentages in poll order.
    min_util
        Floor for each rolling window, percent.
    interval_sec
        Spacing between samples, seconds.
    window_sec
        Rolling window length, seconds.

    Returns
    -------
    tuple[bool, dict]
        Pass/fail and a JSON-serializable report.
    """
    report: dict[str, Any] = {
        "n_samples": len(samples),
        "min_util": min_util,
        "interval_sec": interval_sec,
        "window_sec": window_sec,
        "reason": "",
    }
    if not samples:
        report["reason"] = "no samples"
        report["passed"] = False
        report["min_rolling_util"] = None
        report["failed_windows"] = 0
        report["window_samples"] = 0
        return False, report

    interval = max(float(interval_sec), 1e-9)
    window_samples = max(1, int(round(float(window_sec) / interval)))
    window_samples = min(window_samples, len(samples))
    means = rolling_means(samples, window_samples)
    if not means:
        means = [float(sum(samples)) / len(samples)]
    failed = sum(1 for mean in means if mean < min_util)
    min_rolling = min(means)
    passed = failed == 0
    report.update(
        {
            "passed": passed,
            "window_samples": window_samples,
            "n_windows": len(means),
            "min_rolling_util": min_rolling,
            "mean_util": float(sum(samples)) / len(samples),
            "min_sample_util": float(min(samples)),
            "max_sample_util": float(max(samples)),
            "failed_windows": failed,
            "reason": "" if passed else "rolling average below min_util",
        }
    )
    return passed, report


def query_gpu_util(gpu: int) -> float:
    """Return current ``utilization.gpu`` for ``gpu`` from nvidia-smi."""
    proc = subprocess.run(
        [
            "nvidia-smi",
            f"--id={gpu}",
            "--query-gpu=utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return float(proc.stdout.strip().splitlines()[0])


def collect_samples(
    *,
    gpu: int,
    duration_sec: float,
    interval_sec: float,
) -> list[float]:
    """Poll nvidia-smi until ``duration_sec`` elapses."""
    samples: list[float] = []
    deadline = time.monotonic() + max(float(duration_sec), 0.0)
    while True:
        samples.append(query_gpu_util(gpu))
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            break
        time.sleep(min(float(interval_sec), remaining))
    return samples


def load_samples(path: Path) -> list[float]:
    """Read one utilization percent per line."""
    values: list[float] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        values.append(float(text.split(",")[0]))
    return values


def apply_skip_sec(
    samples: Sequence[float],
    *,
    skip_sec: float,
    interval_sec: float,
) -> list[float]:
    """Drop the first ``skip_sec`` of poll samples before gate evaluation."""
    if skip_sec <= 0.0 or not samples:
        return list(samples)
    interval = max(float(interval_sec), 1e-9)
    skip_samples = min(len(samples), max(0, int(round(float(skip_sec) / interval))))
    return list(samples[skip_samples:])


def write_gate_artifacts(
    out_dir: Path,
    samples: Sequence[float],
    report: dict[str, Any],
    passed: bool,
) -> tuple[Path, Path]:
    """Write ``gpu_util_gate.json`` and ``gpu_util_samples.csv`` under ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = dict(report)
    payload["passed"] = passed
    payload["samples"] = [float(value) for value in samples]
    json_path = out_dir / "gpu_util_gate.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    csv_path = out_dir / "gpu_util_samples.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_index", "util_pct"])
        for idx, value in enumerate(samples):
            writer.writerow([idx, f"{float(value):.3f}"])
    return json_path, csv_path


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.samples is not None:
        samples = load_samples(args.samples)
    else:
        total_sec = max(float(args.duration_sec), 0.0) + max(float(args.skip_sec), 0.0)
        samples = collect_samples(
            gpu=args.gpu,
            duration_sec=total_sec,
            interval_sec=args.interval_sec,
        )
    eval_samples = apply_skip_sec(
        samples,
        skip_sec=args.skip_sec,
        interval_sec=args.interval_sec,
    )
    passed, report = evaluate_gate(
        eval_samples,
        min_util=args.min_util,
        interval_sec=args.interval_sec,
        window_sec=args.window_sec,
    )
    report["gpu"] = args.gpu
    report["duration_sec"] = args.duration_sec
    report["skip_sec"] = float(args.skip_sec)
    report["n_eval_samples"] = len(eval_samples)
    json_path, csv_path = write_gate_artifacts(args.out_dir, samples, report, passed)
    status = "PASS" if passed else "FAIL"
    print(
        f"gpu_saturation_gate {status} gpu={args.gpu} "
        f"min_rolling={report.get('min_rolling_util')} "
        f"failed_windows={report.get('failed_windows')} "
        f"json={json_path} csv={csv_path}"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

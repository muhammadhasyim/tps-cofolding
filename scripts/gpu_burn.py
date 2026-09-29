#!/usr/bin/env python3
"""Lightweight GPU load generator for testing / interactive wrap allocations."""

from __future__ import annotations

import argparse
import signal
import sys
import time

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate controlled GPU load with matmul.")
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="CUDA device index (default: 0)",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=0,
        help="Square matrix side length (0 = derive from --max-vram-mb or free VRAM)",
    )
    parser.add_argument(
        "--max-vram-mb",
        type=int,
        default=0,
        help="Cap VRAM for the two fp16 operand matrices (0 = use 25%% of free VRAM)",
    )
    parser.add_argument(
        "--target-util",
        type=float,
        default=100.0,
        help="Target mean GPU utilization %% via duty cycling (1-100, default: 100)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Run for N seconds then exit (0 = run until interrupted)",
    )
    return parser.parse_args()


def pick_matrix_size(
    device: torch.device,
    *,
    requested: int,
    max_vram_mb: int,
) -> int:
    if requested > 0:
        return requested

    if max_vram_mb > 0:
        budget = max_vram_mb * 1024 * 1024
    else:
        free_bytes, _total = torch.cuda.mem_get_info(device)
        budget = int(free_bytes * 0.25)

    side = max(1024, int((budget / 4) ** 0.5))
    return side - (side % 256)


def sleep_for_target_util(work_seconds: float, target_util: float) -> None:
    """Idle long enough so work/(work+idle) ~= target_util/100."""
    if target_util >= 100.0:
        return
    target = max(1.0, min(100.0, target_util)) / 100.0
    sleep_seconds = work_seconds * (1.0 / target - 1.0)
    if sleep_seconds > 0:
        time.sleep(sleep_seconds)


def main() -> int:
    args = parse_args()

    if not 1.0 <= args.target_util <= 100.0:
        print("--target-util must be between 1 and 100.", file=sys.stderr)
        return 1

    print(f"gpu_burn pid={__import__('os').getpid()} starting...", flush=True)

    if not torch.cuda.is_available():
        print("CUDA is not available.", file=sys.stderr)
        return 1

    device = torch.device(f"cuda:{args.device}")
    name = torch.cuda.get_device_name(device)
    size = pick_matrix_size(
        device,
        requested=args.size,
        max_vram_mb=args.max_vram_mb,
    )
    vram_mb = (size * size * 2 * 2) / (1024 * 1024)
    free_gb, total_gb = (x / 1e9 for x in torch.cuda.mem_get_info(device))
    print(
        f"Burning GPU {args.device}: {name} "
        f"(matmul {size}x{size}, ~{vram_mb:.0f} MiB operands, "
        f"target util {args.target_util:.0f}%, "
        f"free {free_gb:.1f}/{total_gb:.1f} GB VRAM)",
        flush=True,
    )
    print("Press Ctrl+C to stop.", flush=True)

    stop = False

    def handle_signal(_signum: int, _frame: object) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    a = torch.randn(size, size, device=device, dtype=torch.float16)
    b = torch.randn(size, size, device=device, dtype=torch.float16)
    torch.cuda.synchronize(device)
    print("GPU tensors allocated; burn loop running.", flush=True)

    start = time.monotonic()
    iters = 0
    while not stop:
        t0 = time.perf_counter()
        torch.matmul(a, b)
        torch.cuda.synchronize(device)
        work = time.perf_counter() - t0
        sleep_for_target_util(work, args.target_util)
        iters += 1
        if args.duration > 0 and (time.monotonic() - start) >= args.duration:
            break

    elapsed = time.monotonic() - start
    print(f"Stopped after {iters} iterations ({elapsed:.1f}s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

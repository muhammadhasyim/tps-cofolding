#!/usr/bin/env python3
"""Run official ``run_diversity_seed`` for one membrane test case and seed."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--assets-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--test-case", required=True)
    parser.add_argument("--config-yaml", default=None)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--k-confornets", type=int, default=2)
    parser.add_argument("--objective", default="coord_mse")
    parser.add_argument("--max-steps", type=int, default=21)
    parser.add_argument("--num-samples", type=int, default=5)
    parser.add_argument("--num-steps", type=int, default=200)
    parser.add_argument("--num-recycles", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--grad-clip", type=float, default=10.0)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--save-steps", type=int, nargs="+", default=[5, 10, 15, 20])
    parser.add_argument("--compute-confidence", action="store_true")
    parser.add_argument("--save-full-confidence", action="store_true")
    args = parser.parse_args(argv)
    if args.save_full_confidence:
        args.compute_confidence = True
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from confornet.core.of3 import load_model
    from confornet.data import Benchmark, PredictionQuery
    from confornet.inference.diversity import run_diversity_seed
    from confornet.utils.cli import setup_device

    local_rank, world_size, device = setup_device()
    if world_size > 1 and local_rank != 0:
        logger.info("skipping rank %s", local_rank)
        return 0

    benchmark = Benchmark.load("membrane", Path(args.assets_dir))
    tc = benchmark.get_test_case(args.test_case)
    qid = tc.query_ids[0]
    batch_path = benchmark.get_batch_path(qid)
    if not batch_path.is_file():
        raise SystemExit(f"missing batch {batch_path}; run MODE=batches first")
    qr = tc.query_ranges.get(qid, {})
    query = PredictionQuery.from_batch_file(
        batch_path,
        device,
        alignment_resid_ranges=qr.get("alignment_resid_ranges"),
        metric_resid_ranges=qr.get("metric_resid_ranges"),
    )
    model = load_model(args.checkpoint, args.config_yaml, device)
    out_dir = Path(args.output_dir) / "membrane" / tc.name
    logger.info("%s/%s seed %s -> %s", args.test_case, qid, args.seed, out_dir)
    run_diversity_seed(
        model,
        query,
        qid,
        out_dir,
        int(args.seed),
        args,
        device,
        save_steps=args.save_steps,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

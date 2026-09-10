#!/usr/bin/env python3
"""Sample one membrane protein with OF3p IID or transferred PF0708 ConforNets."""

from __future__ import annotations

import argparse
import glob as globlib
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SOURCE_TEST_CASE = "PF0708"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=("baseline", "xfer"), required=True)
    p.add_argument("--test-case", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--assets-dir", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--confornet-glob", default=None)
    p.add_argument("--save-step", type=int, default=20)
    p.add_argument("--num-seeds", type=int, default=20)
    p.add_argument("--num-samples", type=int, default=5)
    p.add_argument("--num-steps", type=int, default=200)
    p.add_argument("--num-recycles", type=int, default=0)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    if args.arm != "baseline" and not args.confornet_glob:
        p.error("--confornet-glob is required unless --arm baseline")
    return args


def discover_adapters(root: Path, save_step: int) -> list[Path]:
    root = Path(root)
    found = sorted(root.glob(f"seed_*/*_step_{int(save_step)}_confornet_*.pt"))
    if not found:
        found = sorted(root.glob(f"*_step_{int(save_step)}_confornet_*.pt"))
    return found


def resolve_adapter_glob(pattern: str) -> list[Path]:
    return sorted(Path(p) for p in globlib.glob(pattern))


def require_batch(assets: Path, test_case: str) -> Path:
    path = Path(assets) / "membrane" / "batch" / f"{test_case}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"missing batch: {path}")
    return path


def _load_query(assets_dir: Path, test_case: str, device):
    from confornet.data import Benchmark, PredictionQuery

    benchmark = Benchmark.load("membrane", Path(assets_dir))
    tc = benchmark.get_test_case(test_case)
    qid = tc.query_ids[0]
    qr = tc.query_ranges.get(qid, {})
    query = PredictionQuery.from_batch_file(
        benchmark.get_batch_path(qid),
        device,
        alignment_resid_ranges=qr.get("alignment_resid_ranges"),
        metric_resid_ranges=qr.get("metric_resid_ranges"),
    )
    return query, qid


def _write_of3p_cifs(query, samples, out_dir: Path, test_case: str, seed: int) -> None:
    from confornet.utils.io import write_cif

    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{test_case}_seed_{seed}"
    for i in range(samples.shape[0]):
        write_cif(
            query.atom_array,
            samples[i],
            out_dir / f"{prefix}_sample_{i}_model.cif",
        )


def _write_transfer_cifs(
    query,
    samples,
    out_dir: Path,
    *,
    ref_name: str,
    run_idx: int,
) -> None:
    from confornet.utils.io import write_cif

    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(samples.shape[0]):
        write_cif(
            query.atom_array,
            samples[i],
            out_dir / f"ref_{ref_name}_run_{run_idx}_sample_{i}.cif",
        )


def run_job(args: argparse.Namespace) -> None:
    require_batch(args.assets_dir, args.test_case)
    adapters: list[Path] = []
    if args.arm == "xfer":
        adapters = resolve_adapter_glob(str(args.confornet_glob))
        if not adapters:
            adapters = discover_adapters(Path(str(args.confornet_glob)), int(args.save_step))
        if not adapters:
            raise FileNotFoundError(f"no ConforNet adapters for {args.confornet_glob}")
        logger.info("adapters (%s): %s", len(adapters), [p.name for p in adapters])
    if args.dry_run:
        logger.info("dry-run ok test_case=%s arm=%s", args.test_case, args.arm)
        return

    import torch

    from confornet.core.confornet import ConforNet
    from confornet.core.of3 import load_model
    from confornet.inference.transfer import sample_with_confornet, sample_without_confornet
    from confornet.utils.cli import setup_device

    _local_rank, world_size, device = setup_device()
    if world_size > 1:
        logger.info("world_size=%s; sampling on rank 0 only", world_size)

    model = load_model(args.checkpoint, device=device)
    model.eval()
    query, qid = _load_query(Path(args.assets_dir), str(args.test_case), device)

    if args.arm == "baseline":
        cif_dir = (
            Path(args.output_dir)
            / "membrane"
            / str(args.test_case)
            / qid
            / "baseline"
        )
        for seed in range(int(args.num_seeds)):
            torch.manual_seed(seed * 1000)
            samples, _ = sample_without_confornet(
                model,
                query,
                int(args.num_samples),
                device,
                int(args.num_steps),
                int(args.num_recycles),
            )
            _write_of3p_cifs(query, samples, cif_dir, str(args.test_case), seed)
            torch.cuda.empty_cache()
            logger.info("IID seed %s -> %s", seed, cif_dir)
        return

    c_z = model.config.architecture.shared.c_z
    for run_idx, ckpt in enumerate(adapters):
        confornet = ConforNet(c_z).to(device)
        confornet.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False))
        confornet.eval()
        torch.manual_seed(run_idx * 1000 + int(args.save_step))
        samples, _ = sample_with_confornet(
            model,
            confornet,
            query,
            int(args.num_samples),
            device,
            int(args.num_steps),
            int(args.num_recycles),
        )
        cif_dir = (
            Path(args.output_dir)
            / "membrane"
            / f"source_{SOURCE_TEST_CASE}"
            / str(args.test_case)
            / qid
        )
        _write_transfer_cifs(query, samples, cif_dir, ref_name=ckpt.stem, run_idx=run_idx)
        torch.cuda.empty_cache()
        logger.info("transfer %s -> %s", ckpt.name, cif_dir)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_job(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

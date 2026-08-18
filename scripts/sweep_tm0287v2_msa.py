#!/usr/bin/env python3
"""MSA-depth sweep on TM_0287v2: OF3p baseline vs 1024-trained ConforNets.

Trains nothing. Baseline samples OF3p at 1024/256/64/8 MSA rows. The ConforNet
arm loads affines trained at the default 1024-row setting and only changes the
embedder subsample cap at inference.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MSA_DEPTHS = (1024, 256, 64, 8)
ARMS = ("baseline", "confornet")
TARGET_ID = "TM_0287v2"


def n_jobs() -> int:
    return len(ARMS) * len(MSA_DEPTHS)


def decode_job(index: int) -> tuple[str, int]:
    if index < 0 or index >= n_jobs():
        raise ValueError(f"job index {index} out of range 0..{n_jobs() - 1}")
    arm = ARMS[index // len(MSA_DEPTHS)]
    depth = MSA_DEPTHS[index % len(MSA_DEPTHS)]
    return arm, depth


def discover_trained_confornets(root: Path) -> list[Path]:
    root = Path(root)
    found = sorted(root.glob("seed_*/*confornet_*.pt"))
    if not found:
        found = sorted(root.glob("*confornet_*.pt"))
    return found


def default_train_dir(repo: Path) -> Path:
    paper = repo / "outputs" / "tm0287v2_paper" / "diversity" / "membrane" / TARGET_ID
    smoke = repo / "outputs" / "tm0287v2_official" / "diversity" / "membrane" / TARGET_ID
    if any(paper.glob("seed_*/*confornet_*.pt")):
        return paper
    return smoke


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--assets-dir", required=True)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--job-index", type=int, required=True)
    p.add_argument("--train-dir", type=Path, default=None)
    p.add_argument("--num-seeds", type=int, default=20)
    p.add_argument("--num-samples", type=int, default=5)
    p.add_argument("--num-steps", type=int, default=200)
    p.add_argument("--num-recycles", type=int, default=0)
    return p.parse_args(argv)


def _load_query(assets_dir: Path, device):
    from confornet.data import Benchmark, PredictionQuery

    benchmark = Benchmark.load("membrane", Path(assets_dir))
    tc = benchmark.get_test_case(TARGET_ID)
    qid = tc.query_ids[0]
    qr = tc.query_ranges.get(qid, {})
    query = PredictionQuery.from_batch_file(
        benchmark.get_batch_path(qid),
        device,
        alignment_resid_ranges=qr.get("alignment_resid_ranges"),
        metric_resid_ranges=qr.get("metric_resid_ranges"),
    )
    return query, qid


def _write_cifs(query, samples, out_dir: Path, seed: int, stem: str) -> None:
    from confornet.utils.io import write_cif

    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(samples.shape[0]):
        write_cif(
            query.atom_array,
            samples[i],
            out_dir / f"{stem}_seed_{seed}_sample_{i}_model.cif",
        )


def run_job(args: argparse.Namespace) -> None:
    import torch

    from confornet.core.confornet import ConforNet
    from confornet.core.of3 import load_model
    from confornet.inference.transfer import sample_with_confornet, sample_without_confornet
    from confornet.utils.cli import setup_device

    arm, depth = decode_job(int(args.job_index))
    local_rank, world_size, device = setup_device()
    if world_size > 1 and local_rank != 0:
        logger.info("skipping rank %s", local_rank)
        return

    model = load_model(
        args.checkpoint,
        device=device,
        subsampled_all_msa_rows=depth,
    )
    query, qid = _load_query(Path(args.assets_dir), device)
    cif_dir = (
        Path(args.output_dir)
        / f"{arm}_msa{depth}"
        / "membrane"
        / TARGET_ID
        / qid
        / "baseline"
    )
    logger.info("%s msa=%s -> %s", arm, depth, cif_dir)

    if arm == "baseline":
        for seed in range(int(args.num_seeds)):
            torch.manual_seed(seed * 1000 + depth)
            samples, _ = sample_without_confornet(
                model,
                query,
                int(args.num_samples),
                device,
                int(args.num_steps),
                int(args.num_recycles),
            )
            _write_cifs(query, samples, cif_dir, seed, TARGET_ID)
            torch.cuda.empty_cache()
        return

    train_dir = Path(args.train_dir) if args.train_dir else default_train_dir(Path.cwd())
    ckpts = discover_trained_confornets(train_dir)
    if not ckpts:
        raise SystemExit(f"no trained ConforNet checkpoints under {train_dir}")
    c_z = model.config.architecture.shared.c_z
    for seed, ckpt in enumerate(ckpts):
        confornet = ConforNet(c_z).to(device)
        confornet.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False))
        confornet.eval()
        torch.manual_seed(seed * 1000 + depth)
        samples, _ = sample_with_confornet(
            model,
            confornet,
            query,
            int(args.num_samples),
            device,
            int(args.num_steps),
            int(args.num_recycles),
        )
        _write_cifs(query, samples, cif_dir, seed, ckpt.stem)
        torch.cuda.empty_cache()
        logger.info("sampled %s at msa=%s", ckpt.name, depth)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_job(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

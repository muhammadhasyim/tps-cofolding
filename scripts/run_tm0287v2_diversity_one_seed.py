#!/usr/bin/env python3
"""Run official ``run_diversity_seed`` for one TM_0287v2 seed.

``scripts.run_diversity`` only emits ``seed_0 .. seed_{num_runs-1}``. Slurm
arrays need an explicit seed so 20 jobs write 20 distinct directories.

``--mem-save`` is the L40S smoke path: sequential k=1 Pairformer + activation
checkpointing. Official batched k=2 Pairformer OOMs on a 44 GiB L40S.
"""

from __future__ import annotations

import argparse
import copy
import logging
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _checkpointed_pairformer(model, s, z, token_mask, pair_mask, mem):
    def _fn(s_in, z_in):
        return model.pairformer_stack(
            s=s_in,
            z=z_in,
            single_mask=token_mask.to(dtype=z_in.dtype),
            pair_mask=pair_mask.to(dtype=s_in.dtype),
            chunk_size=mem.chunk_size,
            use_deepspeed_evo_attention=False,
            use_cueq_triangle_kernels=mem.use_cueq_triangle_kernels,
            use_lma=mem.use_lma,
            inplace_safe=False,
            _mask_trans=True,
        )

    return checkpoint(_fn, s, z, use_reentrant=False)


def _trunk_one_net(model, batch, confornet, num_recycles: int):
    """PAIR_PRE trunk for one ConforNet. Recycles are no-grad; Pairformer is checkpointed."""
    from confornet.core.trunk import _run_cycle, _run_pre_pairformer

    num_cycles = num_recycles + 1
    mem = model._get_mode_mem_settings()
    with torch.no_grad():
        s_input, s_init, z_init = model.input_embedder(
            batch=batch, inplace_safe=False, use_high_precision_attention=True
        )
        token_mask = batch["token_mask"]
        pair_mask = token_mask[..., None] * token_mask[..., None, :]
        s = torch.zeros_like(s_init)
        z = torch.zeros_like(z_init)
        for _ in range(num_cycles - 1):
            s, z = _run_cycle(
                model, batch, s_input, s_init, z_init, s, z, token_mask, pair_mask, mem
            )
        s, z = _run_pre_pairformer(
            model, batch, s_input, s_init, z_init, s, z, pair_mask, mem
        )
    z = z.detach()
    s = s.detach()
    s_input = s_input.detach()
    token_mask = token_mask.detach()
    pair_mask = pair_mask.detach()
    z = confornet(z)
    s, z = _checkpointed_pairformer(model, s, z, token_mask, pair_mask, mem)
    return s_input, s, z


def _one_step_coords(model, query, si_input, si_trunk, zij_trunk, noise_schedule, fixed_noise):
    from confornet.core.diffusion import diffusion_sample
    from openfold3.core.utils.tensor_utils import tensor_tree_map

    batch = query.batch
    ref_space_uid_to_perm = batch.get("ref_space_uid_to_perm", None)
    loss_weights = batch.get("loss_weights", None)
    skip = {"ref_space_uid_to_perm", "loss_weights"}
    batch_exp = tensor_tree_map(
        lambda t: t.unsqueeze(1) if isinstance(t, torch.Tensor) and t.dim() > 0 else t,
        {k: v for k, v in batch.items() if k not in skip},
    )
    batch_exp["ref_space_uid_to_perm"] = ref_space_uid_to_perm
    if loss_weights is not None:
        batch_exp["loss_weights"] = loss_weights
    return diffusion_sample(
        diffusion_module=model.diffusion_module,
        batch=batch_exp,
        si_input=si_input.unsqueeze(1) if si_input.dim() == 3 else si_input,
        si_trunk=si_trunk.unsqueeze(1) if si_trunk.dim() == 3 else si_trunk,
        zij_trunk=zij_trunk.unsqueeze(1) if zij_trunk.dim() == 4 else zij_trunk,
        noise_schedule=noise_schedule,
        no_samples=1,
        initial_noise=fixed_noise,
    )


def mem_save_training_step(model, manager, query, noise_schedule, fixed_noise, num_recycles: int):
    """Official pairwise coord MSE, but one ConforNet Pairformer at a time."""
    from confornet.core.losses import pairwise_mse_loss

    xls = []
    for confornet in manager.confornets:
        si_input, si_trunk, zij_trunk = _trunk_one_net(
            model, query.batch, confornet, num_recycles
        )
        xls.append(
            _one_step_coords(
                model, query, si_input, si_trunk, zij_trunk, noise_schedule, fixed_noise
            )
        )
        torch.cuda.empty_cache()
    xl_all = torch.cat(xls, dim=0)
    loss = pairwise_mse_loss(xl_all)
    manager.step(loss)
    return float(loss.item())


def run_mem_save_seed(model, query, query_id, output_dir, seed, args, device) -> None:
    from confornet.core.diffusion import create_noise_schedule
    from confornet.inference.diversity import (
        KConforNetManager,
        ObjectiveType,
        generate_rollout_samples,
    )
    from confornet.utils.confidence import save_confidence
    from confornet.utils.csv_io import write_training_loss_csv
    from confornet.utils.io import write_cif

    seed_dir = output_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed * 1000)
    objective = ObjectiveType(args.objective)
    if objective is not ObjectiveType.COORD_MSE:
        raise SystemExit("--mem-save only implements coord_mse")
    noise_cfg = model.config.architecture.noise_schedule
    c_z = model.config.architecture.shared.c_z
    manager = KConforNetManager(args.k_confornets, c_z, device, args.lr, args.grad_clip)
    noise_schedule = create_noise_schedule(
        no_rollout_steps=1,
        sigma_data=noise_cfg.sigma_data,
        s_max=noise_cfg.s_max,
        s_min=noise_cfg.s_min,
        p=noise_cfg.p,
        dtype=torch.bfloat16,
        device=device,
    )
    num_atoms = query.batch["atom_mask"].shape[-1]
    fixed_noise = torch.randn((1, 1, num_atoms, 3), device=device, dtype=torch.bfloat16)
    loss_rows = []
    model.eval()
    for step in range(args.max_steps):
        batch_copy = copy.deepcopy(query.batch)
        q = type(query)(
            query.atom_array,
            query.sequence,
            batch_copy,
            query.alignment_resid_ranges,
            query.metric_resid_ranges,
        )
        loss = mem_save_training_step(
            model, manager, q, noise_schedule, fixed_noise, args.num_recycles
        )
        loss_rows.append((step, loss, -loss, manager.get_lr()))
        if step % args.log_every == 0:
            logger.info("Seed %s, step %s: loss=%.4f (mem-save sequential k=1)", seed, step, loss)
        if step > 0 and step % 5 == 0:
            manager.halve_lr()
        if step in args.save_steps:
            for i, confornet in enumerate(manager.confornets):
                samples, conf = generate_rollout_samples(
                    model,
                    confornet,
                    query,
                    device,
                    args.num_samples,
                    args.num_steps,
                    args.num_recycles,
                    compute_confidence=args.compute_confidence,
                )
                prefix = f"{query_id}_step_{step}_confornet_{i}"
                for j in range(samples.shape[0]):
                    write_cif(
                        query.atom_array,
                        samples[j],
                        seed_dir / f"{prefix}_sample_{j}.cif",
                    )
                save_confidence(
                    conf,
                    seed_dir,
                    file_prefix=prefix,
                    save_full=args.save_full_confidence,
                )
                torch.save(confornet.state_dict(), seed_dir / f"{prefix}.pt")
            torch.cuda.empty_cache()
    write_training_loss_csv(
        seed_dir / "training_loss.csv",
        loss_rows,
        extra_cols=[("pairwise_mse", ".6f"), ("lr", ".6e")],
    )
    (seed_dir / "objective.txt").write_text("coord_mse_mem_save\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--assets-dir", required=True)
    parser.add_argument("--output-dir", required=True)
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
    parser.add_argument(
        "--mem-save",
        action="store_true",
        help="Sequential k=1 Pairformer + checkpointing (L40S smoke)",
    )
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
    tc = benchmark.get_test_case("TM_0287v2")
    qid = tc.query_ids[0]
    qr = tc.query_ranges.get(qid, {})
    query = PredictionQuery.from_batch_file(
        benchmark.get_batch_path(qid),
        device,
        alignment_resid_ranges=qr.get("alignment_resid_ranges"),
        metric_resid_ranges=qr.get("metric_resid_ranges"),
    )
    model = load_model(args.checkpoint, args.config_yaml, device)
    out_dir = Path(args.output_dir) / "membrane" / tc.name
    logger.info(
        "TM_0287v2/%s seed %s mem_save=%s -> %s",
        qid,
        args.seed,
        args.mem_save,
        out_dir,
    )
    if args.mem_save:
        run_mem_save_seed(model, query, qid, out_dir, int(args.seed), args, device)
    else:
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

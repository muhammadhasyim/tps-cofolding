"""Command-line argument parsing and ``--dry-run`` layout execution for campaign runs."""

from __future__ import annotations

import argparse
import json
import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tps_cofolding.campaign import files as campaign_files
from tps_cofolding.campaign.config import CLIStudyOverrides, CampaignConfig
from tps_cofolding.campaign.integrators import DEFAULT_INTEGRATOR
from tps_cofolding.campaign.validation import reject_multi_process_environment

__all__ = [
    "build_arg_parser",
    "run_cli",
]


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for ``tps_cofolding.campaign.driver``."""
    parser = argparse.ArgumentParser(description="Run the replica exchange of a campaign")
    parser.add_argument("--yaml", required=True, type=Path, help="Campaign YAML path")
    parser.add_argument("--output", "-o", type=Path, default=Path("outputs/oneopes"))
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help=(
            "Folder that relative paths (the campaign, the files it names, the output) are taken against first; "
            "without it they are looked for in the working directory, then beside the campaign file"
        ),
    )
    parser.add_argument("--n-rounds", type=int, default=10)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--n-sde-steps", type=int, default=None)
    parser.add_argument(
        "--integrator",
        default=DEFAULT_INTEGRATOR,
        help="Fallback only; rollout.integrator in the campaign YAML wins.",
    )
    parser.add_argument("--n-walkers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=None, help="Master RNG seed (YAML default if omitted)")
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=None,
        help="Checkpoint every N completed outer rounds (YAML default if omitted)",
    )
    parser.add_argument(
        "--checkpoint-keep-last",
        type=int,
        default=None,
        help="Retain this many valid checkpoint generations (YAML default if omitted)",
    )
    parser.add_argument(
        "--structure-dump-interval",
        type=int,
        default=None,
        help=(
            "Write an all-walker structure snapshot every N completed outer "
            "rounds (study.structure_dump.interval_rounds if omitted). Lower it "
            "for short runs, which would otherwise finish before the campaign's "
            "cadence fires. Snapshots live outside the checkpoint generations "
            "and are never pruned by keep_last, so a small interval on a long "
            "run accumulates one directory per snapshot."
        ),
    )
    parser.add_argument(
        "--resume",
        choices=("auto", "required", "never"),
        default=None,
        help="Resume policy: auto | required | never",
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Explicit checkpoint generation directory to resume from",
    )
    parser.add_argument(
        "--collect-replica0-interval",
        type=int,
        default=None,
        help="Record replica-0 samples every N MC steps (default: 1 if n_rounds<=10k else n_rounds//1000)",
    )
    parser.add_argument(
        "--reshuffle-prob",
        type=float,
        default=None,
        help="TPS reshuffle probability (overrides study.reshuffle_prob; default 0)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate campaign YAML and print replica layout without running TPS",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=None,
        help="Model id; this release has one default, boltz2.",
    )
    return parser


def run_cli(
    argv: list[str] | None = None,
    *,
    run_fn: Callable[..., dict[str, Any]],
) -> int:
    """Parse CLI arguments, print dry-run layout JSON, and optionally invoke ``run_fn``."""
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    reject_multi_process_environment(os.environ)

    args.yaml = campaign_files.existing_path(
        args.yaml,
        key="the campaign file (--yaml)",
        root=args.root,
    )
    if args.resume_from is not None:
        args.resume_from = campaign_files.existing_path(
            args.resume_from,
            key="--resume-from",
            root=args.root,
            campaign_file=args.yaml,
        )

    preview_cfg = CampaignConfig.from_yaml(
        args.yaml,
        overrides=CLIStudyOverrides(model_id=args.model_id),
        validate_runtime=False,
    )
    print(json.dumps(preview_cfg.to_dry_run_layout(), indent=2))

    if args.dry_run:
        return 0

    run_fn(
        preview_cfg.as_raw_dict(),
        n_rounds=args.n_rounds,
        output_dir=args.output,
        device=args.device,
        yaml_path=args.yaml,
        n_sde_steps=args.n_sde_steps,
        integrator=args.integrator,
        n_walkers=args.n_walkers,
        collect_replica0_interval=args.collect_replica0_interval,
        seed=args.seed,
        checkpoint_interval=args.checkpoint_interval,
        checkpoint_keep_last=args.checkpoint_keep_last,
        structure_dump_interval=args.structure_dump_interval,
        resume=args.resume,
        resume_from=args.resume_from,
        reshuffle_prob=args.reshuffle_prob,
        model_id=args.model_id,
        root=args.root,
    )
    return 0

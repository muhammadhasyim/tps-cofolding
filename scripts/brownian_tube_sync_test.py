#!/usr/bin/env python3
"""Measure trajectory synchronization vs Brownian-tube alpha (Gingrich & Geissler).

Apply partial noise refresh at several ``alpha`` values without Metropolis
accept/reject and report terminal displacement metrics. A smooth, monotone
curve supports using the tube move on MEK1; a step function suggests chaotic
latent divergence.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch

from tps_cofolding.evaluation.tps.brownian_tube import (
    AlphaScheduleKind,
    TubeConfig,
    alpha_schedule_for_suffix,
    perturb_suffix_step_eps,
)
from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.loop import _splice_path


def _parse_alphas(raw: str) -> list[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def _terminal_displacement(ref: torch.Tensor, trial: torch.Tensor) -> float:
    return float((trial - ref).reshape(-1).norm().item())


def _heavy_atom_rmsd(ref: torch.Tensor, trial: torch.Tensor) -> float:
    diff = ref - trial
    return float(torch.sqrt((diff * diff).sum() / max(diff.numel(), 1)).item())


def _synthetic_path(L: int = 8, batch: int = 1) -> TPSPath:
    traj = torch.linspace(0.0, 1.0, L + 1).view(L + 1, 1, 1, 1).expand(L + 1, batch, 3, 3).clone()
    sigmas = torch.linspace(1.0, 0.03, L + 1)
    step_eps = torch.randn(L, batch, 3, 3)
    step_noise_var = torch.linspace(0.2, 0.01, L)
    return TPSPath(
        trajectory=traj,
        sigmas=sigmas,
        step_eps=step_eps,
        step_noise_var=step_noise_var,
    )


def measure_sync_for_alpha(
    path: TPSPath,
    kernel: object,
    alpha: float,
    *,
    shoot_index: int,
    noise_scale: float,
    rng: random.Random,
) -> dict[str, float]:
    cfg = TubeConfig(schedule=AlphaScheduleKind.CONSTANT, alpha=alpha)
    L = path.n_steps
    alphas = alpha_schedule_for_suffix(cfg, shoot_index=shoot_index, sigmas=path.sigmas, n_steps=L)
    overrides = perturb_suffix_step_eps(
        path.step_eps,  # type: ignore[arg-type]
        path.step_noise_var,  # type: ignore[arg-type]
        alphas,
        shoot_index=shoot_index,
        noise_scale=noise_scale,
        rng=rng,
    )
    x_k = path.trajectory[shoot_index]
    suffix = kernel.generate_suffix(  # type: ignore[attr-defined]
        x_k,
        start_step=shoot_index,
        step_eps_override=overrides,
        noise_scale=noise_scale,
        score_scale=1.0,
    )
    trial = _splice_path(path, suffix, shoot_index)
    ref_term = path.terminal
    trial_term = trial.terminal
    return {
        "alpha": alpha,
        "cv_displacement": _terminal_displacement(ref_term, trial_term),
        "heavy_atom_rmsd": _heavy_atom_rmsd(ref_term, trial_term),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Reserved for Boltz checkpoint replay (requires live kernel session)",
    )
    parser.add_argument(
        "--alphas",
        default="0.99,0.95,0.9,0.8,0.5,0.0",
        help="Comma-separated alpha values to probe",
    )
    parser.add_argument("--n-steps", type=int, default=8)
    parser.add_argument("--shoot-index", type=int, default=1)
    parser.add_argument("--noise-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    if args.checkpoint_dir is not None:
        print(
            "Checkpoint replay requires a live Boltz kernel in-process; "
            "use the OneOPES driver or omit --checkpoint-dir for synthetic smoke.",
            file=sys.stderr,
        )

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from tests.test_tps_loop import LoopFakeKernel

    rng = random.Random(int(args.seed))
    alphas = _parse_alphas(args.alphas)
    kernel = LoopFakeKernel(n_steps=int(args.n_steps))
    path = _synthetic_path(L=kernel.n_steps)
    k = max(1, min(int(args.shoot_index), path.n_steps - 1))

    rows = [
        measure_sync_for_alpha(
            path,
            kernel,
            alpha,
            shoot_index=k,
            noise_scale=float(args.noise_scale),
            rng=rng,
        )
        for alpha in alphas
    ]

    payload = {"rows": rows, "shoot_index": k, "synthetic": True}
    text = json.dumps(payload, indent=2)
    print(text)
    if args.out is not None:
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

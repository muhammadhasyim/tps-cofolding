"""Seeds of Python, NumPy and torch; seeds per rank and per row."""

from __future__ import annotations

import random

import numpy as np
import torch

__all__ = ["seed_all", "derive_rank_seed", "derive_row_seed", "seed_rank"]


def derive_rank_seed(master_seed: int, rank: int = 0) -> int:
    """Stable per-rank seed from master seed and MPI rank."""
    return int((int(master_seed) * 1_000_003 + int(rank) * 917_653) % (2**63 - 1))


def derive_row_seed(
    master_seed: int,
    mc_step: int,
    global_row_index: int,
    call_index: int = 0,
) -> int:
    """Stable seed for one replica row's Brownian increment at ``(mc_step, call_index)``."""
    return int(
        (
            int(master_seed) * 1_000_003
            + int(mc_step) * 982_451_653
            + int(global_row_index) * 1_048_583
            + int(call_index) * 2_654_435_761
        )
        % (2**63 - 1),
    )


def seed_all(seed: int) -> None:
    """Seed Python, NumPy, PyTorch CPU, and all CUDA devices."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_rank(master_seed: int, rank: int = 0) -> int:
    """Derive and apply a stable per-rank seed; returns the rank seed used."""
    rank_seed = derive_rank_seed(master_seed, rank)
    seed_all(rank_seed)
    return rank_seed

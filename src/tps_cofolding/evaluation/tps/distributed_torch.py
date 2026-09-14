"""Torch distributed (NCCL) bootstrap for OneOPES data-parallel shoot."""

from __future__ import annotations

import os

import torch


def local_rank() -> int:
    raw = os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")).strip()
    try:
        return int(raw)
    except ValueError:
        return 0


def init_from_env(*, backend: str = "nccl") -> tuple[int, int, bool]:
    """Initialize ``torch.distributed`` when ``WORLD_SIZE > 1``.

    Returns ``(rank, world_size, initialized)``. When ``WORLD_SIZE == 1`` this
    is a no-op and ``initialized`` is ``False``.
    """
    ws_raw = os.environ.get("WORLD_SIZE", "1").strip()
    try:
        world_size = max(1, int(ws_raw))
    except ValueError:
        world_size = 1
    rank_raw = os.environ.get("RANK", "0").strip()
    try:
        rank = int(rank_raw)
    except ValueError:
        rank = 0
    if world_size <= 1:
        return rank, 1, False
    import torch.distributed as dist

    if not dist.is_initialized():
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank())
        dist.init_process_group(backend=backend)
    return dist.get_rank(), dist.get_world_size(), True


def set_cuda_device_from_env() -> None:
    """Pin this process to ``LOCAL_RANK`` when CUDA is available."""
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank())


def barrier() -> None:
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def destroy() -> None:
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def finalize_distributed() -> None:
    """Join every rank, then tear down the process group.

    Rank-0 must call this after FES/summary. Workers already wait here, so
    skipping it on the primary hangs ``torchrun`` at the worker ``barrier``.
    Safe when distributed is not initialized.
    """
    barrier()
    destroy()

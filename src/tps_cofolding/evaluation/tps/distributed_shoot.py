"""Data-parallel shard/gather for the cross-replica shoot phase.

Rank 0 owns ``OneOPESRunState`` and runs exchange, regrow, deposit, and
collect. Each rank rolls its shard of replica rows inside
``generate_suffix``; suffix trajectories are gathered and merged before
Metropolis on rank 0. When ``WORLD_SIZE == 1`` every helper is a no-op.
"""

from __future__ import annotations

import contextlib
import contextvars
import os
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

_DDP_SUFFIX_ACTIVE: contextvars.ContextVar[bool | None] = contextvars.ContextVar(
    "ddp_suffix_active", default=None,
)

if TYPE_CHECKING:
    from tps_cofolding.evaluation.tps.kernel import TPSPath


def world_size() -> int:
    raw = os.environ.get("WORLD_SIZE", "1").strip()
    try:
        ws = int(raw)
    except ValueError:
        return 1
    return max(1, ws)


def rank() -> int:
    raw = os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")).strip()
    try:
        return int(raw)
    except ValueError:
        return 0


def is_distributed() -> bool:
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return dist.get_world_size() > 1
    except ImportError:
        pass
    return world_size() > 1


def is_primary() -> bool:
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return dist.get_rank() == 0
    except ImportError:
        pass
    return rank() == 0


def ddp_shoot_enabled() -> bool:
    """When true, cross-replica shoots use NCCL shard/gather (``WORLD_SIZE > 1``)."""
    if world_size() <= 1:
        return False
    flag = os.environ.get("TPS_DDP_SHOOT", "1").strip().lower()
    return flag not in {"0", "false", "no", "off"}


@contextlib.contextmanager
def suffix_ddp_active(active: bool) -> Iterator[None]:
    """Pin whether this round's ``generate_suffix`` may enter NCCL collectives."""
    token = _DDP_SUFFIX_ACTIVE.set(bool(active))
    try:
        yield
    finally:
        _DDP_SUFFIX_ACTIVE.reset(token)


def suffix_ddp_requested() -> bool:
    """True only when DDP shoot is enabled *and* this round broadcast it on."""
    flagged = _DDP_SUFFIX_ACTIVE.get()
    if flagged is False:
        return False
    return ddp_shoot_enabled() and is_distributed()


def replica_shard_indices(n_replicas: int) -> list[int]:
    """Strided shard: rank ``r`` owns rows ``r, r+W, r+2W, ...``."""
    ws = world_size()
    r = rank()
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            ws = dist.get_world_size()
            r = dist.get_rank()
    except ImportError:
        pass
    return list(range(r, n_replicas, ws))


@dataclass(frozen=True)
class ShootShard:
    """One rank's piece of a cross-replica shoot."""

    indices: list[int]
    x_k: torch.Tensor
    score_scale: torch.Tensor
    noise_scale: torch.Tensor


def shard_shoot_inputs(
    x_k: torch.Tensor,
    score_scale: torch.Tensor,
    noise_scale: torch.Tensor,
) -> ShootShard | None:
    """Slice batched shoot inputs to this rank's replica rows."""
    n = int(x_k.shape[0])
    idx = replica_shard_indices(n)
    if not idx:
        return None
    idx_t = torch.tensor(idx, device=x_k.device, dtype=torch.long)
    return ShootShard(
        indices=idx,
        x_k=x_k.index_select(0, idx_t),
        score_scale=score_scale.index_select(0, idx_t),
        noise_scale=noise_scale.index_select(0, idx_t),
    )


def _dist_module():
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("torch.distributed is not initialized")
    return dist


def broadcast_shoot_active(active: bool, *, device: torch.device) -> bool:
    """Rank 0 publishes whether this round enters the distributed shoot collective."""
    if not is_distributed():
        return active
    dist = _dist_module()
    flag = torch.tensor([1 if active else 0], device=device, dtype=torch.int32)
    if not is_primary():
        flag.zero_()
    dist.broadcast(flag, src=0)
    return bool(int(flag.item()))


def broadcast_shoot_batch(
    x_k: torch.Tensor | None,
    score_scale: torch.Tensor | None,
    noise_scale: torch.Tensor | None,
    *,
    start_step: int,
    mc_step: int,
    master_seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, int]:
    """Broadcast shoot inputs from rank 0; non-primary ranks pass ``None`` tensors."""
    if not is_distributed():
        assert x_k is not None and score_scale is not None and noise_scale is not None
        return x_k, score_scale, noise_scale, int(start_step), int(mc_step), int(master_seed)

    dist = _dist_module()
    if is_primary():
        assert x_k is not None and score_scale is not None and noise_scale is not None
        n_replicas = int(x_k.shape[0])
        shape = torch.tensor(
            [n_replicas, *[int(d) for d in x_k.shape[1:]], 0, 0, 0, 0][:8],
            device=device,
            dtype=torch.int64,
        )
        meta = torch.tensor(
            [int(start_step), int(mc_step), int(master_seed)],
            device=device,
            dtype=torch.int64,
        )
    else:
        shape = torch.zeros(8, device=device, dtype=torch.int64)
        meta = torch.zeros(3, device=device, dtype=torch.int64)

    dist.broadcast(meta, src=0)
    dist.broadcast(shape, src=0)
    start_step = int(meta[0].item())
    mc_step = int(meta[1].item())
    master_seed = int(meta[2].item())
    n_replicas = int(shape[0].item())
    trail = tuple(int(shape[i].item()) for i in range(1, 8) if int(shape[i].item()) > 0)

    if is_primary():
        out_x, out_score, out_noise = x_k, score_scale, noise_scale
    else:
        out_x = torch.empty((n_replicas, *trail), device=device, dtype=torch.float32)
        out_score = torch.empty((n_replicas,), device=device, dtype=torch.float64)
        out_noise = torch.empty((n_replicas,), device=device, dtype=torch.float64)

    if n_replicas > 0:
        dist.broadcast(out_x, src=0)
        dist.broadcast(out_score, src=0)
        dist.broadcast(out_noise, src=0)
    return out_x, out_score, out_noise, start_step, mc_step, master_seed


def _gather_tensor_along_rows(
    local: torch.Tensor | None,
    *,
    n_replicas: int,
    batch_dim: int,
) -> torch.Tensor | None:
    if local is None:
        return None
    if not is_distributed():
        return local
    dist = _dist_module()
    ws = dist.get_world_size()
    r = dist.get_rank()
    idx = replica_shard_indices(n_replicas)
    if not idx:
        padded = local.new_zeros((local.shape[0], 0, *local.shape[2:]))
    else:
        padded = local
    max_rows = (n_replicas + ws - 1) // ws
    pad_rows = max_rows - int(padded.shape[1])
    if pad_rows > 0:
        pad = padded.new_zeros((padded.shape[0], pad_rows, *padded.shape[2:]))
        padded = torch.cat([padded, pad], dim=1)
    gathered = [torch.empty_like(padded) for _ in range(ws)]
    dist.all_gather(gathered, padded)
    out = padded.new_zeros((padded.shape[0], n_replicas, *padded.shape[2:]))
    for rk, chunk in enumerate(gathered):
        r_idx = list(range(rk, n_replicas, ws))
        for local_row, global_idx in enumerate(r_idx):
            sl = [slice(None)] * out.ndim
            sl[1] = slice(global_idx, global_idx + 1)
            sl_chunk = [slice(None)] * chunk.ndim
            sl_chunk[1] = slice(local_row, local_row + 1)
            out[tuple(sl)] = chunk[tuple(sl_chunk)]
    return out


def gather_batched_path(local: "TPSPath", *, n_replicas: int) -> "TPSPath":
    """All-gather a batched suffix path into global replica order."""
    from tps_cofolding.evaluation.tps.kernel import TPSPath

    if not is_distributed():
        return local

    traj = _gather_tensor_along_rows(local.trajectory, n_replicas=n_replicas, batch_dim=1)
    assert traj is not None

    def _gather_opt(t: torch.Tensor | None) -> torch.Tensor | None:
        if t is None:
            return None
        if t.ndim >= 2 and int(t.shape[1]) <= max(1, (n_replicas + world_size() - 1) // world_size()):
            return _gather_tensor_along_rows(t, n_replicas=n_replicas, batch_dim=1)
        return t

    return TPSPath(
        trajectory=traj,
        sigmas=local.sigmas,
        step_eps=_gather_opt(local.step_eps),
        step_noise_var=local.step_noise_var,
        step_rot=_gather_opt(local.step_rot),
        step_trans=_gather_opt(local.step_trans),
        step_aug_identity=local.step_aug_identity,
        step_logw=_gather_opt(local.step_logw),
        step_score_linear=_gather_opt(local.step_score_linear),
        step_score_quadratic=_gather_opt(local.step_score_quadratic),
        step_eps_quadratic=_gather_opt(local.step_eps_quadratic),
        step_noise_dof=_gather_opt(local.step_noise_dof),
        step_tilt_logw=_gather_opt(local.step_tilt_logw),
        step_tilt_dir=_gather_opt(local.step_tilt_dir),
        step_tilt_shift=_gather_opt(local.step_tilt_shift),
        step_noise_scale=_gather_opt(local.step_noise_scale),
        step_shell_quadratic=_gather_opt(local.step_shell_quadratic),
        step_virial=_gather_opt(local.step_virial),
    )


def merge_path_from_shards(
    paths: list,
    indices: list[list[int]],
    n_replicas: int,
) -> "TPSPath":
    """Stitch per-rank suffix paths into one batched :class:`TPSPath`."""
    from tps_cofolding.evaluation.tps.loop import concat_paths_along_batch

    chunks: list[TPSPath] = []
    for path, idx in zip(paths, indices, strict=True):
        if not idx:
            continue
        if len(idx) == int(path.trajectory.shape[1]):
            chunks.append(path)
        else:
            from tps_cofolding.evaluation.tps.loop import batched_suffix_for_replica

            for local_i, global_i in enumerate(idx):
                chunks.append(batched_suffix_for_replica(path, local_i))
    if len(chunks) == 1:
        return chunks[0]
    return concat_paths_along_batch(chunks)


def generate_suffix_distributed(
    generate_local,
    kernel,
    x_k: torch.Tensor | None,
    *,
    start_step: int,
    score_scale: torch.Tensor | None,
    noise_scale: torch.Tensor | None,
    mc_step: int,
    master_seed: int,
    step_eps_override=None,
    guide_fn=None,
    replay=None,
) -> "TPSPath":
    """Shard ``generate_suffix`` across ranks and merge on all ranks."""
    from tps_cofolding.evaluation.tps.af3_replay import slice_replay
    from tps_cofolding.evaluation.tps.row_rng import row_rng_context

    device = torch.device(
        f"cuda:{os.environ.get('LOCAL_RANK', '0')}" if torch.cuda.is_available() else "cpu",
    )
    if not ddp_shoot_enabled() or not is_distributed():
        assert x_k is not None
        return generate_local(
            kernel,
            x_k,
            start_step=start_step,
            score_scale=score_scale,
            noise_scale=noise_scale,
            mc_step=mc_step,
            master_seed=master_seed,
            step_eps_override=step_eps_override,
            guide_fn=guide_fn,
            replay=replay,
        )

    bx, bscore, bnoise, k, step, seed = broadcast_shoot_batch(
        x_k,
        score_scale,
        noise_scale,
        start_step=start_step,
        mc_step=mc_step,
        master_seed=master_seed,
        device=device,
    )
    n_replicas = int(bx.shape[0])
    shard = shard_shoot_inputs(bx, bscore, bnoise)
    if shard is None:
        from tps_cofolding.evaluation.tps.kernel import TPSPath

        empty = TPSPath(
            trajectory=bx.new_zeros((1, 0, *bx.shape[1:])),
            sigmas=bx.new_zeros((1,)),
        )
        return gather_batched_path(empty, n_replicas=n_replicas)

    offset = shard.indices[0]
    with row_rng_context(seed, step, offset):
        local = generate_local(
            kernel,
            shard.x_k,
            start_step=k,
            score_scale=shard.score_scale,
            noise_scale=shard.noise_scale,
            mc_step=step,
            master_seed=seed,
            step_eps_override=step_eps_override,
            guide_fn=guide_fn,
            replay=slice_replay(replay, int(shard.indices[0]), int(shard.indices[-1]) + 1) if replay else None,
        )
    return gather_batched_path(local, n_replicas=n_replicas)

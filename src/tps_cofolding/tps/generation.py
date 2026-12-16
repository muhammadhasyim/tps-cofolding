"""Chunked cross-replica generation of initial paths and shooting suffixes.

Paper: Eq. (1) [eq:main-generator], Eq. (4) [eq:main-seed], Eq. (7) [eq:main-proposal];
SI Alg. S1 [alg:iid-sampling].
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from typing import Any
import torch

from tps_cofolding.tps.path import TPSForwardKernel, TPSPath
from tps_cofolding.tps.splicing import batched_suffix_for_replica, concat_paths_along_batch
from tps_cofolding.tps.phase_timing import get_round_timer
from tps_cofolding.campaign.replicas import ReplicaConfig
from tps_cofolding.enhanced.tempering.distribution import drift_shift_scale

logger = logging.getLogger(__name__)

__all__ = [
    "cross_replica_shoot_batch_cap",
]


def _can_batch_initial_seeding(
    configs: Sequence[ReplicaConfig],
    *,
    n_walkers_per_replica: int,
) -> bool:
    """True when initial paths can be generated in one cross-replica launch."""
    if int(n_walkers_per_replica) != 1:
        return False
    if len(configs) < 2:
        return False
    noise_scales = {float(cfg.noise_scale) for cfg in configs}
    return len(noise_scales) == 1


def _seed_initial_paths(
    kernel: TPSForwardKernel,
    configs: Sequence[ReplicaConfig],
    *,
    n_walkers_per_replica: int,
) -> tuple[TPSPath, ...]:
    """Generate one initial denoising path per slot under reference measure mu_0.

    Paper: Eq. (4) [eq:main-seed]; SI Alg. S1 [alg:iid-sampling].
    """
    W = int(n_walkers_per_replica)
    n_replicas = len(configs)
    if _can_batch_initial_seeding(configs, n_walkers_per_replica=W):
        score_scale, noise_scale = _replica_scale_tensors(configs, device=kernel.device)
        batched = _generate_path_chunked(
            kernel,
            batch_size=n_replicas,
            score_scale=score_scale,
            noise_scale=noise_scale,
        )
        if batched.trajectory.shape[1] != n_replicas:
            raise RuntimeError(
                f"batched initial generate_path returned walker dim "
                f"{batched.trajectory.shape[1]} != n_replicas {n_replicas}",
            )
        return tuple(
            batched_suffix_for_replica(batched, r_idx) for r_idx in range(n_replicas)
        )
    return tuple(
        kernel.generate_path(batch_size=W, **_sampler_tempering_kwargs(cfg))
        for cfg in configs
    )


def _sampler_tempering_kwargs(config: ReplicaConfig) -> dict[str, float]:
    """Knobs to hand the sampler for this replica, omitting the untempered ones.

    An omitted knob is the sampler default, so a fixed-variance replica keeps its
    historical single-``score_scale`` call shape. A replica that tempers the
    variance must state ``gamma`` too: the sampler's default ``gamma = 1`` means
    a drift shift of ``c^2 - 1``, so passing ``noise_scale`` alone would move the
    drift as well as the variance.
    """
    gamma, c = config.tempering_params
    kwargs: dict[str, float] = {}
    if abs(c - 1.0) > 1e-15:
        kwargs["noise_scale"] = c
        kwargs["score_scale"] = gamma
    elif abs(drift_shift_scale(score_scale=gamma, noise_scale=c)) > 1e-15:
        kwargs["score_scale"] = gamma
    return kwargs


def _shoot_tempering_kwargs(config: ReplicaConfig) -> dict[str, float]:
    """Both knobs, resolved. ``run_tps`` always takes them, unlike the kernels."""
    gamma, c = config.tempering_params
    return {"score_scale": gamma, "noise_scale": c}


def _replica_scale_tensors(
    configs: Sequence[ReplicaConfig],
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resolved ``(gamma, c)`` of each replica as ``(R,)`` float64 tensors.

    The raw ``score_scale`` field is not the sampler's ``gamma`` under
    ``preset: noise``: it stays 1 while ``gamma = 1 / c^2``. A batched launch
    fed the raw field draws a noise replica with the mean shift ``c^2 - 1`` that
    its swap weights assume absent.
    """
    params = [cfg.tempering_params for cfg in configs]
    return (
        torch.tensor([float(g) for g, _ in params], device=device, dtype=torch.float64),
        torch.tensor([float(c) for _, c in params], device=device, dtype=torch.float64),
    )


def cross_replica_shoot_batch_cap() -> int:
    """Max replicas per ``generate_suffix`` call (default 8; env-overridable)."""
    raw = os.environ.get("TPS_CROSS_REPLICA_SHOOT_BATCH", "8").strip()
    try:
        cap = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"TPS_CROSS_REPLICA_SHOOT_BATCH must be an integer; got {raw!r}",
        ) from exc
    if cap < 1:
        raise ValueError(f"TPS_CROSS_REPLICA_SHOOT_BATCH must be >= 1; got {cap}")
    return cap


_SHOOT_CHUNKING_WARNED = False


def _warn_once_if_chunked(n_replicas: int, n_chunks: int) -> None:
    """Say so, once, when a ladder is being split across several launches.

    ``cross_replica_shoot_batch_cap`` defaults to 8, so a 58-replica ladder that
    does not set ``TPS_CROSS_REPLICA_SHOOT_BATCH`` runs eight sequential
    denoiser launches per round instead of one, at eight times the launch
    overhead and with no more parallelism on the device.
    """
    global _SHOOT_CHUNKING_WARNED
    if n_chunks <= 1 or _SHOOT_CHUNKING_WARNED:
        return
    _SHOOT_CHUNKING_WARNED = True
    logger.warning(
        "%d replicas are being shot in %d generate_suffix chunks "
        "(TPS_CROSS_REPLICA_SHOOT_BATCH=%d). Set it to %d to shoot the ladder "
        "in one launch.",
        n_replicas,
        n_chunks,
        cross_replica_shoot_batch_cap(),
        n_replicas,
    )


def _generate_path_local(
    kernel: TPSForwardKernel,
    *,
    batch_size: int,
    score_scale: torch.Tensor,
    noise_scale: torch.Tensor,
    mc_step: int | None = None,
    master_seed: int | None = None,
) -> TPSPath:
    """Chunked ``generate_path`` without distributed wrappers."""
    from tps_cofolding.diffusion.row_rng import row_rng_chunk_context
    from tps_cofolding.tps.stream_pool import StreamPool, chunk_bounds, prepare_scale_chunk, stream_prefetch_enabled

    r = int(batch_size)
    cap = cross_replica_shoot_batch_cap()
    timer = get_round_timer()
    bounds = chunk_bounds(r, cap)
    if len(bounds) == 1:
        timer.count("path_chunks", 1)
        with row_rng_chunk_context(master_seed, mc_step, 0):
            return kernel.generate_path(
                batch_size=r,
                score_scale=score_scale,
                noise_scale=noise_scale,
            )
    pool = StreamPool() if stream_prefetch_enabled() else None
    chunks: list[TPSPath] = []
    pending = None
    if pool is not None and len(bounds) > 1:
        start0, end0 = bounds[0]
        pending = pool.prefetch(
            lambda s=start0, e=end0: prepare_scale_chunk(
                pool, score_scale, noise_scale, s, e,
            ),
        )
    for i, (start, end) in enumerate(bounds):
        if pool is not None and pending is not None:
            scales = pool.wait(pending)
            assert isinstance(scales, tuple)
            chunk_score, chunk_noise = scales
            if i + 1 < len(bounds):
                ns, ne = bounds[i + 1]
                pending = pool.prefetch(
                    lambda s=ns, e=ne: prepare_scale_chunk(
                        pool, score_scale, noise_scale, s, e,
                    ),
                )
            else:
                pending = None
        else:
            chunk_score = score_scale[start:end]
            chunk_noise = noise_scale[start:end]
        with row_rng_chunk_context(master_seed, mc_step, start):
            chunks.append(
                kernel.generate_path(
                    batch_size=end - start,
                    score_scale=chunk_score,
                    noise_scale=chunk_noise,
                ),
            )
    timer.count("path_chunks", len(chunks))
    _warn_once_if_chunked(r, len(chunks))
    return concat_paths_along_batch(chunks)


def _generate_path_chunked(
    kernel: TPSForwardKernel,
    *,
    batch_size: int,
    score_scale: torch.Tensor,
    noise_scale: torch.Tensor,
    mc_step: int | None = None,
    master_seed: int | None = None,
) -> TPSPath:
    """``generate_path`` in chunks of :func:`cross_replica_shoot_batch_cap`."""
    return _generate_path_local(
        kernel,
        batch_size=batch_size,
        score_scale=score_scale,
        noise_scale=noise_scale,
        mc_step=mc_step,
        master_seed=master_seed,
    )


def _generate_suffix_local(
    kernel: TPSForwardKernel,
    x_k: torch.Tensor,
    *,
    start_step: int,
    score_scale: torch.Tensor,
    noise_scale: torch.Tensor,
    mc_step: int | None = None,
    master_seed: int | None = None,
    step_eps_override: Sequence[torch.Tensor] | None = None,
    replay: dict[str, Any] | None = None,
) -> TPSPath:
    """Chunked ``generate_suffix`` over ``x_k`` (``[R, N_atom, 3]``) from ``start_step``.

    Paper: Eq. (1) [eq:main-generator], Eq. (7) [eq:main-proposal].

    ``replay`` holds Algorithm 18 replay inputs (``step_aug_override``,
    ``prefix_velocity``) batched like ``x_k``; they are sliced per chunk.
    """
    from tps_cofolding.tps.replay import slice_replay
    from tps_cofolding.diffusion.row_rng import row_rng_chunk_context
    from tps_cofolding.tps.stream_pool import StreamPool, chunk_bounds, prepare_scale_chunk, stream_prefetch_enabled

    r = int(x_k.shape[0])
    cap = cross_replica_shoot_batch_cap()
    timer = get_round_timer()
    bounds = chunk_bounds(r, cap)
    if len(bounds) == 1:
        timer.count("suffix_chunks", 1)
        suffix_kwargs: dict[str, Any] = {}
        if step_eps_override is not None:
            suffix_kwargs["step_eps_override"] = list(step_eps_override)
        if replay:
            suffix_kwargs.update(replay)
        with row_rng_chunk_context(master_seed, mc_step, 0):
            return kernel.generate_suffix(
                x_k,
                start_step=start_step,
                score_scale=score_scale,
                noise_scale=noise_scale,
                **suffix_kwargs,
            )
    pool = StreamPool() if stream_prefetch_enabled() else None
    chunks: list[TPSPath] = []
    pending = None
    if pool is not None and len(bounds) > 1:
        start0, end0 = bounds[0]
        pending = pool.prefetch(
            lambda s=start0, e=end0: (
                prepare_scale_chunk(pool, score_scale, noise_scale, s, e),
                pool.slice_contiguous(x_k, s, e),
            ),
        )
    for i, (start, end) in enumerate(bounds):
        if pool is not None and pending is not None:
            prepared = pool.wait(pending)
            assert isinstance(prepared, tuple)
            (chunk_score, chunk_noise), chunk_x = prepared
            if i + 1 < len(bounds):
                ns, ne = bounds[i + 1]
                pending = pool.prefetch(
                    lambda s=ns, e=ne: (
                        prepare_scale_chunk(pool, score_scale, noise_scale, s, e),
                        pool.slice_contiguous(x_k, s, e),
                    ),
                )
            else:
                pending = None
        else:
            chunk_score = score_scale[start:end]
            chunk_noise = noise_scale[start:end]
            chunk_x = x_k[start:end]
        chunk_kwargs: dict[str, Any] = {}
        if step_eps_override is not None:
            chunk_kwargs["step_eps_override"] = [
                eps[start:end] for eps in step_eps_override
            ]
        if replay:
            chunk_kwargs.update(slice_replay(replay, start, end))
        with row_rng_chunk_context(master_seed, mc_step, start):
            chunks.append(
                kernel.generate_suffix(
                    chunk_x,
                    start_step=start_step,
                    score_scale=chunk_score,
                    noise_scale=chunk_noise,
                    **chunk_kwargs,
                ),
            )
    timer.count("suffix_chunks", len(chunks))
    _warn_once_if_chunked(r, len(chunks))
    return concat_paths_along_batch(chunks)


def _generate_suffix_chunked(
    kernel: TPSForwardKernel,
    x_k: torch.Tensor,
    *,
    start_step: int,
    score_scale: torch.Tensor,
    noise_scale: torch.Tensor,
    mc_step: int | None = None,
    master_seed: int | None = None,
    step_eps_override: Sequence[torch.Tensor] | None = None,
    replay: dict[str, Any] | None = None,
) -> TPSPath:
    """``generate_suffix`` in chunks of :func:`cross_replica_shoot_batch_cap`."""
    return _generate_suffix_local(
        kernel,
        x_k,
        start_step=start_step,
        score_scale=score_scale,
        noise_scale=noise_scale,
        mc_step=mc_step,
        master_seed=master_seed,
        step_eps_override=step_eps_override,
        replay=replay,
    )

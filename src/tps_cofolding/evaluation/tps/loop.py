"""Architecture-agnostic TPS MCMC loop (forward shooting + pCN + reshuffle + OPES)."""

from __future__ import annotations

import json
import logging
import math
import random
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from tps_cofolding.evaluation.tps.kernel import TPSForwardKernel, TPSPath
from tps_cofolding.evaluation.tps.particle_gibbs import csmc_suffix_update
from tps_cofolding.physics.bias import CVValue, EnhancedSamplingBias
from tps_cofolding.physics.bias.introspection import (
    as_composite_kernel_expanded_bias,
    as_expanded_score_pt_bias,
)
from tps_cofolding.physics.tilt import PathStatSums, drift_shift_scale

logger = logging.getLogger(__name__)

__all__ = [
    "ShootIndexConfig",
    "batched_suffix_for_replica",
    "concat_paths_along_batch",
    "parse_shoot_index_config",
    "run_tps",
    "run_tps_walkers",
    "tps_step",
]

_DEFAULT_EDM_P_MEAN = -1.2
_DEFAULT_EDM_P_STD = 1.5
_DEFAULT_EDM_SIGMA_DATA = 16.0
_SHOOT_INDEX_MODES = frozenset({"uniform", "edm"})
#: Redraw cap of the edm law conditioned on a noisy suffix. On the 200-step
#: ladders 16% of draws snap into the tail, so the cap is never reached.
_EDM_MAX_REDRAWS = 10_000


@dataclass(frozen=True)
class ShootIndexConfig:
    """How to draw the TPS shooting index ``k``.

    ``p_zero`` adds a state-independent mixture probability of drawing
    ``k = 0`` (useful with ``pcn.augmentation = "pcn"`` so ``x_0`` and step 0
    mix reliably even under EDM lognormal sampling where ``P(k=0) ~ 1e-5``).

    ``independent_shoot_index`` draws an independent ``k_r ~ pi`` per walker
    each round instead of sharing a single scalar ``k`` across all walkers.
    """

    mode: str = "uniform"
    p_mean: float = _DEFAULT_EDM_P_MEAN
    p_std: float = _DEFAULT_EDM_P_STD
    sigma_data: float = _DEFAULT_EDM_SIGMA_DATA
    p_zero: float = 0.0
    independent_shoot_index: bool = False

    def __post_init__(self) -> None:
        if not (0.0 <= float(self.p_zero) <= 1.0):
            raise ValueError(f"shoot_p_zero must be in [0, 1]; got {self.p_zero}")


def parse_shoot_index_config(study_block: Mapping[str, Any] | None) -> ShootIndexConfig:
    """Read ``study.shoot_index_mode`` and optional EDM / ``shoot_p_zero`` / ``independent_shoot_index`` settings."""
    block = study_block or {}
    mode = str(block.get("shoot_index_mode", "uniform")).strip().lower()
    if mode not in _SHOOT_INDEX_MODES:
        allowed = ", ".join(sorted(_SHOOT_INDEX_MODES))
        raise ValueError(f"shoot_index_mode must be one of {{{allowed}}}; got {mode!r}")
    return ShootIndexConfig(
        mode=mode,
        p_mean=float(block.get("shoot_edm_p_mean", _DEFAULT_EDM_P_MEAN)),
        p_std=float(block.get("shoot_edm_p_std", _DEFAULT_EDM_P_STD)),
        sigma_data=float(block.get("shoot_edm_sigma_data", _DEFAULT_EDM_SIGMA_DATA)),
        p_zero=float(block.get("shoot_p_zero", 0.0)),
        independent_shoot_index=bool(block.get("independent_shoot_index", False)),
    )

def batched_suffix_for_replica(suffix: TPSPath, replica_idx: int) -> TPSPath:
    """Slice a batched ``generate_suffix`` path to one walker/replica."""
    r = int(replica_idx)

    def _slice_batch_dim(t: torch.Tensor | None, *, batch_dim: int) -> torch.Tensor | None:
        if t is None:
            return None
        if int(t.shape[batch_dim]) <= 1:
            return t
        sl = [slice(None)] * t.ndim
        sl[batch_dim] = slice(r, r + 1)
        return t[tuple(sl)].contiguous()

    tilt = suffix.step_tilt_logw
    if tilt is not None and tilt.ndim == 2 and int(tilt.shape[1]) > 1:
        tilt = tilt[:, r : r + 1].contiguous()

    def _slice_stat(t: torch.Tensor | None) -> torch.Tensor | None:
        if t is None:
            return None
        if t.ndim == 1:
            return t
        return t[:, r].contiguous()

    return TPSPath(
        trajectory=suffix.trajectory[:, r : r + 1].contiguous(),
        sigmas=suffix.sigmas,
        step_eps=_slice_batch_dim(suffix.step_eps, batch_dim=1),
        step_noise_var=suffix.step_noise_var,
        step_rot=_slice_batch_dim(suffix.step_rot, batch_dim=1),
        step_trans=_slice_batch_dim(suffix.step_trans, batch_dim=1),
        step_quat=_slice_batch_dim(suffix.step_quat, batch_dim=1),
        step_aug_identity=suffix.step_aug_identity,
        step_logw=_slice_stat(suffix.step_logw),
        step_score_linear=_slice_stat(suffix.step_score_linear),
        step_score_quadratic=_slice_stat(suffix.step_score_quadratic),
        step_eps_quadratic=_slice_stat(suffix.step_eps_quadratic),
        step_noise_dof=_slice_stat(suffix.step_noise_dof),
        step_tilt_logw=tilt,
        step_tilt_dir=_slice_batch_dim(suffix.step_tilt_dir, batch_dim=1),
        step_tilt_shift=_slice_stat(suffix.step_tilt_shift),
        step_noise_scale=_slice_stat(suffix.step_noise_scale),
        step_shell_quadratic=_slice_stat(suffix.step_shell_quadratic),
        step_virial=_slice_stat(suffix.step_virial),
    )


def concat_paths_along_batch(paths: list[TPSPath]) -> TPSPath:
    """Concatenate ``generate_suffix`` chunks along the walker/replica axis."""
    if not paths:
        raise ValueError("concat_paths_along_batch requires at least one path")
    if len(paths) == 1:
        return paths[0]
    n_steps = paths[0].n_steps
    aug_identity = paths[0].step_aug_identity
    for path in paths[1:]:
        if path.n_steps != n_steps:
            raise ValueError(f"path length mismatch: {path.n_steps} != {n_steps}")
        if not torch.equal(path.sigmas, paths[0].sigmas):
            raise ValueError("sigmas must match when concatenating path chunks")
        if path.step_aug_identity != aug_identity:
            raise ValueError(
                "cannot concatenate chunks with and without an implicit "
                "identity SE(3) augmentation",
            )

    def _cat_batch_dim(
        tensors: list[torch.Tensor | None],
        *,
        batch_dim: int,
    ) -> torch.Tensor | None:
        if all(t is None for t in tensors):
            return None
        if any(t is None for t in tensors):
            raise ValueError("optional tensor presence must match across chunks")
        return torch.cat(list(tensors), dim=batch_dim)

    def _cat_stat(
        tensors: list[torch.Tensor | None],
        batches: list[int],
    ) -> torch.Tensor | None:
        if all(t is None for t in tensors):
            return None
        if any(t is None for t in tensors):
            raise ValueError("stat presence must match across chunks")
        rows: list[torch.Tensor] = []
        for tensor, batch in zip(tensors, batches, strict=True):
            assert tensor is not None
            if tensor.ndim == 1:
                row = tensor.unsqueeze(1)
                if batch > 1:
                    row = row.expand(-1, batch).contiguous()
                rows.append(row)
            else:
                rows.append(tensor)
        stacked = torch.cat(rows, dim=1)
        if int(stacked.shape[1]) == 1:
            return stacked.reshape(-1)
        return stacked.contiguous()

    batches = [int(path.trajectory.shape[1]) for path in paths]
    return TPSPath(
        trajectory=torch.cat([path.trajectory for path in paths], dim=1),
        sigmas=paths[0].sigmas,
        step_eps=_cat_batch_dim([path.step_eps for path in paths], batch_dim=1),
        step_noise_var=paths[0].step_noise_var,
        step_rot=_cat_batch_dim([path.step_rot for path in paths], batch_dim=1),
        step_trans=_cat_batch_dim([path.step_trans for path in paths], batch_dim=1),
        step_quat=(
            None
            if any(path.step_quat is None for path in paths)
            else torch.cat([path.step_quat for path in paths], dim=1)  # type: ignore[misc]
        ),
        step_aug_identity=aug_identity,
        step_logw=_cat_stat([path.step_logw for path in paths], batches),
        step_score_linear=_cat_stat([path.step_score_linear for path in paths], batches),
        step_score_quadratic=_cat_stat(
            [path.step_score_quadratic for path in paths], batches,
        ),
        step_eps_quadratic=_cat_stat(
            [path.step_eps_quadratic for path in paths], batches,
        ),
        step_noise_dof=_cat_stat([path.step_noise_dof for path in paths], batches),
        step_tilt_logw=_cat_stat([path.step_tilt_logw for path in paths], batches),
        step_tilt_dir=_cat_batch_dim([path.step_tilt_dir for path in paths], batch_dim=1),
        step_tilt_shift=_cat_stat([path.step_tilt_shift for path in paths], batches),
        step_noise_scale=_cat_stat([path.step_noise_scale for path in paths], batches),
        step_shell_quadratic=_cat_stat(
            [path.step_shell_quadratic for path in paths], batches,
        ),
        step_virial=_cat_stat([path.step_virial for path in paths], batches),
    )


def _device_uniforms(
    shape: tuple[int, ...] | int,
    device: torch.device,
    dtype: torch.dtype,
    rng: random.Random,
) -> torch.Tensor:
    """Draw ``U(0, 1)`` on ``device``, seeding the torch generator from ``rng``."""
    seed = int(rng.getrandbits(63))
    if device.type == "cpu":
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        return torch.rand(shape, generator=gen, dtype=dtype)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    return torch.rand(shape, generator=gen, device=device, dtype=dtype)


def _metropolis_accept_log_ratio(log_ratio: float, rng: random.Random) -> bool:
    """Metropolis accept from a host float log-ratio (no GPU sync)."""
    if log_ratio >= 0.0:
        return True
    return math.log(rng.random()) < log_ratio


def _metropolis_accept_from_factor(
    opes_factor: torch.Tensor,
    rng: random.Random,
) -> tuple[bool, float]:
    """Single D2H sync: factor -> log_ratio float, then CPU Metropolis."""
    log_ratio = float(opes_factor.log().reshape(()).item())
    return _metropolis_accept_log_ratio(log_ratio, rng), log_ratio


def _sigmas_list(path: TPSPath) -> list[float]:
    return [float(s) for s in path.sigmas.detach().cpu().tolist()]


_ZERO_PATH_STAT_SUMS = PathStatSums(eps_quadratic=0.0, linear=0.0, quadratic=0.0, noise_dof=0.0)


def _path_stat_sums(path: TPSPath) -> PathStatSums:
    """``path.stat_sums()``, defaulting to all-zero sums for an untempered path."""
    return path.stat_sums() or _ZERO_PATH_STAT_SUMS


def _sigmas_list_from_tensor(sigmas: torch.Tensor) -> list[float]:
    return [float(s) for s in sigmas.detach().cpu().tolist()]


def _splice_sigmas_list(prefix: list[float], suffix: list[float], shoot_index: int) -> list[float]:
    """Build candidate sigma ladder on CPU without transferring the full path."""
    return prefix[: int(shoot_index)] + suffix


def _align_step_stat_pair(
    pref: torch.Tensor,
    suff: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Match ``(L,)`` seed-split stats with ``(L, B)`` pair-suffix slices."""
    if pref.ndim == suff.ndim:
        return pref, suff
    if pref.ndim == 1 and suff.ndim == 2:
        return pref.unsqueeze(-1).expand(-1, int(suff.shape[-1])), suff
    if pref.ndim == 2 and suff.ndim == 1:
        return pref, suff.unsqueeze(-1).expand(-1, int(pref.shape[-1]))
    raise ValueError(
        f"step stat rank mismatch: {tuple(pref.shape)} vs {tuple(suff.shape)}"
    )


def _cat_step_stats(pref: torch.Tensor, suff: torch.Tensor) -> torch.Tensor:
    pref, suff = _align_step_stat_pair(pref, suff)
    stacked = torch.cat([pref, suff], dim=0)
    if stacked.ndim == 2 and int(stacked.shape[1]) == 1:
        return stacked.reshape(-1)
    return stacked


def _zeros_step_stat(
    n: int,
    like: torch.Tensor | None,
    *,
    device: torch.device,
) -> torch.Tensor:
    if like is not None and like.ndim == 2:
        return torch.zeros(n, int(like.shape[1]), dtype=torch.float64, device=device)
    return torch.zeros(n, dtype=torch.float64, device=device)


def _unknown_step_stat(
    n: int,
    like: torch.Tensor | None,
    *,
    device: torch.device,
) -> torch.Tensor:
    """NaN per-step tags: the rung that drew these steps was not recorded."""
    return torch.full_like(_zeros_step_stat(n, like, device=device), float("nan"))


def _splice_optional_stat(
    pref: torch.Tensor | None,
    suff: torch.Tensor | None,
    k: int,
    n_suff: int,
    *,
    device: torch.device,
) -> torch.Tensor | None:
    """Splice a per-step statistic; a side that lacks it contributes NaN."""
    if pref is None and suff is None:
        return None
    if pref is None:
        pref = _unknown_step_stat(k, suff, device=device)
    else:
        pref = pref[:k].to(device=device, dtype=torch.float64)
    if suff is None:
        suff = _unknown_step_stat(n_suff, pref, device=device)
    else:
        suff = suff.to(device=device, dtype=torch.float64)
    return _cat_step_stats(pref, suff)


def _splice_tilt_fields(
    prefix: TPSPath,
    suffix: TPSPath,
    k: int,
    *,
    frame: torch.Tensor,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Splice ``(step_tilt_dir, step_tilt_shift, step_noise_scale)``.

    A side that carries no tilt fields (an older path, or a move that does not
    record them) contributes steps of unknown rung, which re-standardization
    then leaves as stored.
    """
    if prefix.step_tilt_dir is None and suffix.step_tilt_dir is None:
        return None, None, None
    device = frame.device
    n_suff = max(0, int(suffix.trajectory.shape[0]) - 1)
    pref_shift = prefix.step_tilt_shift
    suff_shift = suffix.step_tilt_shift
    if prefix.step_tilt_dir is None:
        pref_dir = frame.new_zeros((k, *frame.shape))
        pref_shift = _unknown_step_stat(k, suff_shift, device=device)
        pref_noise = _unknown_step_stat(k, suff_shift, device=device)
    else:
        assert pref_shift is not None and prefix.step_noise_scale is not None
        pref_dir = prefix.step_tilt_dir[:k].to(device=device, dtype=frame.dtype)
        pref_shift = pref_shift[:k].to(device=device, dtype=torch.float64)
        pref_noise = prefix.step_noise_scale[:k].to(device=device, dtype=torch.float64)
    if suffix.step_tilt_dir is None:
        suff_dir = frame.new_zeros((n_suff, *frame.shape))
        suff_shift = _unknown_step_stat(n_suff, pref_shift, device=device)
        suff_noise = _unknown_step_stat(n_suff, pref_shift, device=device)
    else:
        assert suff_shift is not None and suffix.step_noise_scale is not None
        suff_dir = suffix.step_tilt_dir.to(device=device, dtype=frame.dtype)
        suff_shift = suff_shift.to(device=device, dtype=torch.float64)
        suff_noise = suffix.step_noise_scale.to(device=device, dtype=torch.float64)
    return (
        torch.cat([pref_dir, suff_dir], dim=0),
        _cat_step_stats(pref_shift, suff_shift),
        _cat_step_stats(pref_noise, suff_noise),
    )


def _splice_path(prefix: TPSPath, suffix: TPSPath, shoot_index: int) -> TPSPath:
    k = int(shoot_index)
    device = prefix.trajectory.device
    trajectory = torch.cat(
        [prefix.trajectory[:k], suffix.trajectory.to(device=device)],
        dim=0,
    )
    sigmas = torch.cat(
        [prefix.sigmas[:k].to(device=device), suffix.sigmas.to(device=device)],
        dim=0,
    )
    step_eps = None
    step_noise_var = None
    step_rot = None
    step_trans = None
    step_quat = None
    if prefix.step_eps is not None and suffix.step_eps is not None:
        # Prefix contributes steps 0..k-1; suffix contributes its own steps.
        step_eps = torch.cat(
            [prefix.step_eps[:k].to(device=device), suffix.step_eps.to(device=device)],
            dim=0,
        )
        assert prefix.step_noise_var is not None and suffix.step_noise_var is not None
        step_noise_var = torch.cat(
            [
                prefix.step_noise_var[:k].to(device=device),
                suffix.step_noise_var.to(device=device),
            ],
            dim=0,
        )
    step_aug_identity = prefix.step_aug_identity and suffix.step_aug_identity
    if not step_aug_identity:
        prefix_rot, prefix_trans = prefix.rotations(), prefix.translations()
        suffix_rot, suffix_trans = suffix.rotations(), suffix.translations()
        if prefix_rot is not None and suffix_rot is not None:
            assert prefix_trans is not None and suffix_trans is not None
            step_rot = torch.cat(
                [prefix_rot[:k].to(device=device), suffix_rot.to(device=device)],
                dim=0,
            )
            step_trans = torch.cat(
                [prefix_trans[:k].to(device=device), suffix_trans.to(device=device)],
                dim=0,
            )
            if k == 0 and suffix.step_quat is not None:
                step_quat = suffix.step_quat.to(device=device)
            elif prefix.step_quat is not None and suffix.step_quat is not None:
                step_quat = torch.cat(
                    [prefix.step_quat[:k].to(device=device), suffix.step_quat.to(device=device)],
                    dim=0,
                )
    step_logw = None
    if prefix.step_logw is not None or suffix.step_logw is not None:
        # Either side may omit step_logw (e.g. checkpointed prefix + non-tempering
        # suffix). Fill missing halves with zeros so the spliced path stays
        # well-formed; only steps that actually recorded a weight contribute.
        # Suffix step_logw length matches n_steps = n_frames - 1 of the suffix.
        pref = prefix.step_logw
        suff = suffix.step_logw
        n_suff_steps = max(0, int(suffix.trajectory.shape[0]) - 1)
        if pref is None:
            pref = _zeros_step_stat(k, suff, device=device)
        else:
            pref = pref[:k].to(device=device, dtype=torch.float64)
        if suff is None:
            suff = _zeros_step_stat(n_suff_steps, pref, device=device)
        else:
            suff = suff.to(device=device, dtype=torch.float64)
        step_logw = _cat_step_stats(pref, suff)
    step_score_linear = None
    step_score_quadratic = None
    if prefix.has_score_tempering_stats or suffix.has_score_tempering_stats:
        n_pref_stats = k
        pref_l = prefix.step_score_linear
        pref_q = prefix.step_score_quadratic
        suff_l = suffix.step_score_linear
        suff_q = suffix.step_score_quadratic
        n_suff_steps = max(0, int(suffix.trajectory.shape[0]) - 1)
        if pref_l is None:
            pref_l = _zeros_step_stat(n_pref_stats, suff_l, device=device)
            pref_q = _zeros_step_stat(n_pref_stats, suff_q, device=device)
        else:
            pref_l = pref_l[:n_pref_stats].to(device=device, dtype=torch.float64)
            pref_q = pref_q[:n_pref_stats].to(device=device, dtype=torch.float64)  # type: ignore[union-attr]
        # Suffix steps with zero churn noise omit (L_k, Q_k) in Heun paths; zero-fill
        # so spliced paths stay rescorable (same pattern as step_logw above).
        if suff_l is None:
            suff_l = _zeros_step_stat(n_suff_steps, pref_l, device=device)
            suff_q = _zeros_step_stat(n_suff_steps, pref_q, device=device)
        else:
            suff_l = suff_l.to(device=device, dtype=torch.float64)
            suff_q = suff_q.to(device=device, dtype=torch.float64)  # type: ignore[union-attr]
        step_score_linear = _cat_step_stats(pref_l, suff_l)
        step_score_quadratic = _cat_step_stats(pref_q, suff_q)
    step_eps_quadratic = None
    step_noise_dof = None
    if prefix.has_joint_tempering_stats or suffix.has_joint_tempering_stats:
        # Same zero-fill contract as (L_k, Q_k): a side that recorded nothing
        # had no churn on those steps, so its E_k and D_k are genuinely zero.
        n_suff_steps = max(0, int(suffix.trajectory.shape[0]) - 1)
        pref_e = prefix.step_eps_quadratic
        pref_d = prefix.step_noise_dof
        suff_e = suffix.step_eps_quadratic
        suff_d = suffix.step_noise_dof
        if pref_e is None:
            pref_e = _zeros_step_stat(k, suff_e, device=device)
            pref_d = _zeros_step_stat(k, suff_d, device=device)
        else:
            pref_e = pref_e[:k].to(device=device, dtype=torch.float64)
            pref_d = pref_d[:k].to(device=device, dtype=torch.float64)  # type: ignore[union-attr]
        if suff_e is None:
            suff_e = _zeros_step_stat(n_suff_steps, pref_e, device=device)
            suff_d = _zeros_step_stat(n_suff_steps, pref_d, device=device)
        else:
            suff_e = suff_e.to(device=device, dtype=torch.float64)
            suff_d = suff_d.to(device=device, dtype=torch.float64)  # type: ignore[union-attr]
        step_eps_quadratic = _cat_step_stats(pref_e, suff_e)
        step_noise_dof = _cat_step_stats(pref_d, suff_d)
    step_tilt_logw = None
    if prefix.step_tilt_logw is not None or suffix.step_tilt_logw is not None:
        n_suff_steps = max(0, int(suffix.trajectory.shape[0]) - 1)
        pref_t = prefix.step_tilt_logw
        suff_t = suffix.step_tilt_logw
        if pref_t is None:
            pref_t = _zeros_step_stat(k, suff_t, device=device)
        else:
            pref_t = pref_t[:k].to(device=device, dtype=torch.float64)
        if suff_t is None:
            suff_t = _zeros_step_stat(n_suff_steps, pref_t, device=device)
        else:
            suff_t = suff_t.to(device=device, dtype=torch.float64)
        step_tilt_logw = _cat_step_stats(pref_t, suff_t)
    step_tilt_dir, step_tilt_shift, step_noise_scale = _splice_tilt_fields(
        prefix, suffix, k, frame=trajectory[0],
    )
    n_suff_all = max(0, int(suffix.trajectory.shape[0]) - 1)
    step_shell_quadratic = _splice_optional_stat(
        prefix.step_shell_quadratic, suffix.step_shell_quadratic, k, n_suff_all,
        device=device,
    )
    step_virial = _splice_optional_stat(
        prefix.step_virial, suffix.step_virial, k, n_suff_all, device=device,
    )
    return TPSPath(
        trajectory=trajectory,
        sigmas=sigmas,
        step_eps=step_eps,
        step_noise_var=step_noise_var,
        step_rot=step_rot,
        step_trans=step_trans,
        step_quat=step_quat,
        step_aug_identity=step_aug_identity,
        step_logw=step_logw,
        step_score_linear=step_score_linear,
        step_score_quadratic=step_score_quadratic,
        step_eps_quadratic=step_eps_quadratic,
        step_noise_dof=step_noise_dof,
        step_tilt_logw=step_tilt_logw,
        step_tilt_dir=step_tilt_dir,
        step_tilt_shift=step_tilt_shift,
        step_noise_scale=step_noise_scale,
        step_shell_quadratic=step_shell_quadratic,
        step_virial=step_virial,
    )


def _record_step_diag(
    step_diag: dict[str, Any] | None,
    *,
    reject_reason: str,
    clash_count: int | None = None,
) -> None:
    if step_diag is None:
        return
    step_diag["reject_reason"] = reject_reason
    if clash_count is not None:
        step_diag["clash_count"] = int(clash_count)


def _terminal_clash_count(terminal: torch.Tensor) -> int:
    from tps_cofolding.backends.boltz.cv_geometric import clash_count

    frame = terminal.detach()
    if frame.ndim == 3 and frame.shape[0] == 1:
        frame = frame.squeeze(0)
    shim = type("_CoordShim", (), {})()
    shim.coordinates = frame.cpu().numpy()
    return int(clash_count(shim).reshape(()).item())


def _sample_shoot_index(
    L: int,
    rng: random.Random,
    *,
    shoot_min_frac: float = 0.0,
    sigmas: Sequence[float] | torch.Tensor | None = None,
    mode: str = "uniform",
    p_mean: float = _DEFAULT_EDM_P_MEAN,
    p_std: float = _DEFAULT_EDM_P_STD,
    sigma_data: float = _DEFAULT_EDM_SIGMA_DATA,
    config: ShootIndexConfig | None = None,
    noise_var: Sequence[float] | torch.Tensor | None = None,
) -> int:
    """Sample a shooting point ``k``.

    ``mode='uniform'`` draws ``k`` in ``[1, L-1]``, optionally biased late by
    ``shoot_min_frac`` (classic TPS shooting-point selection).

    ``mode='edm'`` draws Boltz/EDM training noise
    ``σ = σ_data · exp(P_mean + P_std · Z)`` and snaps to the nearest path
    node in ``log σ`` over ``k ∈ [0, L-1]`` (skipping non-positive terminal
    σ). That is the score-matching noise law discretized onto the actual
    generation ladder.

    ``noise_var`` is the path's per-step injected variance
    (``TPSPath.step_noise_var``). When it is given the law is conditioned on a
    suffix that injects noise. Past the last noisy step (Algorithm 18's tail,
    ``σ_{k+1} <= γ_min``) a suffix move replays the stored rigid motions with
    no noise and regenerates the current path, so those indices are never
    returned: ``uniform`` stops at the last noisy index, and ``edm`` discards a
    draw that snaps into the tail and redraws ``Z``. Noisy indices keep their
    relative odds, and a first draw that lands on one is returned unchanged.
    """
    p_zero = 0.0
    if config is not None:
        mode = config.mode
        p_mean = config.p_mean
        p_std = config.p_std
        sigma_data = config.sigma_data
        p_zero = float(config.p_zero)
    if L <= 1:
        return L
    if p_zero > 0.0 and rng.random() < p_zero:
        return 0
    last_noisy = _last_noisy_step(noise_var, L)
    mode_norm = str(mode).strip().lower()
    if mode_norm == "uniform":
        lo = 1
        if shoot_min_frac > 0.0:
            frac = min(max(float(shoot_min_frac), 0.0), 1.0)
            lo = min(max(1, math.ceil(frac * (L - 1))), L - 1)
        hi = L - 1 if last_noisy is None else min(L - 1, last_noisy)
        if hi < lo:
            raise ValueError(
                f"no shoot index in [{lo}, {L - 1}] has a suffix that injects noise "
                f"(last noisy step {last_noisy})",
            )
        return rng.randint(lo, hi)
    if mode_norm != "edm":
        allowed = ", ".join(sorted(_SHOOT_INDEX_MODES))
        raise ValueError(f"shoot index mode must be one of {{{allowed}}}; got {mode!r}")
    if sigmas is None:
        raise ValueError("edm shoot index requires path sigmas")
    if isinstance(sigmas, torch.Tensor):
        values = [float(s) for s in sigmas.detach().cpu().reshape(-1).tolist()]
    else:
        values = [float(s) for s in sigmas]
    lo = 0
    if shoot_min_frac > 0.0:
        frac = min(max(float(shoot_min_frac), 0.0), 1.0)
        lo = min(max(0, math.ceil(frac * (L - 1))), L - 1)
    candidates: list[int] = []
    log_sigmas: list[float] = []
    upper = min(int(L), len(values))
    for idx in range(lo, upper):
        sigma_k = values[idx]
        if sigma_k > 0.0:
            candidates.append(idx)
            log_sigmas.append(math.log(sigma_k))
    if not candidates:
        return lo
    if last_noisy is not None and candidates[0] > last_noisy:
        raise ValueError(
            f"no shoot index in [{lo}, {upper - 1}] has a suffix that injects noise "
            f"(last noisy step {last_noisy})",
        )
    for _ in range(_EDM_MAX_REDRAWS):
        z = rng.gauss(0.0, 1.0)
        sigma = float(sigma_data) * math.exp(float(p_mean) + float(p_std) * z)
        log_target = math.log(sigma) if sigma > 0.0 else float("-inf")
        best_i = 0
        best_dist = abs(log_sigmas[0] - log_target)
        for i, log_sigma_k in enumerate(log_sigmas):
            dist = abs(log_sigma_k - log_target)
            if dist < best_dist:
                best_dist = dist
                best_i = i
        if last_noisy is None or candidates[best_i] <= last_noisy:
            return candidates[best_i]
    raise RuntimeError(
        f"edm shoot index: {_EDM_MAX_REDRAWS} draws in a row snapped past the last "
        f"noisy step {last_noisy}; the law has almost no mass on noisy indices",
    )


def _last_noisy_step(
    noise_var: Sequence[float] | torch.Tensor | None, L: int,
) -> int | None:
    """Largest ``k < L`` whose step injects noise; ``-1`` if none, ``None`` if unknown."""
    if noise_var is None:
        return None
    if isinstance(noise_var, torch.Tensor):
        flat = noise_var.detach().reshape(int(noise_var.shape[0]), -1)
        values = flat.amax(dim=1).cpu().tolist()
    else:
        values = [float(q) for q in noise_var]
    for k in range(min(int(L), len(values)) - 1, -1, -1):
        if values[k] > 0.0:
            return k
    return -1


def _sample_local_move(
    rng: random.Random,
    *,
    reshuffle_prob: float,
    pcn_prob: float,
    cv_be_prob: float = 0.0,
) -> str:
    """Sample among reshuffle, pCN, terminal-BE, and shoot local moves."""
    rp = max(float(reshuffle_prob), 0.0)
    tp = max(float(pcn_prob), 0.0)
    bp = max(float(cv_be_prob), 0.0)
    if rp + tp + bp > 1.0 + 1e-12:
        raise ValueError(
            f"reshuffle_prob + pcn_prob + cv_be_prob must be <= 1; "
            f"got {rp} + {tp} + {bp}",
        )
    u = rng.random()
    if rp > 0.0 and u < rp:
        return "reshuffle"
    if tp > 0.0 and u < rp + tp:
        return "pcn"
    if bp > 0.0 and u < rp + tp + bp:
        return "cv_be"
    return "shoot"


def _aux_dict_from_cv(
    cv: CVValue,
    *,
    leading_ndim: int,
    aux_cv_names: tuple[str, ...],
) -> dict[str, float] | None:
    if not aux_cv_names:
        return None
    if isinstance(cv, torch.Tensor):
        flat = cv.detach().reshape(-1).tolist()
    elif isinstance(cv, (list, tuple)):
        flat = [float(v) for v in cv]
    else:
        return None
    out: dict[str, float] = {}
    for idx, name in enumerate(aux_cv_names):
        col = leading_ndim + idx
        if col < len(flat):
            out[str(name)] = float(flat[col])
    return out or None


def _leading_cv_for_bias(cv: CVValue, leading_ndim: int | None) -> CVValue:
    """Return the leading CV prefix used by OPES bias deposition/acceptance."""
    if leading_ndim is None:
        return cv
    n_lead = int(leading_ndim)
    if isinstance(cv, torch.Tensor):
        flat = cv.detach().reshape(-1)
        if flat.numel() <= n_lead:
            return cv
        return flat[:n_lead]
    if isinstance(cv, (list, tuple)):
        if len(cv) <= n_lead:
            return cv
        return tuple(cv[:n_lead])
    return cv


def tps_step(
    kernel: TPSForwardKernel,
    current_path: TPSPath,
    opes_bias: EnhancedSamplingBias | None,
    cv_fn: Callable[[torch.Tensor], torch.Tensor] | None,
    *,
    shoot_index: int | None = None,
    shoot_min_frac: float = 0.0,
    shoot_index_config: ShootIndexConfig | None = None,
    mc_step: int = 0,
    cv_committed: CVValue | None = None,
    rng: random.Random | None = None,
    current_sigmas: list[float] | None = None,
    sigmas_cache: list[list[float] | None] | None = None,
    pre_opes_update_callback: Callable[[TPSPath], None] | None = None,
    auxiliary_biases: tuple[EnhancedSamplingBias, ...] | None = None,
    leading_ndim: int | None = None,
    aux_cv_names: tuple[str, ...] = (),
    step_diag: dict[str, Any] | None = None,
    reshuffle: bool = False,
    pcn: bool = False,
    pcn_config: Any | None = None,
    deposit_bias: bool = True,
    path_mh_log_ratio_fn: Callable[[TPSPath, TPSPath, int], float] | None = None,
    noise_scale: float = 1.0,
    score_scale: float = 1.0,
    particle_gibbs_n: int = 0,
    particle_gibbs_resample: str = "systematic",
    cv_be: bool = False,
    cv_be_dt: float = 0.01,
) -> tuple[TPSPath, bool, float, CVValue | None]:
    """One forward-shooting (or reshuffle) TPS step with optional bias tilt.

    kMC semantics: ``mc_step`` is one proposal-move time tick regardless of
    whether the move is accepted. If a bias + ``cv_fn`` are given,
    ``opes_bias.update(...)`` is called exactly once per call, on the
    *committed* CV (the new state if accepted, the held old state if
    rejected) -- this is what lets a PLUMED-backed bias advance its own
    internal step/PACE counter in lockstep with proposal-move time. Pass the
    previous call's returned ``cv_committed`` back in as ``cv_committed`` to
    avoid recomputing ``cv_fn`` on the held (unchanged) state when rejecting.

    When ``reshuffle=True``, regenerates a full independence path instead of
    forward-shooting from a random index.

    When ``path_mh_log_ratio_fn`` is set, its return value
    ``Δlog q_fwd + Δlog K_rev`` is added to the Metropolis log-ratio (exact
    pathwise MH; see ``pathwise_mh`` and ``notes/pathwise_boltzmann_tps_mh.tex``).

    When ``opes_bias`` is a :class:`~tps_cofolding.physics.bias.opes_expanded_score_pt.TorchOPESExpandedScorePT`
    (score-ladder OPES-Expanded), acceptance and deposition use the path's
    ``(E, L, Q, D)`` statistics (``current_path.stat_sums()`` /
    ``candidate.stat_sums()``) instead of ``cv_fn``, which -- if still given
    -- is only used to keep returning a CV for callers that log/dump it.

    When ``particle_gibbs_n >= 2`` and the move is a forward shoot (not pCN
    or reshuffle), the suffix is updated by conditional SMC and the draw is
    committed without a Metropolis factor. ``0`` keeps the Metropolis shoot.
    """
    L = current_path.n_steps
    rng = rng or random.Random()

    expanded = as_expanded_score_pt_bias(opes_bias) if opes_bias is not None else None
    composite = as_composite_kernel_expanded_bias(opes_bias) if opes_bias is not None else None
    use_bias = opes_bias is not None and (
        cv_fn is not None or (expanded is not None and composite is None) or composite is not None
    )
    from tps_cofolding.evaluation.tps.replica_exchange import (
        _has_static_funnel_walls,
        _is_plumed_composite_bias,
    )

    is_composite = _is_plumed_composite_bias(opes_bias) if opes_bias is not None else False
    needs_full_cv = _has_static_funnel_walls(opes_bias) if opes_bias is not None else False
    aux_stack = tuple(auxiliary_biases or ())
    cv_old: CVValue | None = cv_committed
    if use_bias and cv_fn is not None and cv_old is None:
        cv_old = cv_fn(current_path.terminal)
    elif use_bias and needs_full_cv and cv_old is not None:
        flat = (
            cv_old.reshape(-1)
            if isinstance(cv_old, torch.Tensor)
            else torch.as_tensor(cv_old).reshape(-1)
        )
        if int(flat.numel()) <= int(leading_ndim or 0):
            cv_old = cv_fn(current_path.terminal)

    def _deposit_held(cv_value: CVValue | None) -> None:
        """Deposit the *held* (unchanged) current_path on an early reject."""
        if not (use_bias and deposit_bias):
            return
        if expanded is not None and composite is None:
            expanded.update_from_path_sums(_path_stat_sums(current_path), mc_step)
        elif composite is not None:
            composite.update(
                _leading_cv_for_bias(cv_value, leading_ndim),
                mc_step,
                sums_committed=_path_stat_sums(current_path),
            )
        else:
            opes_bias.update(_leading_cv_for_bias(cv_value, leading_ndim), mc_step)

    csmc_committed = False
    shoot_k = 0
    if cv_be:
        if reshuffle or pcn:
            raise ValueError("cv_be=True is incompatible with reshuffle or pcn")
        if cv_fn is None:
            raise ValueError("cv_be=True requires cv_fn")
        # Circular: terminal_mala.terminal_be_doob_step splices via this module.
        from tps_cofolding.evaluation.tps.terminal_mala import terminal_be_doob_step

        committed, accepted_t, log_a_t, s_actual = terminal_be_doob_step(
            kernel,
            current_path,
            cv_fn=cv_fn,
            opes_bias=opes_bias,
            dt=float(cv_be_dt),
            rng=rng,
            shoot_index=shoot_index,
            shoot_min_frac=shoot_min_frac,
            shoot_index_config=shoot_index_config,
            noise_scale=float(noise_scale),
            score_scale=float(score_scale),
            path_mh_log_ratio_fn=path_mh_log_ratio_fn,
        )
        accepted = bool(accepted_t.reshape(-1)[0].item())
        log_ratio = float(log_a_t.reshape(-1)[0].item())
        cv_new = None
        if use_bias:
            cv_new = s_actual.reshape(-1) if int(s_actual.shape[0]) == 1 else s_actual
        candidate = committed if accepted else current_path
        candidate_sigmas = _sigmas_list(candidate)
        clash_new = (
            _terminal_clash_count(candidate.terminal) if step_diag is not None else None
        )
        _record_step_diag(
            step_diag,
            reject_reason="accept" if accepted else "metropolis",
            clash_count=clash_new,
        )
        result = candidate
        committed_cv = (cv_new if accepted else cv_old) if use_bias else None
        if accepted and pre_opes_update_callback is not None:
            pre_opes_update_callback(result)
        if use_bias and deposit_bias:
            if expanded is not None and composite is None:
                expanded.update_from_path_sums(_path_stat_sums(result), mc_step)
            elif composite is not None:
                composite.update(
                    _leading_cv_for_bias(committed_cv, leading_ndim),
                    mc_step,
                    sums_committed=_path_stat_sums(result),
                )
            else:
                opes_bias.update(_leading_cv_for_bias(committed_cv, leading_ndim), mc_step)
            for aux in aux_stack:
                aux.update(committed_cv, mc_step)
        if sigmas_cache is not None:
            sigmas_cache[0] = candidate_sigmas if accepted else current_sigmas
        return result, accepted, log_ratio, committed_cv

    if reshuffle:
        if pcn:
            raise ValueError("pcn=True is incompatible with reshuffle=True")
        candidate = kernel.generate_path(
            batch_size=current_path.terminal.shape[0],
            noise_scale=float(noise_scale),
            score_scale=float(score_scale),
        )
        candidate_sigmas = _sigmas_list(candidate)
        shoot_k = 0
    else:
        if shoot_index is None:
            if L == 0:
                k = 0
            elif L == 1:
                k = 1
            else:
                k = _sample_shoot_index(
                    L,
                    rng,
                    shoot_min_frac=shoot_min_frac,
                    sigmas=current_path.sigmas,
                    config=shoot_index_config,
                    noise_var=current_path.step_noise_var,
                )
        else:
            k = int(shoot_index)
        shoot_k = k

        if int(particle_gibbs_n) >= 2 and not pcn:
            if current_path.step_eps is None:
                raise ValueError(
                    "particle_gibbs_n >= 2 requires path.step_eps "
                    "(stochastic_heun residual replay)",
                )
            drawn = csmc_suffix_update(
                kernel,
                current_path,
                shoot_index=k,
                n_particles=int(particle_gibbs_n),
                resample=str(particle_gibbs_resample),
                opes_bias=opes_bias,
                cv_fn=cv_fn,
                noise_scale=float(noise_scale),
                score_scale=float(score_scale),
                rng=rng,
                auxiliary_biases=aux_stack,
            )
            if drawn is None:
                _deposit_held(cv_old)
                _record_step_diag(step_diag, reject_reason="csmc_degenerate")
                return current_path, False, float("-inf"), cv_old
            candidate = drawn
            if current_sigmas is not None:
                candidate_sigmas = _sigmas_list(candidate)
            else:
                candidate_sigmas = _sigmas_list(candidate)
            csmc_committed = True
        else:
            x_k = current_path.trajectory[k]
            step_eps_override = None
            from tps_cofolding.evaluation.tps.af3_replay import af3_replay_for_path
            from tps_cofolding.evaluation.tps.pcn import (
                AUGMENTATION_KEEP,
                AUGMENTATION_PCN,
                AUGMENTATION_REDRAW,
                PCNConfig,
                pcn_refresh_initial,
                pcn_refresh_suffix,
                resolve_kernel_initial_sigma,
                rung_base_draws,
                try_resolve_kernel_initial_sigma,
            )

            cfg = pcn_config if pcn_config is not None else PCNConfig()
            if pcn and current_path.step_eps is not None and current_path.step_noise_var is not None:
                if cfg.full_seed:
                    k = 0
                    shoot_k = 0
                    x_k = pcn_refresh_initial(
                        current_path.trajectory[0],
                        float(cfg.rho),
                        resolve_kernel_initial_sigma(kernel),
                        rng=rng,
                    )
                elif k == 0 and cfg.should_refresh_initial_at_zero:
                    sigma_init = try_resolve_kernel_initial_sigma(kernel)
                    if sigma_init is not None:
                        x_k = pcn_refresh_initial(
                            current_path.trajectory[0],
                            float(cfg.rho),
                            sigma_init,
                            rng=rng,
                        )
            elif not pcn and k == 0 and cfg.should_refresh_initial_at_zero:
                # Plain shoot is the rho = 0 limit of pCN: redraw x_0 independently.
                sigma_init = try_resolve_kernel_initial_sigma(kernel)
                if sigma_init is not None:
                    x_k = pcn_refresh_initial(
                        current_path.trajectory[0],
                        0.0,
                        sigma_init,
                        rng=rng,
                    )
            aug_mode = cfg.augmentation if pcn else (
                cfg.augmentation if pcn_config is not None else AUGMENTATION_KEEP
            )
            if not pcn and aug_mode == AUGMENTATION_PCN:
                # Plain shoot is the rho = 0 limit of pCN: redraw frames independently.
                aug_mode = AUGMENTATION_REDRAW
            replay = af3_replay_for_path(
                kernel,
                current_path,
                k,
                score_scale=float(score_scale),
                noise_scale=float(noise_scale),
                augmentation=aug_mode,
                rho=float(cfg.rho),
                rng=rng,
            )
            if pcn:
                if current_path.step_eps is None or current_path.step_noise_var is None:
                    logger.warning(
                        "pCN requested but path lacks step_eps; falling back to shoot",
                    )
                else:
                    step_rot_old = None
                    step_rot_new = None
                    if (
                        aug_mode == AUGMENTATION_PCN
                        and "step_aug_override" in replay
                        and current_path.step_rot is not None
                        and not current_path.step_aug_identity
                    ):
                        step_rot_old = [current_path.step_rot[i] for i in range(k, L)]
                        step_rot_new = [entry[0] for entry in replay["step_aug_override"]]
                    # The path may have been drawn on another rung; refresh
                    # its noise as this rung sees it (co-rotating with R_old -> R_new in pcn aug mode).
                    step_eps_override = pcn_refresh_suffix(
                        rung_base_draws(
                            current_path,
                            shift=drift_shift_scale(
                                score_scale=float(score_scale),
                                noise_scale=float(noise_scale),
                            ),
                            noise_scale=float(noise_scale),
                        ),
                        current_path.step_noise_var,
                        float(cfg.rho),
                        shoot_index=k,
                        step_rot_old=step_rot_old,
                        step_rot_new=step_rot_new,
                        rng=rng,
                    )
            suffix_kwargs: dict[str, Any] = {
                "noise_scale": float(noise_scale),
                "score_scale": float(score_scale),
            }
            if step_eps_override is not None:
                suffix_kwargs["step_eps_override"] = step_eps_override
            suffix_kwargs.update(replay)
            suffix = kernel.generate_suffix(x_k, start_step=k, **suffix_kwargs)
            candidate = _splice_path(current_path, suffix, k)
            if current_sigmas is not None:
                candidate_sigmas = _splice_sigmas_list(current_sigmas, _sigmas_list(suffix), k)
            else:
                candidate_sigmas = _sigmas_list(candidate)

    if csmc_committed:
        accepted = True
        log_ratio = 0.0
        cv_new = cv_fn(candidate.terminal) if (use_bias and cv_fn is not None) else None
        clash_new = (
            _terminal_clash_count(candidate.terminal) if step_diag is not None else None
        )
        _record_step_diag(step_diag, reject_reason="accept", clash_count=clash_new)

    if not csmc_committed:
        log_ratio = 0.0
        cv_new = None
        # Clash count is diagnostic-only; skip the host sync on the hot path.
        clash_new = (
            _terminal_clash_count(candidate.terminal) if step_diag is not None else None
        )
    if not csmc_committed and use_bias:
        if cv_fn is not None:
            cv_new = cv_fn(candidate.terminal)
        if expanded is not None and composite is None:
            opes_factor = expanded.compute_acceptance_factor_from_path_sums(
                _path_stat_sums(current_path),
                _path_stat_sums(candidate),
            )
        elif composite is not None:
            opes_factor = composite.compute_acceptance_factor(
                _leading_cv_for_bias(cv_old, leading_ndim),
                _leading_cv_for_bias(cv_new, leading_ndim),
                sums_old=_path_stat_sums(current_path),
                sums_new=_path_stat_sums(candidate),
            )
        elif is_composite:
            aux_old = _aux_dict_from_cv(
                cv_old, leading_ndim=leading_ndim or 1, aux_cv_names=aux_cv_names,
            )
            aux_new = _aux_dict_from_cv(
                cv_new, leading_ndim=leading_ndim or 1, aux_cv_names=aux_cv_names,
            )
            opes_factor = opes_bias.compute_acceptance_factor(  # type: ignore[union-attr]
                cv_old,
                cv_new,
                aux_old=aux_old,
                aux_new=aux_new,
            )
        else:
            old_cv = cv_old if needs_full_cv else _leading_cv_for_bias(cv_old, leading_ndim)
            new_cv = cv_new if needs_full_cv else _leading_cv_for_bias(cv_new, leading_ndim)
            opes_factor = opes_bias.compute_acceptance_factor(old_cv, new_cv)
        for aux in aux_stack:
            opes_factor = opes_factor * aux.compute_acceptance_factor(cv_old, cv_new)
        if path_mh_log_ratio_fn is not None:
            path_log = float(
                path_mh_log_ratio_fn(current_path, candidate, shoot_k),
            )
            path_log = max(min(path_log, 80.0), -80.0)
            opes_factor = opes_factor * torch.exp(
                torch.tensor(path_log, device=opes_factor.device, dtype=opes_factor.dtype),
            )
            if step_diag is not None:
                step_diag["path_mh_log_ratio"] = path_log
        accepted, log_ratio = _metropolis_accept_from_factor(opes_factor, rng)
    elif not csmc_committed and path_mh_log_ratio_fn is not None:
        path_log = float(path_mh_log_ratio_fn(current_path, candidate, shoot_k))
        if step_diag is not None:
            step_diag["path_mh_log_ratio"] = path_log
        accepted = _metropolis_accept_log_ratio(path_log, rng)
        log_ratio = path_log
    elif not csmc_committed:
        accepted = True

    if not csmc_committed:
        _record_step_diag(
            step_diag,
            reject_reason="accept" if accepted else "metropolis",
            clash_count=clash_new,
        )

    result = candidate if accepted else current_path
    committed_cv = (cv_new if accepted else cv_old) if use_bias else None

    if accepted and pre_opes_update_callback is not None:
        pre_opes_update_callback(result)
    if use_bias and deposit_bias:
        if expanded is not None and composite is None:
            expanded.update_from_path_sums(_path_stat_sums(result), mc_step)
        elif composite is not None:
            composite.update(
                _leading_cv_for_bias(committed_cv, leading_ndim),
                mc_step,
                sums_committed=_path_stat_sums(result),
            )
        elif is_composite:
            aux_commit = _aux_dict_from_cv(
                committed_cv,
                leading_ndim=leading_ndim or 1,
                aux_cv_names=aux_cv_names,
            )
            opes_bias.update(  # type: ignore[union-attr]
                committed_cv,
                mc_step,
                aux_values=aux_commit,
            )
        else:
            opes_bias.update(_leading_cv_for_bias(committed_cv, leading_ndim), mc_step)
        for aux in aux_stack:
            aux.update(committed_cv, mc_step)

    if sigmas_cache is not None:
        sigmas_cache[0] = candidate_sigmas if accepted else current_sigmas
    return result, accepted, log_ratio, committed_cv


def run_tps(
    kernel: TPSForwardKernel,
    init_path: TPSPath | None = None,
    n_rounds: int = 1,
    *,
    opes_bias: EnhancedSamplingBias | None = None,
    cv_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    reshuffle_prob: float = 0.20,
    pcn_prob: float = 0.0,
    cv_be_prob: float = 0.0,
    cv_be_dt: float = 0.01,
    pcn_config: Any | None = None,
    shoot_min_frac: float = 0.0,
    shoot_index_config: ShootIndexConfig | None = None,
    particle_gibbs_n: int = 0,
    particle_gibbs_resample: str = "systematic",
    log_path: Path | None = None,
    step_callback: Callable[[int, dict[str, Any]], None] | None = None,
    terminal_callback: Callable[[int, torch.Tensor, bool], None] | None = None,
    mc_step_start: int = 0,
    seed: int | None = None,
    rng: random.Random | None = None,
) -> tuple[TPSPath, EnhancedSamplingBias | None, list[dict[str, Any]]]:
    """Run TPS+OPES for ``n_rounds`` MC steps."""
    if init_path is None:
        n_kernel_steps = getattr(kernel, "n_steps", None)
        logger.info(
            "TPS init path: generating full path (batch=1, n_sde_steps=%s, n_mc_rounds=%d)",
            n_kernel_steps,
            int(n_rounds),
        )
        init_t0 = time.perf_counter()
        init_path = kernel.generate_path(batch_size=1)
        logger.info(
            "TPS init path done in %.1f s (%d frames)",
            time.perf_counter() - init_t0,
            int(init_path.trajectory.shape[0]),
        )

    current_path = init_path
    stats: list[dict[str, Any]] = []
    log_fh = open(log_path, "a") if log_path is not None else None

    use_bias = opes_bias is not None and cv_fn is not None
    # Cache of the committed chain's CV on CPU/GPU (whichever device cv_fn
    # returns) so a rejected move can re-deposit the *held* state into the
    # bias without recomputing cv_fn (kMC tick: PLUMED still advances even
    # though the chain didn't move) -- see loop.py perf-syncs notes.
    cv_committed: CVValue | None = cv_fn(current_path.terminal) if use_bias else None
    rng = rng if rng is not None else random.Random(seed)
    sigmas_cache: list[list[float] | None] = [_sigmas_list(current_path)]

    try:
        for mc_step in range(mc_step_start + 1, mc_step_start + n_rounds + 1):
            step_t0 = time.perf_counter()
            move = _sample_local_move(
                rng,
                reshuffle_prob=reshuffle_prob,
                pcn_prob=pcn_prob,
                cv_be_prob=cv_be_prob,
            )
            do_reshuffle = move == "reshuffle"
            do_pcn = move == "pcn"
            do_cv_be = move == "cv_be"
            accepted = False
            log_ratio = 0.0

            if do_reshuffle:
                move = "reshuffle"
                step_diag: dict[str, Any] = {}
                candidate = kernel.generate_path(batch_size=current_path.terminal.shape[0])
                candidate_sigmas = _sigmas_list(candidate)
                cv_new: CVValue | None = None
                if use_bias:
                    cv_new = cv_fn(candidate.terminal)
                    opes_factor = opes_bias.compute_acceptance_factor(cv_committed, cv_new)
                    accepted, log_ratio = _metropolis_accept_from_factor(opes_factor, rng)
                    _record_step_diag(
                        step_diag,
                        reject_reason="accept" if accepted else "metropolis",
                        clash_count=_terminal_clash_count(candidate.terminal),
                    )
                else:
                    accepted = True
                    log_ratio = 0.0
                    _record_step_diag(
                        step_diag,
                        reject_reason="accept",
                        clash_count=_terminal_clash_count(candidate.terminal),
                    )
                if accepted:
                    current_path = candidate
                    sigmas_cache[0] = candidate_sigmas
                    if terminal_callback is not None:
                        terminal_callback(mc_step, current_path.terminal, True)

                if use_bias:
                    cv_committed = cv_new if accepted else cv_committed
                    opes_bias.update(cv_committed, mc_step)
            else:
                step_diag = {}
                def _pre_update(path: TPSPath) -> None:
                    if terminal_callback is not None:
                        terminal_callback(mc_step, path.terminal, True)

                current_path, accepted, log_ratio, cv_committed = tps_step(
                    kernel,
                    current_path,
                    opes_bias,
                    cv_fn,
                    shoot_min_frac=shoot_min_frac,
                    shoot_index_config=shoot_index_config,
                    mc_step=mc_step,
                    cv_committed=cv_committed,
                    rng=rng,
                    current_sigmas=sigmas_cache[0],
                    sigmas_cache=sigmas_cache,
                    pre_opes_update_callback=_pre_update,
                    step_diag=step_diag,
                    pcn=do_pcn,
                    pcn_config=pcn_config,
                    particle_gibbs_n=particle_gibbs_n,
                    particle_gibbs_resample=particle_gibbs_resample,
                    cv_be=do_cv_be,
                    cv_be_dt=float(cv_be_dt),
                )

            elapsed_s = time.perf_counter() - step_t0
            entry: dict[str, Any] = {
                "step": mc_step,
                "accepted": accepted,
                "move": move,
                "log_ratio": log_ratio,
                "elapsed_s": round(elapsed_s, 3),
            }
            if step_diag:
                for key in (
                    "reject_reason",
                    "clash_count",
                ):
                    if key in step_diag:
                        entry[key] = step_diag[key]
            if opes_bias is not None:
                entry["n_kernels"] = int(getattr(opes_bias, "n_kernels", 0))
            stats.append(entry)

            if mc_step <= 3 or mc_step % 10 == 0 or accepted:
                logger.info(
                    "TPS MC step %d: move=%s accepted=%s elapsed=%.1fs log_ratio=%.3f",
                    mc_step,
                    move,
                    accepted,
                    elapsed_s,
                    log_ratio,
                )

            if step_callback is not None:
                step_callback(mc_step, entry)
            if log_fh is not None:
                log_fh.write(json.dumps(entry) + "\n")
                log_fh.flush()
    finally:
        if log_fh is not None:
            log_fh.close()

    return current_path, opes_bias, stats


def _cv_batch_chunked(
    cv_fn: Callable[[torch.Tensor], torch.Tensor],
    terminals: torch.Tensor,
    *,
    chunk_size: int,
) -> torch.Tensor:
    """Evaluate ``cv_fn`` in mini-batches, halving ``chunk_size`` on OOM."""
    n_walkers = int(terminals.shape[0])
    parts: list[torch.Tensor] = []
    start = 0
    current = max(1, int(chunk_size))
    while start < n_walkers:
        size = min(current, n_walkers - start)
        try:
            raw = cv_fn(terminals[start : start + size])
            val = raw if isinstance(raw, torch.Tensor) else torch.as_tensor(raw)
            if val.ndim == 0 or int(val.shape[0]) != size:
                if size == 1:
                    parts.append(val.reshape(1, -1))
                    start += 1
                    continue
                current = 1
                continue
            parts.append(val.reshape(size, -1))
            start += size
        except RuntimeError:
            if size <= 1:
                raise
            current = max(1, size // 2)
            logger.warning(
                "_cv_batch: chunk size %s raised; retrying with %s",
                size,
                current,
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return torch.cat(parts, dim=0)


def _cv_batch(
    cv_fn: Callable[[torch.Tensor], torch.Tensor],
    terminals: torch.Tensor,
) -> torch.Tensor:
    """Evaluate ``cv_fn`` on walker terminals ``(R, N, 3) -> (R, D)``.

    Uses one batched call when ``cv_fn`` returns a leading axis of size ``R``.
    On ``RuntimeError`` (typically CUDA OOM) or a non-batch-safe return,
    evaluates mini-batches of size ``min(16, R)``, halving on further OOM
    down to per-walker ``(1, N, 3)`` slices.
    """
    n_walkers = int(terminals.shape[0])
    try:
        raw = cv_fn(terminals)
        batched = raw if isinstance(raw, torch.Tensor) else torch.as_tensor(raw)
    except RuntimeError:
        # Defense in depth: a CV that cannot hold the full walker batch
        # (e.g. confidence OOM) should not take down the run. Retry in
        # shrinking mini-batches before the serial per-walker path.
        logger.warning(
            "_cv_batch: batched cv_fn(terminals) raised; falling back to "
            "chunked evaluation",
            exc_info=True,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return _cv_batch_chunked(
            cv_fn,
            terminals,
            chunk_size=min(16, n_walkers),
        )
    if batched.ndim >= 1 and int(batched.shape[0]) == n_walkers:
        return batched.reshape(n_walkers, -1)
    return _cv_batch_chunked(
        cv_fn,
        terminals,
        chunk_size=min(16, n_walkers),
    )


def _walker_accept_factors(
    opes_bias: EnhancedSamplingBias,
    cv_old: torch.Tensor,
    cv_new: torch.Tensor,
) -> torch.Tensor:
    """Per-walker OPES acceptance factors ``(R,)``.

    Uses the bias's batched evaluator when available (torch OPES) so all R
    walkers are scored in one KDE pass; otherwise falls back to R scalar calls.
    """
    batch_fn = getattr(opes_bias, "compute_acceptance_factor_batch", None)
    if batch_fn is not None:
        return batch_fn(cv_old, cv_new).reshape(-1)
    factors = [
        opes_bias.compute_acceptance_factor(cv_old[i], cv_new[i]).reshape(())
        for i in range(cv_old.shape[0])
    ]
    return torch.stack(factors)


def _metropolis_mask(
    factors: torch.Tensor,
    rng: random.Random,
    *,
    uniforms: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-walker Metropolis decisions from acceptance factors on ``factors.device``."""
    vals = factors.to(dtype=torch.float64)
    log_ratios = torch.where(
        vals > 0,
        vals.log(),
        vals.new_full(vals.shape, float("-inf")),
    )
    if uniforms is None:
        uniforms = _device_uniforms(tuple(vals.shape), vals.device, vals.dtype, rng)
    else:
        uniforms = uniforms.to(device=vals.device, dtype=vals.dtype).reshape(vals.shape)
    accepted = (log_ratios >= 0) | (
        torch.log(uniforms.clamp(min=1e-300)) < log_ratios
    )
    return accepted, log_ratios


def run_tps_walkers(
    kernel: TPSForwardKernel,
    n_walkers: int,
    init_path: TPSPath | None = None,
    n_rounds: int = 1,
    *,
    opes_bias: EnhancedSamplingBias | None = None,
    cv_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    reshuffle_prob: float = 0.20,
    pcn_prob: float = 0.0,
    cv_be_prob: float = 0.0,
    cv_be_dt: float = 0.01,
    pcn_config: Any | None = None,
    shoot_min_frac: float = 0.0,
    shoot_index_config: ShootIndexConfig | None = None,
    log_path: Path | None = None,
    step_callback: Callable[[int, dict[str, Any]], None] | None = None,
    terminal_callback: Callable[[int, torch.Tensor, bool], None] | None = None,
    mc_step_start: int = 0,
    seed: int | None = None,
    rng: random.Random | None = None,
) -> tuple[TPSPath, EnhancedSamplingBias | None, list[dict[str, Any]]]:
    """Run TPS+OPES with ``R = n_walkers`` independent chains batched per step.

    All R walkers share one shoot index per step so a single batched Boltz
    rollout advances every chain (raising GPU occupancy and samples/step), but
    accept/reject and OPES deposition are per-walker (multiple-walkers OPES).
    """
    R = int(n_walkers)
    if R < 1:
        raise ValueError(f"n_walkers must be >= 1, got {R}")
    use_bias = opes_bias is not None and cv_fn is not None
    if use_bias and getattr(opes_bias, "compute_acceptance_factor_batch", None) is None:
        raise RuntimeError(
            "n_walkers>1 requires the torch OPES bias engine "
            "(set bias.engine: torch); the configured bias does not support "
            "batched multi-walker acceptance/deposition."
        )

    rng = rng if rng is not None else random.Random(seed)

    if init_path is None:
        n_kernel_steps = getattr(kernel, "n_steps", None)
        logger.info(
            "TPS init path (multi-walker): batch=%d, n_sde_steps=%s, n_mc_rounds=%d",
            R,
            n_kernel_steps,
            int(n_rounds),
        )
        init_t0 = time.perf_counter()
        init_path = kernel.generate_path(batch_size=R)
        logger.info(
            "TPS init path done in %.1f s (%d frames, %d walkers)",
            time.perf_counter() - init_t0,
            int(init_path.trajectory.shape[0]),
            R,
        )

    current_traj = init_path.trajectory  # (L+1, R, N, 3)
    if current_traj.shape[1] != R:
        raise ValueError(
            f"init_path walker dim {current_traj.shape[1]} != n_walkers {R}",
        )
    current_sigmas = init_path.sigmas
    current_step_eps = init_path.step_eps
    current_step_noise_var = init_path.step_noise_var
    current_step_rot = init_path.step_rot
    current_step_trans = init_path.step_trans
    current_step_quat = init_path.step_quat
    current_step_aug_identity = init_path.step_aug_identity

    cv_committed: torch.Tensor | None = None
    if use_bias:
        cv_committed = _cv_batch(cv_fn, current_traj[-1])  # (R, D)
        if hasattr(opes_bias, "update_batch"):
            opes_bias.num_walkers = R

    stats: list[dict[str, Any]] = []
    log_fh = open(log_path, "a") if log_path is not None else None

    try:
        for mc_step in range(mc_step_start + 1, mc_step_start + n_rounds + 1):
            step_t0 = time.perf_counter()
            move = _sample_local_move(
                rng,
                reshuffle_prob=reshuffle_prob,
                pcn_prob=pcn_prob,
                cv_be_prob=cv_be_prob,
            )
            do_reshuffle = move == "reshuffle"
            do_pcn = move == "pcn"
            do_cv_be = move == "cv_be"

            if do_cv_be:
                # Circular: terminal_mala.terminal_be_doob_step splices via this module.
                from tps_cofolding.evaluation.tps.terminal_mala import terminal_be_doob_step

                current_path = TPSPath(
                    trajectory=current_traj,
                    sigmas=current_sigmas,
                    step_eps=current_step_eps,
                    step_noise_var=current_step_noise_var,
                    step_rot=current_step_rot,
                    step_trans=current_step_trans,
                    step_quat=current_step_quat,
                    step_aug_identity=current_step_aug_identity,
                )
                if cv_fn is None:
                    raise ValueError("cv_be_prob > 0 requires cv_fn")
                committed, accepted_t, log_a_t, s_actual = terminal_be_doob_step(
                    kernel,
                    current_path,
                    cv_fn=cv_fn,
                    opes_bias=opes_bias,
                    dt=float(cv_be_dt),
                    rng=rng,
                    shoot_min_frac=shoot_min_frac,
                    shoot_index_config=shoot_index_config,
                )
                current_traj = committed.trajectory
                current_sigmas = committed.sigmas
                if committed.step_eps is not None:
                    current_step_eps = committed.step_eps
                if committed.step_noise_var is not None:
                    current_step_noise_var = committed.step_noise_var
                current_step_rot = committed.step_rot
                current_step_trans = committed.step_trans
                current_step_quat = committed.step_quat
                current_step_aug_identity = committed.step_aug_identity
                accepted_mask = accepted_t.detach().to(dtype=torch.bool).reshape(-1).tolist()
                log_ratios = log_a_t.detach().tolist()
                if use_bias:
                    cv_committed = torch.where(
                        accepted_t.reshape(-1, 1).to(device=s_actual.device),
                        s_actual,
                        cv_committed,
                    )
                    opes_bias.update_batch(cv_committed, mc_step)
                n_accepted = int(sum(1 for flag in accepted_mask if flag))
                if terminal_callback is not None and n_accepted > 0:
                    terminals_now = current_traj[-1]
                    for i in range(R):
                        if accepted_mask[i]:
                            terminal_callback(mc_step, terminals_now[i : i + 1], True)
                finite_lr = [lr for lr in log_ratios if lr != float("-inf")]
                mean_log_ratio = (
                    float(sum(finite_lr) / len(finite_lr)) if finite_lr else float("-inf")
                )
                elapsed_s = time.perf_counter() - step_t0
                entry = {
                    "step": mc_step,
                    "accepted": bool(n_accepted > 0),
                    "move": move,
                    "log_ratio": mean_log_ratio,
                    "elapsed_s": round(elapsed_s, 3),
                    "n_walkers": R,
                    "n_accepted_walkers": n_accepted,
                }
                if opes_bias is not None:
                    entry["n_kernels"] = int(getattr(opes_bias, "n_kernels", 0))
                stats.append(entry)
                if step_callback is not None:
                    step_callback(mc_step, entry)
                if log_fh is not None:
                    log_fh.write(json.dumps(entry) + "\n")
                    log_fh.flush()
                continue

            if do_reshuffle:
                candidate = kernel.generate_path(batch_size=R)
                cand_traj = candidate.trajectory
                cand_sigmas_list = _sigmas_list(candidate)
                cand_step_eps = candidate.step_eps
                cand_step_noise_var = candidate.step_noise_var
                cand_step_rot = candidate.step_rot
                cand_step_trans = candidate.step_trans
                cand_step_quat = candidate.step_quat
            else:
                L = int(current_traj.shape[0]) - 1
                k = (
                    _sample_shoot_index(
                        L,
                        rng,
                        shoot_min_frac=shoot_min_frac,
                        sigmas=current_sigmas,
                        config=shoot_index_config,
                        noise_var=current_step_noise_var,
                    )
                    if L > 1
                    else max(L, 0)
                )
                x_k = current_traj[k]  # (R, N, 3)
                suffix_kwargs: dict[str, Any] = {}
                if (
                    do_pcn
                    and current_step_eps is not None
                    and current_step_noise_var is not None
                ):
                    from tps_cofolding.evaluation.tps.af3_replay import af3_replay_for_path
                    from tps_cofolding.evaluation.tps.pcn import (
                        AUGMENTATION_PCN,
                        PCNConfig,
                        pcn_refresh_initial,
                        pcn_refresh_suffix,
                        resolve_kernel_initial_sigma,
                        try_resolve_kernel_initial_sigma,
                    )

                    cfg = pcn_config if pcn_config is not None else PCNConfig()
                    if cfg.full_seed:
                        k = 0
                        x_k = pcn_refresh_initial(
                            current_traj[0],
                            float(cfg.rho),
                            resolve_kernel_initial_sigma(kernel),
                            rng=rng,
                        )
                    elif k == 0 and cfg.should_refresh_initial_at_zero:
                        sigma_init = try_resolve_kernel_initial_sigma(kernel)
                        if sigma_init is not None:
                            x_k = pcn_refresh_initial(
                                current_traj[0],
                                float(cfg.rho),
                                sigma_init,
                                rng=rng,
                            )
                    batch_path = TPSPath(
                        trajectory=current_traj,
                        sigmas=current_sigmas,
                        step_eps=current_step_eps,
                        step_noise_var=current_step_noise_var,
                        step_rot=current_step_rot,
                        step_trans=current_step_trans,
                        step_quat=current_step_quat,
                        step_aug_identity=current_step_aug_identity,
                    )
                    replay = af3_replay_for_path(
                        kernel,
                        batch_path,
                        k,
                        augmentation=cfg.augmentation,
                        rho=float(cfg.rho),
                        rng=rng,
                    )
                    step_rot_old = None
                    step_rot_new = None
                    if (
                        cfg.augmentation == AUGMENTATION_PCN
                        and "step_aug_override" in replay
                        and current_step_rot is not None
                        and not current_step_aug_identity
                    ):
                        step_rot_old = [current_step_rot[i] for i in range(k, L)]
                        step_rot_new = [entry[0] for entry in replay["step_aug_override"]]
                    suffix_kwargs["step_eps_override"] = pcn_refresh_suffix(
                        current_step_eps,
                        current_step_noise_var,
                        float(cfg.rho),
                        shoot_index=k,
                        step_rot_old=step_rot_old,
                        step_rot_new=step_rot_new,
                        rng=rng,
                    )
                    suffix_kwargs.update(replay)
                suffix = kernel.generate_suffix(x_k, start_step=k, **suffix_kwargs)
                cand_traj = torch.cat([current_traj[:k], suffix.trajectory], dim=0)
                cand_sigmas_list = _splice_sigmas_list(
                    _sigmas_list_from_tensor(current_sigmas),
                    _sigmas_list(suffix),
                    k,
                )
                if suffix.step_eps is not None and current_step_eps is not None:
                    cand_step_eps = torch.cat(
                        [current_step_eps[:k], suffix.step_eps],
                        dim=0,
                    )
                else:
                    cand_step_eps = suffix.step_eps
                cand_step_noise_var = suffix.step_noise_var or current_step_noise_var
                if suffix.step_rot is not None and current_step_rot is not None:
                    cand_step_rot = torch.cat([current_step_rot[:k], suffix.step_rot], dim=0)
                    assert suffix.step_trans is not None and current_step_trans is not None
                    cand_step_trans = torch.cat([current_step_trans[:k], suffix.step_trans], dim=0)
                else:
                    cand_step_rot = suffix.step_rot
                    cand_step_trans = suffix.step_trans
                if k == 0 and suffix.step_quat is not None:
                    cand_step_quat = suffix.step_quat
                elif suffix.step_quat is not None and current_step_quat is not None:
                    cand_step_quat = torch.cat([current_step_quat[:k], suffix.step_quat], dim=0)
                else:
                    cand_step_quat = None

            accepted_mask = [False] * R
            log_ratios = [float("-inf")] * R
            cand_terminals = cand_traj[-1]  # (R, N, 3)

            if use_bias:
                cv_new = _cv_batch(cv_fn, cand_terminals)  # (R, D)
                factors = _walker_accept_factors(opes_bias, cv_committed, cv_new)
                metro, log_ratio_t = _metropolis_mask(factors, rng)
                accepted_mask = metro.tolist()
                log_ratios = log_ratio_t.detach().tolist()
            else:
                accepted_mask = [True] * R
                log_ratios = [0.0] * R

            mask_t = torch.tensor(
                accepted_mask, device=current_traj.device, dtype=torch.bool,
            )
            if bool(mask_t.any()):
                current_traj = torch.where(
                    mask_t.view(1, R, 1, 1), cand_traj, current_traj,
                )
                current_sigmas = torch.as_tensor(
                    cand_sigmas_list,
                    device=current_sigmas.device,
                    dtype=current_sigmas.dtype,
                )
                if cand_step_eps is not None and current_step_eps is not None:
                    current_step_eps = torch.where(
                        mask_t.view(1, R, 1, 1),
                        cand_step_eps,
                        current_step_eps,
                    )
                elif cand_step_eps is not None:
                    current_step_eps = cand_step_eps
                if cand_step_noise_var is not None:
                    current_step_noise_var = cand_step_noise_var
                if cand_step_rot is not None and current_step_rot is not None:
                    current_step_rot = torch.where(
                        mask_t.view(1, R, 1, 1), cand_step_rot, current_step_rot,
                    )
                    assert cand_step_trans is not None and current_step_trans is not None
                    current_step_trans = torch.where(
                        mask_t.view(1, R, 1, 1), cand_step_trans, current_step_trans,
                    )
                elif cand_step_rot is not None:
                    current_step_rot = cand_step_rot
                    current_step_trans = cand_step_trans
                if cand_step_quat is not None and current_step_quat is not None:
                    current_step_quat = torch.where(
                        mask_t.view(1, R, 1), cand_step_quat, current_step_quat,
                    )
                elif cand_step_quat is not None:
                    current_step_quat = cand_step_quat
                if use_bias:
                    cv_committed = torch.where(mask_t.view(R, 1), cv_new, cv_committed)

            if use_bias:
                opes_bias.update_batch(cv_committed, mc_step)

            n_accepted = int(sum(1 for a in accepted_mask if a))
            if terminal_callback is not None and n_accepted > 0:
                terminals_now = current_traj[-1]
                for i in range(R):
                    if accepted_mask[i]:
                        terminal_callback(
                            mc_step, terminals_now[i : i + 1], True,
                        )

            finite_lr = [lr for lr in log_ratios if lr != float("-inf")]
            mean_log_ratio = (
                float(sum(finite_lr) / len(finite_lr)) if finite_lr else float("-inf")
            )
            elapsed_s = time.perf_counter() - step_t0
            entry: dict[str, Any] = {
                "step": mc_step,
                "accepted": bool(n_accepted > 0),
                "move": move,
                "log_ratio": mean_log_ratio,
                "elapsed_s": round(elapsed_s, 3),
                "n_walkers": R,
                "n_accepted_walkers": n_accepted,
            }
            if opes_bias is not None:
                entry["n_kernels"] = int(getattr(opes_bias, "n_kernels", 0))
            stats.append(entry)

            if mc_step <= 3 or mc_step % 10 == 0 or n_accepted > 0:
                logger.info(
                    "TPS MC step %d: move=%s accepted=%d/%d elapsed=%.1fs log_ratio=%.3f",
                    mc_step,
                    move,
                    n_accepted,
                    R,
                    elapsed_s,
                    mean_log_ratio,
                )

            if step_callback is not None:
                step_callback(mc_step, entry)
            if log_fh is not None:
                log_fh.write(json.dumps(entry) + "\n")
                log_fh.flush()
    finally:
        if log_fh is not None:
            log_fh.close()

    final_path = TPSPath(
        trajectory=current_traj,
        sigmas=current_sigmas,
        step_eps=current_step_eps,
        step_noise_var=current_step_noise_var,
    )
    return final_path, opes_bias, stats

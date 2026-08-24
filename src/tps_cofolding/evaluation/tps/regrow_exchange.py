"""Regrow-exchange moves: guided import (Mode G) and prefix swap (Mode A).

Metropolis–Hastings lives in latent space ``ξ = (x_0, {dW_m})``. The new
suffix (or full path) is drawn at the destination ``γ``, so its reverse
density cancels against the proposal and does not enter the ratio.
"""

from __future__ import annotations

import inspect
import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from tps_cofolding.core.bridge import (
    _apply_atom_mask_3d,
    _mask_weighted_centroid,
    kabsch_rotation_torch,
)
from tps_cofolding.evaluation.tps.kernel import TPSForwardKernel, TPSPath
from tps_cofolding.evaluation.tps.loop import (
    _device_uniforms,
    _splice_path,
    batched_suffix_for_replica,
)
from tps_cofolding.evaluation.tps.replica_config import (
    REGROW_EXCHANGE_MODES,
    RegrowExchangeConfig,
)
from tps_cofolding.evaluation.tps.replica_exchange import (
    ReplicaState,
    _exchange_terminal,
    replica_total_bias,
)
from tps_cofolding.physics.bias import CVValue, EnhancedSamplingBias
from tps_cofolding.physics.tilt import joint_tempering_log_weight_from_stats

__all__ = [
    "FixedPairSelector",
    "FixedShootLevelSelector",
    "GuideField",
    "PairSelector",
    "RegrowExchangeDiag",
    "ShootLevelSelector",
    "UniformShootLevelSelector",
    "attempt_regrow_exchange",
    "guided_log_rn",
    "prefix_swap_cross_log_weight",
    "require_state_independent_selector",
    "run_regrow_exchange_pairs",
]


def require_state_independent_selector(fn: Callable[..., Any], *, label: str) -> None:
    """Reject a selector whose signature can accept replica state."""
    banned = {
        "replica",
        "replicas",
        "state",
        "left",
        "right",
        "path",
        "cv",
        "terminal",
    }
    names = set(inspect.signature(fn).parameters)
    hit = names & banned
    if hit:
        raise TypeError(
            f"{label} selector must not take replica state "
            f"(forbidden parameter names: {sorted(hit)})",
        )


class PairSelector:
    """``(rng, n_replicas, exchange_round) -> [(i, j), ...]``. No replica state."""

    def __call__(
        self,
        rng: random.Random,
        n_replicas: int,
        exchange_round: int,
    ) -> list[tuple[int, int]]:
        raise NotImplementedError


class ShootLevelSelector:
    """``(rng, n_steps) -> k``. No replica state."""

    def __call__(self, rng: random.Random, n_steps: int) -> int:
        raise NotImplementedError


@dataclass(frozen=True)
class FixedPairSelector(PairSelector):
    pairs: tuple[tuple[int, int], ...]

    def __call__(
        self,
        rng: random.Random,
        n_replicas: int,
        exchange_round: int,
    ) -> list[tuple[int, int]]:
        del rng, exchange_round
        n = int(n_replicas)
        out: list[tuple[int, int]] = []
        for i_raw, j_raw in self.pairs:
            i = int(i_raw) if int(i_raw) >= 0 else n + int(i_raw)
            j = int(j_raw) if int(j_raw) >= 0 else n + int(j_raw)
            if not (0 <= i < n and 0 <= j < n) or i == j:
                raise ValueError(
                    f"regrow pair ({i_raw}, {j_raw}) resolves to ({i}, {j}) "
                    f"outside distinct [0, {n})",
                )
            out.append((i, j))
        return out


@dataclass(frozen=True)
class FixedShootLevelSelector(ShootLevelSelector):
    frac: float

    def __call__(self, rng: random.Random, n_steps: int) -> int:
        del rng
        l = int(n_steps)
        if l < 0:
            raise ValueError(f"n_steps must be non-negative; got {l}")
        return int(round(float(self.frac) * l))


@dataclass(frozen=True)
class UniformShootLevelSelector(ShootLevelSelector):
    """Uniform ``k`` on ``[1, L-1]`` when ``L >= 2``, else ``0``."""

    def __call__(self, rng: random.Random, n_steps: int) -> int:
        l = int(n_steps)
        if l <= 1:
            return 0
        return int(rng.randint(1, l - 1))


@dataclass(frozen=True)
class GuideField:
    """``g_m = λ_m (Align(z, x) − x)``, masked and COM-removed.

    ``window`` is a fraction of the log-σ span: 0 at ``σ_max``, 1 at ``σ_min``.
    """

    lambda0: float
    window: tuple[float, float] = (0.25, 0.85)
    mask: torch.Tensor | None = None

    def lambda_at(
        self,
        sigma: float | torch.Tensor,
        sigmas: torch.Tensor,
    ) -> torch.Tensor:
        """Windowed guide scale. ``sigma`` may be a 0-dim or 1-D tensor."""
        device = sigmas.device
        dtype = sigmas.dtype
        if abs(float(self.lambda0)) < 1e-15:
            if isinstance(sigma, torch.Tensor):
                return torch.zeros((), dtype=dtype, device=device) if sigma.ndim == 0 else torch.zeros_like(sigma, dtype=dtype)
            return torch.zeros((), dtype=dtype, device=device)
        s_max = torch.log(torch.clamp(sigmas[0].to(dtype=dtype), min=1e-12))
        s_min = torch.log(torch.clamp(sigmas[-1].to(dtype=dtype), min=1e-12))
        span = s_max - s_min
        sigma_t = (
            sigma.to(device=device, dtype=dtype)
            if isinstance(sigma, torch.Tensor)
            else torch.as_tensor(sigma, device=device, dtype=dtype)
        )
        log_sigma = torch.log(torch.clamp(sigma_t, min=1e-12))
        t = torch.where(span.abs() < 1e-15, torch.zeros_like(log_sigma), (s_max - log_sigma) / span)
        lo, hi = float(self.window[0]), float(self.window[1])
        width = hi - lo
        fade = 0.1 * width
        edge = torch.ones_like(t)
        if fade > 1e-12:
            rise = 0.5 - 0.5 * torch.cos(math.pi * (t - lo) / fade)
            fall = 0.5 - 0.5 * torch.cos(math.pi * (hi - t) / fade)
            edge = torch.where(t < lo + fade, rise, edge)
            edge = torch.where(t > hi - fade, fall, edge)
        scale = float(self.lambda0) * edge
        return torch.where((t >= lo) & (t <= hi), scale, torch.zeros_like(scale))

    def shift(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        *,
        sigma: float | torch.Tensor,
        sigmas: torch.Tensor,
    ) -> torch.Tensor:
        scale = self.lambda_at(sigma, sigmas)
        if x.ndim != 3 or z.ndim != 3:
            raise ValueError(f"x and z must be (B, N, 3); got {tuple(x.shape)}, {tuple(z.shape)}")
        if z.shape[0] == 1 and x.shape[0] > 1:
            z = z.expand(x.shape[0], -1, -1)
        if x.shape != z.shape:
            raise ValueError(f"x/z shape mismatch: {tuple(x.shape)} vs {tuple(z.shape)}")
        rot = kabsch_rotation_torch(z, x, mask=self.mask)
        z_c = z - _mask_weighted_centroid(z, self.mask)
        x_c = x - _mask_weighted_centroid(x, self.mask)
        aligned = torch.einsum("bij,bnj->bni", rot, z_c)
        if scale.ndim == 0:
            g = scale.to(dtype=aligned.dtype) * (aligned - x_c)
        else:
            g = scale.to(dtype=aligned.dtype).reshape(-1, 1, 1) * (aligned - x_c)
        g = _apply_atom_mask_3d(g, self.mask)
        g = g - _mask_weighted_centroid(g, self.mask)
        return g

    def bind(
        self,
        z: torch.Tensor,
        sigmas: torch.Tensor,
    ) -> Callable[[torch.Tensor, int], torch.Tensor]:
        z_c = z.detach()
        sig = sigmas.detach()

        def _fn(x: torch.Tensor, step_idx: int) -> torch.Tensor:
            idx = min(max(int(step_idx), 0), int(sig.shape[0]) - 1)
            return self.shift(x, z_c, sigma=sig[idx], sigmas=sig)

        return _fn


def guided_log_rn(
    path: TPSPath,
    z: torch.Tensor,
    guide: GuideField,
    *,
    noise_scale: float = 1.0,
) -> torch.Tensor:
    """``Λ(ξ; z)`` from stored ``step_eps``. Shape ``(B,)`` or 0-dim when ``B=1``."""
    if path.step_eps is None:
        raise ValueError("guided_log_rn requires path.step_eps (dW per step)")
    c = float(noise_scale)
    if not math.isfinite(c) or c <= 0.0:
        raise ValueError(f"noise_scale must be finite and positive; got {c}")
    n_steps = path.n_steps
    x = path.trajectory[:n_steps]
    dw = path.step_eps
    if dw.shape != x.shape:
        raise ValueError(
            f"step_eps shape {tuple(dw.shape)} != trajectory[:L] {tuple(x.shape)}",
        )
    l_steps, batch, n_atoms, _ = x.shape
    x_flat = x.reshape(l_steps * batch, n_atoms, 3)
    if z.ndim != 3:
        raise ValueError(f"z must be (B, N, 3); got {tuple(z.shape)}")
    if z.shape[0] == 1:
        z_b = z.expand(batch, -1, -1)
    elif z.shape[0] == batch:
        z_b = z
    else:
        raise ValueError(f"z batch {z.shape[0]} incompatible with path batch {batch}")
    z_flat = z_b.unsqueeze(0).expand(l_steps, -1, -1, -1).reshape(l_steps * batch, n_atoms, 3)
    sigma_flat = path.sigmas[:n_steps].repeat_interleave(batch)
    g_flat = guide.shift(x_flat, z_flat, sigma=sigma_flat, sigmas=path.sigmas)
    g = g_flat.reshape(l_steps, batch, n_atoms, 3)
    q = (path.sigmas[:n_steps] ** 2 - path.sigmas[1 : n_steps + 1] ** 2).clamp(min=0.0)
    q = q.to(dtype=torch.float64)
    dw64 = dw.reshape(l_steps, batch, -1).to(dtype=torch.float64)
    g64 = g.reshape(l_steps, batch, -1).to(dtype=torch.float64)
    dot = (dw64 * g64).sum(dim=-1)
    g2 = (g64 * g64).sum(dim=-1)
    term = -(dot + 0.5 * g2) / ((c * c) * q.unsqueeze(1).clamp(min=1e-30))
    term = torch.where(q.unsqueeze(1) <= 1e-30, torch.zeros_like(term), term)
    total = term.sum(dim=0)
    return total.reshape(()) if batch == 1 else total


def _prefix_log_weight(path: TPSPath, *, score_scale: float, noise_scale: float, k: int) -> float:
    if int(k) <= 0:
        return 0.0
    kk = int(k)
    return joint_tempering_log_weight_from_stats(
        None if path.step_eps_quadratic is None else path.step_eps_quadratic[:kk],
        None if path.step_score_linear is None else path.step_score_linear[:kk],
        None if path.step_score_quadratic is None else path.step_score_quadratic[:kk],
        None if path.step_noise_dof is None else path.step_noise_dof[:kk],
        score_scale=score_scale,
        noise_scale=noise_scale,
    )


def prefix_swap_cross_log_weight(left: ReplicaState, right: ReplicaState, k: int) -> float:
    """``W_i^{<k}(pre_i) + W_j^{<k}(pre_j) − W_i^{<k}(pre_j) − W_j^{<k}(pre_i)``."""
    gi, ci = left.config.tempering_params
    gj, cj = right.config.tempering_params
    kk = int(k)
    return (
        _prefix_log_weight(left.path, score_scale=gi, noise_scale=ci, k=kk)
        + _prefix_log_weight(right.path, score_scale=gj, noise_scale=cj, k=kk)
        - _prefix_log_weight(right.path, score_scale=gi, noise_scale=ci, k=kk)
        - _prefix_log_weight(left.path, score_scale=gj, noise_scale=cj, k=kk)
    )


@dataclass
class RegrowExchangeDiag:
    accepted: bool
    log_accept: float
    log_bias: float
    log_path: float
    mode: str
    k: int | None
    import_hit: bool | None
    pair: tuple[int, int]


def _assert_pair_guards(left: ReplicaState, right: ReplicaState, *, mode: str) -> None:
    if not math.isclose(float(left.config.kbt), float(right.config.kbt)):
        raise ValueError(
            f"regrow exchange requires equal kbt; got {left.config.kbt} vs {right.config.kbt}",
        )
    if str(left.config.conditioning_id) != str(right.config.conditioning_id):
        raise ValueError(
            "regrow exchange requires equal conditioning_id; "
            f"got {left.config.conditioning_id!r} vs {right.config.conditioning_id!r}",
        )
    if int(left.path.terminal.shape[0]) != 1 or int(right.path.terminal.shape[0]) != 1:
        raise ValueError("regrow exchange requires n_walkers == 1")
    if mode in {"guided", "guided_cold_only"}:
        if left.path.step_eps is None or right.path.step_eps is None:
            raise ValueError("guided regrow requires step_eps on both current paths")


def _bias_delta(
    replica: ReplicaState,
    old_x: torch.Tensor,
    new_x: torch.Tensor,
    *,
    cv_fn: Callable[[torch.Tensor], CVValue],
    explore_bias: EnhancedSamplingBias | None,
    evaluate_fn: Callable[..., float] | None,
    leading_ndim: int | None,
    aux_cv_names: tuple[str, ...],
    kbt: float,
) -> float:
    if kbt <= 0.0:
        raise ValueError(f"kbt must be positive; got {kbt}")
    v_old = replica_total_bias(
        replica,
        old_x,
        cv_fn=cv_fn,
        evaluate_fn=evaluate_fn,
        shared_explore_bias=explore_bias,
        leading_ndim=leading_ndim,
        aux_cv_names=aux_cv_names,
    )
    v_new = replica_total_bias(
        replica,
        new_x,
        cv_fn=cv_fn,
        evaluate_fn=evaluate_fn,
        shared_explore_bias=explore_bias,
        leading_ndim=leading_ndim,
        aux_cv_names=aux_cv_names,
    )
    return -(v_new - v_old) / float(kbt)


def _generate_guided(
    kernel: TPSForwardKernel,
    replica: ReplicaState,
    guide: GuideField,
    z: torch.Tensor,
) -> TPSPath:
    gamma, c = replica.config.tempering_params
    return kernel.generate_path(
        batch_size=int(replica.path.terminal.shape[0]),
        score_scale=float(gamma),
        noise_scale=float(c),
        guide_fn=guide.bind(z, replica.path.sigmas),
    )


def _bind_guided_pair(
    guide_cold: GuideField,
    guide_hot: GuideField,
    z_left: torch.Tensor,
    z_right: torch.Tensor,
    sigmas: torch.Tensor,
) -> Callable[[torch.Tensor, int], torch.Tensor]:
    """Guide row 0 toward ``z_left`` and row 1 toward ``z_right``."""
    z = torch.cat([z_left, z_right], dim=0)
    sig = sigmas.detach()

    def _fn(x: torch.Tensor, step_idx: int) -> torch.Tensor:
        idx = min(max(int(step_idx), 0), int(sig.shape[0]) - 1)
        sigma = sig[idx]
        g_cold = guide_cold.shift(x[0:1], z[0:1], sigma=sigma, sigmas=sig)
        g_hot = guide_hot.shift(x[1:2], z[1:2], sigma=sigma, sigmas=sig)
        return torch.cat([g_cold, g_hot], dim=0)

    return _fn


def _generate_guided_pair(
    kernel: TPSForwardKernel,
    left: ReplicaState,
    right: ReplicaState,
    guide_cold: GuideField,
    guide_hot: GuideField,
    z_left: torch.Tensor,
    z_right: torch.Tensor,
) -> tuple[TPSPath, TPSPath]:
    """One ``generate_path(batch_size=2)``: row 0 cold, row 1 hot."""
    gamma_l, c_l = left.config.tempering_params
    gamma_r, c_r = right.config.tempering_params
    device = left.path.trajectory.device
    score = torch.tensor([float(gamma_l), float(gamma_r)], device=device, dtype=torch.float64)
    noise = torch.tensor([float(c_l), float(c_r)], device=device, dtype=torch.float64)
    pair = kernel.generate_path(
        batch_size=2,
        score_scale=score,
        noise_scale=noise,
        guide_fn=_bind_guided_pair(
            guide_cold, guide_hot, z_left, z_right, left.path.sigmas,
        ),
    )
    return batched_suffix_for_replica(pair, 0), batched_suffix_for_replica(pair, 1)


def _cv_distance(
    cv_fn: Callable[[torch.Tensor], CVValue],
    a: torch.Tensor,
    b: torch.Tensor,
) -> float:
    ca = cv_fn(a)
    cb = cv_fn(b)
    ta = torch.as_tensor(ca, dtype=torch.float64).reshape(-1)
    tb = torch.as_tensor(cb, dtype=torch.float64).reshape(-1)
    n = min(int(ta.numel()), int(tb.numel()), 2)
    if n == 0:
        return float("inf")
    return float((ta[:n] - tb[:n]).norm().item())


def attempt_regrow_exchange(
    left: ReplicaState,
    right: ReplicaState,
    *,
    kernel: TPSForwardKernel,
    mode: str,
    cv_fn: Callable[[torch.Tensor], CVValue],
    rng: random.Random,
    explore_bias: EnhancedSamplingBias | None = None,
    evaluate_fn: Callable[..., float] | None = None,
    leading_ndim: int | None = None,
    aux_cv_names: tuple[str, ...] = (),
    k: int | None = None,
    guide_cold: GuideField | None = None,
    guide_hot: GuideField | None = None,
    import_cv_tol: float = 0.25,
    proposed_left: TPSPath | None = None,
    proposed_right: TPSPath | None = None,
    pair: tuple[int, int] = (0, 1),
) -> tuple[bool, float, RegrowExchangeDiag]:
    """One pair attempt. Both guided rollouts use the *old* terminals."""
    name = str(mode).strip().lower()
    if name not in REGROW_EXCHANGE_MODES:
        raise ValueError(f"unknown regrow mode {mode!r}")
    _assert_pair_guards(left, right, mode=name)
    kbt = float(left.config.kbt)
    old_left_x = _exchange_terminal(left.path)
    old_right_x = _exchange_terminal(right.path)
    z_left = old_right_x
    z_right = old_left_x
    log_path = 0.0
    used_k: int | None = None

    if name == "prefix_swap":
        if k is None:
            raise ValueError("prefix_swap requires k")
        used_k = int(k)
        l = left.path.n_steps
        if used_k < 0 or used_k > l:
            raise ValueError(f"k={used_k} out of range [0, {l}]")
        gamma_l, c_l = left.config.tempering_params
        gamma_r, c_r = right.config.tempering_params
        if proposed_left is None:
            x_k = right.path.trajectory[used_k]
            suffix = kernel.generate_suffix(
                x_k, used_k, score_scale=float(gamma_l), noise_scale=float(c_l),
            )
            new_left = _splice_path(right.path, suffix, used_k)
        else:
            new_left = proposed_left
        if proposed_right is None:
            x_k = left.path.trajectory[used_k]
            suffix = kernel.generate_suffix(
                x_k, used_k, score_scale=float(gamma_r), noise_scale=float(c_r),
            )
            new_right = _splice_path(left.path, suffix, used_k)
        else:
            new_right = proposed_right
        log_path = prefix_swap_cross_log_weight(left, right, used_k)
    elif name == "guided_cold_only":
        if guide_cold is None:
            raise ValueError("guided_cold_only requires guide_cold")
        _, c_l = left.config.tempering_params
        new_left = proposed_left if proposed_left is not None else _generate_guided(
            kernel, left, guide_cold, z_left,
        )
        new_right = right.path
        log_path = guided_log_rn(new_left, z_left, guide_cold, noise_scale=c_l) - guided_log_rn(
            left.path, z_left, guide_cold, noise_scale=c_l,
        )
    else:
        if guide_cold is None or guide_hot is None:
            raise ValueError("guided mode requires guide_cold and guide_hot")
        _, c_l = left.config.tempering_params
        _, c_r = right.config.tempering_params
        if proposed_left is None and proposed_right is None:
            new_left, new_right = _generate_guided_pair(
                kernel, left, right, guide_cold, guide_hot, z_left, z_right,
            )
        else:
            new_left = proposed_left if proposed_left is not None else _generate_guided(
                kernel, left, guide_cold, z_left,
            )
            new_right = proposed_right if proposed_right is not None else _generate_guided(
                kernel, right, guide_hot, z_right,
            )
        z_left_rev = _exchange_terminal(new_right)
        z_right_rev = _exchange_terminal(new_left)
        log_path = (
            guided_log_rn(new_left, z_left, guide_cold, noise_scale=c_l)
            - guided_log_rn(left.path, z_left_rev, guide_cold, noise_scale=c_l)
            + guided_log_rn(new_right, z_right, guide_hot, noise_scale=c_r)
            - guided_log_rn(right.path, z_right_rev, guide_hot, noise_scale=c_r)
        )

    log_bias = _bias_delta(
        left,
        old_left_x,
        _exchange_terminal(new_left),
        cv_fn=cv_fn,
        explore_bias=explore_bias,
        evaluate_fn=evaluate_fn,
        leading_ndim=leading_ndim,
        aux_cv_names=aux_cv_names,
        kbt=kbt,
    )
    if name != "guided_cold_only":
        log_bias += _bias_delta(
            right,
            old_right_x,
            _exchange_terminal(new_right),
            cv_fn=cv_fn,
            explore_bias=explore_bias,
            evaluate_fn=evaluate_fn,
            leading_ndim=leading_ndim,
            aux_cv_names=aux_cv_names,
            kbt=kbt,
        )
    if isinstance(log_path, torch.Tensor):
        log_accept_t = log_path.to(dtype=torch.float64).reshape(()) + float(log_bias)
        uniforms = _device_uniforms((), log_accept_t.device, log_accept_t.dtype, rng)
        accepted_t = (log_accept_t >= 0) | (
            torch.log(uniforms.clamp(min=1e-300)) < log_accept_t
        )
        accepted = bool(accepted_t)
        log_accept = float(log_accept_t)
    else:
        log_accept = float(log_bias + log_path)
        if log_accept >= 0.0:
            accepted = True
        else:
            accepted = math.log(max(rng.random(), 1e-300)) < log_accept
    import_hit: bool | None = None
    if accepted:
        left.path = new_left
        if name != "guided_cold_only":
            right.path = new_right
        left.cv_committed = cv_fn(left.path.terminal)
        if name != "guided_cold_only":
            right.cv_committed = cv_fn(right.path.terminal)
        import_hit = (
            _cv_distance(cv_fn, _exchange_terminal(left.path), z_left) <= float(import_cv_tol)
        )
    diag = RegrowExchangeDiag(
        accepted=accepted,
        log_accept=log_accept,
        log_bias=float(log_bias),
        log_path=float(log_path),
        mode=name,
        k=used_k,
        import_hit=import_hit,
        pair=pair,
    )
    return accepted, log_accept, diag


def _guides_from_config(
    cfg: RegrowExchangeConfig,
    mask: torch.Tensor | None,
) -> tuple[GuideField, GuideField]:
    window = cfg.guide_sigma_window
    return (
        GuideField(lambda0=cfg.guide_lambda_cold, window=window, mask=mask),
        GuideField(lambda0=cfg.guide_lambda_hot, window=window, mask=mask),
    )


def selectors_from_config(
    cfg: RegrowExchangeConfig,
) -> tuple[PairSelector, ShootLevelSelector]:
    pairs = FixedPairSelector(cfg.pairs)
    require_state_independent_selector(pairs.__call__, label="pair")
    if cfg.shoot_index_frac is None:
        shoot = UniformShootLevelSelector()
    else:
        shoot = FixedShootLevelSelector(cfg.shoot_index_frac)
    require_state_independent_selector(shoot.__call__, label="shoot-level")
    return pairs, shoot


def _bind_guided_multi_pair(
    guide_cold: GuideField,
    guide_hot: GuideField,
    z_left: torch.Tensor,
    z_right: torch.Tensor,
    sigmas: torch.Tensor,
) -> Callable[[torch.Tensor, int], torch.Tensor]:
    """Guide even rows toward ``z_left`` and odd rows toward ``z_right``."""
    z = torch.cat([z_left, z_right], dim=0)
    sig = sigmas.detach()

    def _fn(x: torch.Tensor, step_idx: int) -> torch.Tensor:
        idx = min(max(int(step_idx), 0), int(sig.shape[0]) - 1)
        sigma = sig[idx]
        rows: list[torch.Tensor] = []
        for row in range(int(x.shape[0])):
            z_row = z[row : row + 1]
            x_row = x[row : row + 1]
            guide = guide_cold if row % 2 == 0 else guide_hot
            rows.append(guide.shift(x_row, z_row, sigma=sigma, sigmas=sig))
        return torch.cat(rows, dim=0)

    return _fn


def _run_guided_batched(
    replicas: Sequence[ReplicaState],
    pairs: Sequence[tuple[int, int]],
    *,
    kernel: TPSForwardKernel,
    guide_cold: GuideField,
    guide_hot: GuideField,
    cv_fn: Callable[[torch.Tensor], CVValue],
    rng: random.Random,
    explore_bias: EnhancedSamplingBias | None,
    evaluate_fn: Callable[..., float] | None,
    leading_ndim: int | None,
    aux_cv_names: tuple[str, ...],
    import_cv_tol: float,
) -> list[RegrowExchangeDiag]:
    """One ``generate_path(batch_size=2P)`` for guided regrow over all pairs."""
    if not pairs:
        return []
    device = replicas[pairs[0][0]].path.trajectory.device
    x_rows: list[torch.Tensor] = []
    score_rows: list[float] = []
    noise_rows: list[float] = []
    z_left_rows: list[torch.Tensor] = []
    z_right_rows: list[torch.Tensor] = []
    sigmas = replicas[pairs[0][0]].path.sigmas
    for i, j in pairs:
        left, right = replicas[i], replicas[j]
        gamma_l, c_l = left.config.tempering_params
        gamma_r, c_r = right.config.tempering_params
        z_left = _exchange_terminal(right.path)
        z_right = _exchange_terminal(left.path)
        x_rows.extend([left.path.terminal, right.path.terminal])
        score_rows.extend([float(gamma_l), float(gamma_r)])
        noise_rows.extend([float(c_l), float(c_r)])
        z_left_rows.append(z_left)
        z_right_rows.append(z_right)
    x0 = torch.cat(x_rows, dim=0)
    z_left = torch.cat(z_left_rows, dim=0)
    z_right = torch.cat(z_right_rows, dim=0)
    score = torch.tensor(score_rows, device=device, dtype=torch.float64)
    noise = torch.tensor(noise_rows, device=device, dtype=torch.float64)
    pair_path = kernel.generate_path(
        batch_size=int(x0.shape[0]),
        score_scale=score,
        noise_scale=noise,
        guide_fn=_bind_guided_multi_pair(
            guide_cold, guide_hot, z_left, z_right, sigmas,
        ),
    )
    diags: list[RegrowExchangeDiag] = []
    for p_idx, (i, j) in enumerate(pairs):
        left, right = replicas[i], replicas[j]
        new_left = batched_suffix_for_replica(pair_path, 2 * p_idx)
        new_right = batched_suffix_for_replica(pair_path, 2 * p_idx + 1)
        _, _, diag = attempt_regrow_exchange(
            left,
            right,
            kernel=kernel,
            mode="guided",
            cv_fn=cv_fn,
            rng=rng,
            explore_bias=explore_bias,
            evaluate_fn=evaluate_fn,
            leading_ndim=leading_ndim,
            aux_cv_names=aux_cv_names,
            proposed_left=new_left,
            proposed_right=new_right,
            pair=(i, j),
            import_cv_tol=import_cv_tol,
            guide_cold=guide_cold,
            guide_hot=guide_hot,
        )
        diags.append(diag)
    return diags


def _run_prefix_swap_batched(
    replicas: Sequence[ReplicaState],
    pairs: Sequence[tuple[int, int]],
    *,
    kernel: TPSForwardKernel,
    cfg: RegrowExchangeConfig,
    cv_fn: Callable[[torch.Tensor], CVValue],
    rng: random.Random,
    explore_bias: EnhancedSamplingBias | None,
    evaluate_fn: Callable[..., float] | None,
    leading_ndim: int | None,
    aux_cv_names: tuple[str, ...],
    k: int,
) -> list[RegrowExchangeDiag]:
    """One batched ``generate_suffix`` over ``2P`` rows for prefix-swap regrow."""
    if not pairs:
        return []
    device = replicas[pairs[0][0]].path.trajectory.device
    x_rows: list[torch.Tensor] = []
    score_rows: list[float] = []
    noise_rows: list[float] = []
    for i, j in pairs:
        left, right = replicas[i], replicas[j]
        gamma_l, c_l = left.config.tempering_params
        gamma_r, c_r = right.config.tempering_params
        x_rows.append(right.path.trajectory[k : k + 1])
        x_rows.append(left.path.trajectory[k : k + 1])
        score_rows.extend([float(gamma_l), float(gamma_r)])
        noise_rows.extend([float(c_l), float(c_r)])
    x_k = torch.cat(x_rows, dim=0)
    score = torch.tensor(score_rows, device=device, dtype=torch.float64)
    noise = torch.tensor(noise_rows, device=device, dtype=torch.float64)
    suffix = kernel.generate_suffix(
        x_k, k, score_scale=score, noise_scale=noise,
    )
    diags: list[RegrowExchangeDiag] = []
    for p_idx, (i, j) in enumerate(pairs):
        new_left = _splice_path(
            replicas[j].path,
            batched_suffix_for_replica(suffix, 2 * p_idx),
            k,
        )
        new_right = _splice_path(
            replicas[i].path,
            batched_suffix_for_replica(suffix, 2 * p_idx + 1),
            k,
        )
        _, _, diag = attempt_regrow_exchange(
            replicas[i],
            replicas[j],
            kernel=kernel,
            mode="prefix_swap",
            cv_fn=cv_fn,
            rng=rng,
            explore_bias=explore_bias,
            evaluate_fn=evaluate_fn,
            leading_ndim=leading_ndim,
            aux_cv_names=aux_cv_names,
            k=k,
            proposed_left=new_left,
            proposed_right=new_right,
            pair=(i, j),
            import_cv_tol=cfg.import_cv_tol,
        )
        diags.append(diag)
    return diags


def run_regrow_exchange_pairs(
    replicas: Sequence[ReplicaState],
    *,
    kernel: TPSForwardKernel,
    cfg: RegrowExchangeConfig,
    cv_fn: Callable[[torch.Tensor], CVValue],
    rng: random.Random,
    exchange_round: int,
    explore_bias: EnhancedSamplingBias | None = None,
    evaluate_fn: Callable[..., float] | None = None,
    leading_ndim: int | None = None,
    aux_cv_names: tuple[str, ...] = (),
    mask: torch.Tensor | None = None,
) -> list[RegrowExchangeDiag]:
    """Attempt every configured pair. Pair and ``k`` selectors see no state."""
    if cfg.interval <= 0:
        return []
    pair_sel, shoot_sel = selectors_from_config(cfg)
    pairs = pair_sel(rng, len(replicas), exchange_round)
    guide_cold, guide_hot = _guides_from_config(cfg, mask)
    k: int | None = None
    if cfg.mode == "prefix_swap":
        k = shoot_sel(rng, replicas[0].path.n_steps)
    if cfg.mode == "prefix_swap" and len(pairs) > 1 and k is not None:
        return _run_prefix_swap_batched(
            replicas,
            pairs,
            kernel=kernel,
            cfg=cfg,
            cv_fn=cv_fn,
            rng=rng,
            explore_bias=explore_bias,
            evaluate_fn=evaluate_fn,
            leading_ndim=leading_ndim,
            aux_cv_names=aux_cv_names,
            k=int(k),
        )
    if cfg.mode == "guided" and len(pairs) > 1:
        return _run_guided_batched(
            replicas,
            pairs,
            kernel=kernel,
            guide_cold=guide_cold,
            guide_hot=guide_hot,
            cv_fn=cv_fn,
            rng=rng,
            explore_bias=explore_bias,
            evaluate_fn=evaluate_fn,
            leading_ndim=leading_ndim,
            aux_cv_names=aux_cv_names,
            import_cv_tol=cfg.import_cv_tol,
        )
    diags: list[RegrowExchangeDiag] = []
    for i, j in pairs:
        _accepted, _log, diag = attempt_regrow_exchange(
            replicas[i],
            replicas[j],
            kernel=kernel,
            mode=cfg.mode,
            cv_fn=cv_fn,
            rng=rng,
            explore_bias=explore_bias,
            evaluate_fn=evaluate_fn,
            leading_ndim=leading_ndim,
            aux_cv_names=aux_cv_names,
            k=k,
            guide_cold=guide_cold,
            guide_hot=guide_hot,
            import_cv_tol=cfg.import_cv_tol,
            pair=(i, j),
        )
        diags.append(diag)
    return diags

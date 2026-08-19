"""On-the-fly MBAR state for path-weighted shared OPES kernel deposition."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from tps_cofolding.evaluation.tps.mbar_states import solve_pooled_mbar
from tps_cofolding.evaluation.tps.oneopes_fes import ReplicaCVSample, filter_replica_samples
from tps_cofolding.evaluation.tps.replica_exchange import OneOPESRunState, RoundHooks
from tps_cofolding.physics.mbar import mbar_log_weights
from tps_cofolding.physics.tilt import PathStatSums, joint_tempering_log_weight_from_sums

__all__ = [
    "DepositWeightBranch",
    "MbarLiveRefreshHooks",
    "MbarLiveState",
    "apply_deposit_weight_config",
    "compute_deposit_height_scales",
    "deposit_log_weight",
    "mbar_live_ready",
    "path_weight_log_scales",
    "refresh_mbar_live",
    "resolve_deposit_weight_mode",
    "state_dict_from_mbar_live",
    "mbar_live_from_state_dict",
]

DepositWeightBranch = str  # vanilla | path_weight | mbar_live | mbar_live_fallback


@dataclass
class MbarLiveState:
    """Cached MBAR solve used to weight shared explore deposits."""

    free_energies: np.ndarray
    n_per_state: np.ndarray
    replica_of_state: tuple[int, ...]
    epoch_of_state: tuple[int, ...]
    ladder: list[dict[str, Any]]
    overlap_min: float
    ess_over_n: float
    converged: bool
    last_refresh_round: int
    n_samples_used: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "free_energies": self.free_energies.tolist(),
            "n_per_state": self.n_per_state.tolist(),
            "replica_of_state": list(self.replica_of_state),
            "epoch_of_state": list(self.epoch_of_state),
            "ladder": list(self.ladder),
            "overlap_min": float(self.overlap_min),
            "ess_over_n": float(self.ess_over_n),
            "converged": bool(self.converged),
            "last_refresh_round": int(self.last_refresh_round),
            "n_samples_used": int(self.n_samples_used),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> MbarLiveState:
        return cls(
            free_energies=np.asarray(payload["free_energies"], dtype=np.float64),
            n_per_state=np.asarray(payload["n_per_state"], dtype=np.float64),
            replica_of_state=tuple(int(x) for x in payload["replica_of_state"]),
            epoch_of_state=tuple(int(x) for x in payload["epoch_of_state"]),
            ladder=list(payload.get("ladder") or []),
            overlap_min=float(payload.get("overlap_min", 0.0)),
            ess_over_n=float(payload.get("ess_over_n", 0.0)),
            converged=bool(payload.get("converged", False)),
            last_refresh_round=int(payload.get("last_refresh_round", 0)),
            n_samples_used=int(payload.get("n_samples_used", 0)),
        )


def state_dict_from_mbar_live(live: MbarLiveState | None) -> dict[str, Any] | None:
    return None if live is None else live.to_dict()


def mbar_live_from_state_dict(payload: dict[str, Any] | None) -> MbarLiveState | None:
    if not payload:
        return None
    return MbarLiveState.from_dict(payload)


def apply_deposit_weight_config(
    state: OneOPESRunState,
    *,
    deposit_weight_mode: str,
    local_explore: bool,
    replica_ladder: Sequence[Mapping[str, Any]] | None,
    fes_cfg: Mapping[str, Any] | None = None,
) -> str:
    """Stamp shared-explore deposit settings on ``state``; return effective mode."""
    mode = resolve_deposit_weight_mode(
        deposit_weight_mode,
        local_explore=local_explore,
    )
    state.deposit_weight_mode = mode
    state.replica_ladder = [dict(entry) for entry in replica_ladder] if replica_ladder else None
    cfg = dict(fes_cfg or {})
    state.mbar_live_ess_min = float(cfg.get("mbar_live_ess_min", 0.01))
    state.mbar_live_overlap_min = float(cfg.get("mbar_live_overlap_min", 0.0))
    return mode


def resolve_deposit_weight_mode(
    deposit_weight_mode: str,
    *,
    local_explore: bool,
) -> str:
    """Effective shared-explore deposit mode (local explore always vanilla)."""
    from tps_cofolding.physics.bias.opes_gpu import normalize_deposit_weight_mode

    if local_explore:
        return "vanilla"
    return normalize_deposit_weight_mode(deposit_weight_mode)


def _ladder_entry(
    ladder: Sequence[Mapping[str, Any]],
    replica_idx: int,
) -> tuple[float, float, float]:
    for entry in ladder:
        if int(entry["replica_idx"]) == int(replica_idx):
            return (
                float(entry["gamma"]),
                float(entry.get("c", 1.0)),
                float(entry.get("bias_scale", 1.0)),
            )
    raise KeyError(f"ladder has no entry for replica {replica_idx}")


def mbar_live_ready(
    live: MbarLiveState | None,
    *,
    ess_min: float = 0.01,
    overlap_min: float = 0.0,
) -> bool:
    if live is None:
        return False
    return bool(
        live.converged
        and float(live.overlap_min) > float(overlap_min)
        and float(live.ess_over_n) >= float(ess_min)
        and live.n_samples_used > 0
    )


def refresh_mbar_live(
    state: OneOPESRunState,
    *,
    ladder: Sequence[Mapping[str, Any]],
    burnin_fraction: float = 0.1,
    completed_round: int | None = None,
) -> MbarLiveState | None:
    """Solve MBAR on accumulated replica samples; return None when too few samples."""
    rows = filter_replica_samples(state.all_replica_samples)
    if not rows:
        return None
    n_total = len(rows)
    start = min(n_total, max(0, int(math.ceil(float(burnin_fraction) * n_total))))
    rows = rows[start:]
    if not rows:
        return None
    result = solve_pooled_mbar(rows, ladder=ladder)
    mbar_states = result.states
    return MbarLiveState(
        free_energies=np.asarray(result.free_energies, dtype=np.float64),
        n_per_state=np.asarray(mbar_states.n_k, dtype=np.float64),
        replica_of_state=tuple(mbar_states.replica_of_state),
        epoch_of_state=tuple(mbar_states.epoch_of_state),
        ladder=[dict(entry) for entry in ladder],
        overlap_min=float(result.overlap_min),
        ess_over_n=float(result.ess_over_n),
        converged=bool(result.solution.converged),
        last_refresh_round=int(
            completed_round if completed_round is not None else state.completed_round
        ),
        n_samples_used=len(rows),
    )


def path_weight_log_scales(
    path_sums_list: Sequence[PathStatSums | None],
    *,
    gammas: Sequence[float],
    noise_scales: Sequence[float],
) -> np.ndarray:
    """Per-replica ``log W_r`` with batch max-subtraction for stable ``exp``."""
    log_w = np.asarray(
        [
            float(
                joint_tempering_log_weight_from_sums(
                    sums,
                    score_scale=float(gamma),
                    noise_scale=float(c),
                ),
            )
            if sums is not None
            else float("-inf")
            for sums, gamma, c in zip(path_sums_list, gammas, noise_scales, strict=True)
        ],
        dtype=np.float64,
    )
    finite = np.isfinite(log_w)
    if not finite.any():
        return np.zeros_like(log_w)
    log_w = log_w - float(np.max(log_w[finite]))
    return np.clip(log_w, -30.0, 30.0)


def deposit_log_weight(
    live: MbarLiveState,
    *,
    path_sums: PathStatSums,
    bias_kbt: float,
) -> float:
    """MBAR base-state log weight for a path about to deposit a kernel."""
    if live.n_per_state.size == 0:
        return float("-inf")
    u_states: list[float] = []
    for rep_idx, _epoch in zip(live.replica_of_state, live.epoch_of_state, strict=True):
        gamma, c, bias_scale = _ladder_entry(live.ladder, rep_idx)
        log_w = joint_tempering_log_weight_from_sums(
            path_sums,
            score_scale=gamma,
            noise_scale=c,
        )
        u_states.append(float(log_w) + float(bias_scale) * float(bias_kbt))
    u_vec = np.asarray(u_states, dtype=np.float64)
    log_terms = np.log(np.maximum(live.n_per_state, 1e-300)) + live.free_energies - u_vec
    return float(-np.logaddexp.reduce(log_terms))


def _replica_bias_kbt(
    replica: Any,
    *,
    leading_ndim: int | None,
) -> float:
    from tps_cofolding.evaluation.tps.replica_exchange import (
        _leading_cv_for_bias,
        evaluate_bias_kbt,
    )

    explore = replica.explore_bias
    if explore is None:
        return 0.0
    committed = replica.cv_committed
    if committed is None:
        return 0.0
    cv_leading = _leading_cv_for_bias(committed, leading_ndim=leading_ndim)
    return float(evaluate_bias_kbt(explore, cv_leading, mc_step=0))


def compute_deposit_height_scales(
    replicas: Sequence[Any],
    *,
    deposit_weight_mode: str,
    ladder: Sequence[Mapping[str, Any]] | None,
    mbar_live: MbarLiveState | None,
    leading_ndim: int | None,
    ess_min: float = 0.01,
    overlap_min: float = 0.0,
) -> tuple[torch.Tensor | None, DepositWeightBranch]:
    """Return per-replica height scales and the branch label used."""
    mode = str(deposit_weight_mode or "vanilla").strip().lower()
    if mode == "vanilla":
        return None, "vanilla"

    path_sums_list = [rep.path.stat_sums() for rep in replicas]
    if any(s is None for s in path_sums_list):
        raise RuntimeError(
            "path-weighted shared explore deposit requires path stat sums on every replica",
        )

    gammas = [float(rep.config.score_scale) for rep in replicas]
    noise_scales = [float(rep.config.noise_scale) for rep in replicas]

    branch: DepositWeightBranch = "path_weight"
    if mode == "mbar_live" and mbar_live_ready(
        mbar_live,
        ess_min=ess_min,
        overlap_min=overlap_min,
    ):
        assert mbar_live is not None
        log_scales = np.asarray(
            [
                deposit_log_weight(
                    mbar_live,
                    path_sums=sums,  # type: ignore[arg-type]
                    bias_kbt=_replica_bias_kbt(rep, leading_ndim=leading_ndim),
                )
                for rep, sums in zip(replicas, path_sums_list, strict=True)
            ],
            dtype=np.float64,
        )
        branch = "mbar_live"
    else:
        if mode == "mbar_live":
            branch = "mbar_live_fallback"
        log_scales = path_weight_log_scales(
            path_sums_list,
            gammas=gammas,
            noise_scales=noise_scales,
        )

    finite = np.isfinite(log_scales)
    if finite.any():
        log_scales = log_scales - float(np.max(log_scales[finite]))
    log_scales = np.clip(log_scales, -30.0, 30.0)
    scales = np.exp(log_scales)
    return torch.as_tensor(scales, dtype=torch.float64), branch


@dataclass
class MbarLiveRefreshHooks:
    """Refresh :class:`MbarLiveState` on a fixed MC-round interval."""

    ladder: Sequence[Mapping[str, Any]]
    refresh_interval: int
    burnin_fraction: float = 0.1
    live: MbarLiveState | None = field(default=None, init=False)
    inner: RoundHooks | None = None

    def before_round(self, mc_step: int, is_final: bool) -> None:
        if self.inner is not None:
            self.inner.before_round(mc_step, is_final)

    def after_round(self, state: OneOPESRunState, rng: Any) -> None:
        if self.inner is not None:
            self.inner.after_round(state, rng)
        if self.live is None and state.mbar_live_payload:
            self.live = mbar_live_from_state_dict(state.mbar_live_payload)
        interval = max(1, int(self.refresh_interval))
        completed = int(state.completed_round)
        if completed <= 0 or completed % interval != 0:
            return
        refreshed = refresh_mbar_live(
            state,
            ladder=self.ladder,
            burnin_fraction=float(self.burnin_fraction),
            completed_round=completed,
        )
        if refreshed is not None:
            self.live = refreshed
            state.mbar_live_payload = refreshed.to_dict()

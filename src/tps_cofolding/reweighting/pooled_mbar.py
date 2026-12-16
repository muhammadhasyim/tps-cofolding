"""Coupled MBAR states over replica-exchange rungs and bias epochs.

Paper: Eqs. (20)-(21) [eq:main-mbar]; SI Alg. S7 [alg:fes-state-reweight].
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence
import numpy as np

from tps_cofolding.tps.samples import ReplicaCVSample, path_stat_arrays
import inspect
from dataclasses import dataclass
from typing import Callable
from tps_cofolding.tps.samples import PATH_STAT_FIELDS, filter_replica_samples
from tps_cofolding.reweighting.mbar import (
    MBARSolution,
    mbar_log_weights,
    mbar_overlap_matrix,
    solve_mbar_free_energies,
)
from tps_cofolding.enhanced.tempering.path_weight import joint_tempering_log_weight_from_sums_batch

__all__ = [
    "mbar_analysis_log_weights",
    "per_replica_composite_bias_kbt_fn",
    "BiasKbtFn",
    "MBARPooledResult",
    "MBARStates",
    "MissingPathStatistics",
    "PerReplicaBiasKbtFn",
    "build_reduced_potential_matrix",
    "solve_pooled_mbar",
]


def _mbar_pooled_weights(
    rows: Sequence[ReplicaCVSample],
    *,
    burnin_fraction: float,
    replica_ladder: Sequence[Mapping[str, Any]] | None,
    sample_epochs: Sequence[int] | None,
    bias_kbt_fn: Any,
    per_replica_bias_kbt_fn: Any = None,
    backend: str = "auto",
    device: str | None = "auto",
) -> tuple[np.ndarray | None, dict[str, Any], str | None]:
    """Solve MBAR over the retained rows, or explain why it could not be done.

    Burn-in is applied *before* the solve rather than after: MBAR's state
    occupancies ``N_k`` are part of the estimator, so discarded samples must
    not be counted into them.

    Returns
    -------
    tuple
        Full-length log weights (``-inf`` through the burn-in), the diagnostic
        keys to merge into the landscape payload, and a fallback reason when the
        solve was not possible.
    """
    # Deferred: mbar_states imports the sample types from this module, so a
    # top-level import here would close the cycle.

    if not replica_ladder:
        return None, {}, "no resolved replica ladder available for MBAR states"

    n = len(rows)
    start = min(n, max(0, int(math.ceil(float(burnin_fraction) * n))))
    kept = rows[start:]
    if not kept:
        return None, {}, f"burn-in ({burnin_fraction:.0%}) discards all {n} samples"
    epochs = None if sample_epochs is None else list(sample_epochs)[start:]

    try:
        result = solve_pooled_mbar(
            kept,
            ladder=replica_ladder,
            sample_epochs=epochs,
            bias_kbt_fn=bias_kbt_fn,
            per_replica_bias_kbt_fn=per_replica_bias_kbt_fn,
            backend=backend,
            device=device,
        )
    except (MissingPathStatistics, ValueError) as exc:
        return None, {}, str(exc)

    log_w = np.full(n, -np.inf, dtype=np.float64)
    log_w[start:] = result.log_weights
    diagnostics = {
        "mbar_free_energies_kbt": result.free_energies.tolist(),
        "mbar_ess_over_n": float(result.ess_over_n),
        "mbar_overlap_min": float(result.overlap_min),
        "mbar_n_states": int(result.states.n_states),
        "mbar_n_samples_per_state": result.states.n_k.astype(int).tolist(),
        "mbar_converged": bool(result.solution.converged),
        "mbar_gradient_norm": float(result.solution.gradient_norm),
    }
    return log_w, diagnostics, None


def mbar_analysis_log_weights(
    rows: Sequence[ReplicaCVSample],
    *,
    replica_ladder: Sequence[Mapping[str, Any]],
    burnin_fraction: float = 0.1,
    sample_epochs: Sequence[int] | None = None,
    bias_kbt_fn: Any = None,
    per_replica_bias_kbt_fn: Any = None,
    backend: str = "auto",
    device: str | None = "auto",
) -> tuple[np.ndarray | None, dict[str, Any], str | None]:
    """Base-measure log weights from the expanded-ensemble / MBAR kernel.

    Uses every replica in ``replica_ladder``. A path-penalty (Q-legal) cut is the
    caller's job: this function does not drop hot replicas. The returned weights
    are the same log-sum-exp kernel used for live deposits.

    Pass ``per_replica_bias_kbt_fn`` (see
    :data:`~tps_cofolding.reweighting.pooled_mbar.PerReplicaBiasKbtFn`) for
    an ``mw`` ladder with independent per-group kernels; ``bias_kbt_fn`` alone
    assumes one bias shared across every replica and cross-evaluates every state
    at a sample using that sample's own recorded bias, which is only correct
    when the kernels really are shared.
    """
    return _mbar_pooled_weights(
        rows,
        burnin_fraction=float(burnin_fraction),
        replica_ladder=replica_ladder,
        sample_epochs=sample_epochs,
        bias_kbt_fn=bias_kbt_fn,
        per_replica_bias_kbt_fn=per_replica_bias_kbt_fn,
        backend=backend,
        device=device,
    )


def per_replica_composite_bias_kbt_fn(
    composites: Mapping[int, Any],
    samples: Sequence[ReplicaCVSample],
):
    """Cross-evaluate each replica's local kernel + multithermal at every sample.

    ``composites`` is ``replica_idx -> CompositeOpesBias``. The multithermal
    term rescored each row's path sums under that replica's ``(gamma, c)``, so
    every CV row must be paired with *its own* sample. MBAR passes the rows it
    actually used (after filtering and burn-in) as ``rows``; ``samples`` is
    only the fallback for a direct call. Signature matches
    :data:`PerReplicaBiasKbtFn`.
    """

    def _fn(
        replica_idx: int,
        epoch: int,
        cv: np.ndarray,
        rows: Sequence[ReplicaCVSample] | None = None,
    ) -> np.ndarray:
        del epoch
        bias = composites[int(replica_idx)]
        used = samples if rows is None else rows
        # ``cv`` is the (n_samples, n_cv) matrix build_reduced_potential_matrix
        # assembles; the composite's CVValue contract is float | Tensor, so a
        # bare numpy row would otherwise read as a scalar and fail on any
        # multi-CV kernel.
        cv_rows = np.asarray(cv, dtype=np.float64)
        if cv_rows.ndim == 1:
            cv_rows = cv_rows.reshape(-1, 1)
        if int(cv_rows.shape[0]) != len(used):
            raise ValueError(
                f"composite bias callback got {int(cv_rows.shape[0])} CV rows but "
                f"{len(used)} samples; the rows behind the CV matrix must be passed",
            )
        # Batched: one KDE pass per replica and one closed-form path-weight pass.
        stats = path_stat_arrays(used)
        kernel = bias.evaluate_kernel_kbt_batch(cv_rows)
        mt = bias.evaluate_multithermal_kbt_from_sums(
            stats.eps_quadratic,
            stats.linear,
            stats.quadratic,
            stats.noise_dof,
            valid=stats.valid,
        )
        return kernel + mt

    return _fn


#: Evaluates ``beta V_b`` at a batch of CVs: ``(epoch, cv[N, D]) -> [N]``.
#: Assumes one bias shared across every replica (up to ``bias_scale``); wrong for
#: an ``mw`` ladder with independent per-group kernels -- use
#: :data:`PerReplicaBiasKbtFn` there instead.
BiasKbtFn = Callable[[int, np.ndarray], np.ndarray]


#: Evaluates replica ``i``'s own ``beta V`` at a batch of CVs, at bias epoch
#: ``b``: ``(replica_idx, epoch, cv[N, D]) -> [N]``. This is the correct
#: cross-evaluator for an ``mw`` ladder with ``bias_sharing="per_group"``,
#: where each replica's OPES kernels are independent of every other replica's.
#: A callback whose bias also depends on each sample's path statistics (the
#: composite multithermal term) may declare a ``rows`` keyword; it then
#: receives the exact rows behind ``cv``, row for row, after filtering and
#: burn-in -- see :func:`_evaluate_per_replica_bias`.
PerReplicaBiasKbtFn = Callable[[int, int, np.ndarray], np.ndarray]


def _evaluate_per_replica_bias(
    fn: PerReplicaBiasKbtFn,
    replica_idx: int,
    epoch: int,
    cv: np.ndarray,
    samples: Sequence[ReplicaCVSample],
) -> np.ndarray:
    """Call ``fn``, handing it ``rows=samples`` when it declares that keyword.

    ``cv`` is built from ``samples`` here, so a callback that pairs each CV row
    with per-sample data must use these rows; any list it captured earlier may
    be longer (burn-in) or differently filtered.
    """
    try:
        takes_rows = "rows" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        takes_rows = False
    if takes_rows:
        return fn(replica_idx, epoch, cv, rows=samples)
    return fn(replica_idx, epoch, cv)


class MissingPathStatistics(RuntimeError):
    """Raised when samples predate the persisted sufficient statistics.

    Nothing downstream can recover them: the statistics are properties of the
    realised noise, which is gone once the path is. Runs started before the
    fields existed have to fall back to per-replica pooling.
    """


@dataclass(frozen=True)
class MBARStates:
    """Reduced potentials and the state bookkeeping behind them.

    Attributes
    ----------
    u_kn :
        Shifted reduced potentials, shape ``(K, N)``, dimensionless.
    n_k :
        Samples drawn from each state, shape ``(K,)``.
    replica_of_state, epoch_of_state :
        The ``(replica, epoch)`` pair each state stands for, in state order.
    state_of_sample :
        State index of each sample, shape ``(N,)``.
    replica_of_sample :
        Replica each sample came from, shape ``(N,)``. Kept for per-replica
        diagnostics computed alongside the pooled ones.
    """

    u_kn: np.ndarray
    n_k: np.ndarray
    replica_of_state: tuple[int, ...]
    epoch_of_state: tuple[int, ...]
    state_of_sample: np.ndarray
    replica_of_sample: np.ndarray

    @property
    def n_states(self) -> int:
        return int(self.u_kn.shape[0])

    @property
    def n_samples(self) -> int:
        return int(self.u_kn.shape[1])


@dataclass(frozen=True)
class MBARPooledResult:
    """Base-state weights plus the diagnostics that say whether to trust them.

    Attributes
    ----------
    log_weights :
        Normalised ``log w_n`` for the untempered unbiased state, shape ``(N,)``.
    free_energies :
        ``f_k`` in ``kT``, gauge-fixed to the first state.
    states :
        The :class:`MBARStates` the solve ran on.
    solution :
        Solver convergence record.
    overlap :
        State overlap matrix, shape ``(K, K)``.
    ess_over_n :
        Kish effective sample fraction of ``log_weights``.
    """

    log_weights: np.ndarray
    free_energies: np.ndarray
    states: MBARStates
    solution: MBARSolution
    overlap: np.ndarray
    ess_over_n: float

    @property
    def overlap_min(self) -> float:
        """Smallest overlap between adjacent states; zero means a broken ladder."""
        if self.overlap.shape[0] < 2:
            return 1.0
        return float(np.min(np.diagonal(self.overlap, offset=1)))


def _ladder_by_replica(
    ladder: Sequence[Mapping[str, Any]],
) -> dict[int, tuple[float, float, float]]:
    out: dict[int, tuple[float, float, float]] = {}
    for entry in ladder:
        out[int(entry["replica_idx"])] = (
            float(entry["gamma"]),
            float(entry["c"]),
            float(entry.get("bias_scale", 1.0)),
        )
    return out


def _require_stats(rows: Sequence[ReplicaCVSample]) -> None:
    missing = [
        name
        for name in PATH_STAT_FIELDS
        if any(getattr(row, name) is None for row in rows)
    ]
    if not missing:
        return
    # (L, Q) alone are enough at c = 1; only complain about what is actually
    # unusable, which is a sample carrying neither drift statistic.
    if all(row.stat_sums is not None for row in rows):
        return
    raise MissingPathStatistics(
        "MBAR needs path-summed tempering statistics on every sample; "
        f"missing {sorted(missing)}. These are recorded only by runs started "
        "after the fields were added, and cannot be reconstructed post hoc.",
    )


def build_reduced_potential_matrix(
    rows: Sequence[ReplicaCVSample | Mapping[str, Any]],
    *,
    ladder: Sequence[Mapping[str, Any]],
    sample_epochs: Sequence[int] | None = None,
    bias_kbt_fn: BiasKbtFn | None = None,
    per_replica_bias_kbt_fn: PerReplicaBiasKbtFn | None = None,
) -> MBARStates:
    """Build reduced potential matrix ``u_{a,n}`` (``[A, N]``) for every ``(replica, epoch)`` state.

    Paper: Eq. (20) [eq:main-mbar]; SI Alg. S7 [alg:fes-state-reweight].

    Parameters
    ----------
    rows :
        Samples carrying path statistics; see
        :class:`~tps_cofolding.tps.samples.ReplicaCVSample`.
    ladder :
        Resolved replicas, one mapping per replica with keys ``replica_idx``,
        ``gamma``, ``c`` and optionally ``bias_scale``; see
        :func:`~tps_cofolding.campaign.replicas.resolved_replica_ladder`.
    sample_epochs :
        Bias epoch of each sample. ``None`` puts every sample in epoch 0, the
        freeze-then-static reading.
    bias_kbt_fn :
        Evaluates ``beta V_b`` at a batch of CVs, assuming one bias shared
        across every replica. Required whenever more than one epoch is present,
        because a sample only ever recorded the bias of its *own* epoch. With
        a single epoch it defaults to that recorded value, preferring
        ``frozen_bias_kbt`` when the run froze deposition. Ignored when
        ``per_replica_bias_kbt_fn`` is given.
    per_replica_bias_kbt_fn :
        Evaluates replica ``i``'s own ``beta V_b`` at a batch of CVs. Use this
        instead of ``bias_kbt_fn`` for an ``mw`` ladder with
        ``bias_sharing="per_group"``, where cross-evaluating state ``i`` at a
        sample drawn on a *different* replica needs replica ``i``'s own kernels, not
        the sample's own recorded bias (which is a different replica's bias
        entirely). Takes priority over ``bias_kbt_fn`` if both are given.

    Returns
    -------
    MBARStates

    Raises
    ------
    MissingPathStatistics
        If any sample predates the persisted statistics.
    ValueError
        If the ladder omits a replica, the epoch labels do not match the rows,
        or several epochs are requested without a bias evaluator.
    """
    samples = filter_replica_samples(list(rows))
    if not samples:
        raise ValueError("MBAR reduced potentials need at least one sample; got none")
    _require_stats(samples)

    ladder_rows = _ladder_by_replica(ladder)
    for row in samples:
        if int(row.replica_idx) not in ladder_rows:
            raise ValueError(
                f"ladder has no entry for replica {row.replica_idx}; "
                f"got replicas {sorted(ladder_rows)}",
            )

    epochs = _resolve_epochs(samples, sample_epochs)
    unique_epochs = sorted(set(epochs.tolist()))
    if len(unique_epochs) > 1 and bias_kbt_fn is None and per_replica_bias_kbt_fn is None:
        raise ValueError(
            f"{len(unique_epochs)} bias epochs need bias_kbt_fn (or "
            "per_replica_bias_kbt_fn) to evaluate each epoch's bias at every "
            "sample; a sample only recorded its own epoch",
        )

    cv = np.asarray([row.cv for row in samples], dtype=np.float64)
    if cv.ndim == 1:
        cv = cv.reshape(-1, 1)

    bias_by_epoch: dict[int, np.ndarray] = {}
    bias_by_state: dict[tuple[int, int], np.ndarray] = {}
    if per_replica_bias_kbt_fn is not None:
        for idx in ladder_rows:
            for epoch in unique_epochs:
                values = np.asarray(
                    _evaluate_per_replica_bias(
                        per_replica_bias_kbt_fn, idx, epoch, cv, samples,
                    ),
                    dtype=np.float64,
                ).reshape(-1)
                if values.shape[0] != len(samples):
                    raise ValueError(
                        f"per_replica_bias_kbt_fn returned {values.shape[0]} values "
                        f"for (replica {idx}, epoch {epoch}); expected {len(samples)}",
                    )
                bias_by_state[(idx, epoch)] = values
    else:
        bias_by_epoch = {
            epoch: (
                _recorded_bias(samples)
                if bias_kbt_fn is None
                else np.asarray(bias_kbt_fn(epoch, cv), dtype=np.float64).reshape(-1)
            )
            for epoch in unique_epochs
        }
        for epoch, values in bias_by_epoch.items():
            if values.shape[0] != len(samples):
                raise ValueError(
                    f"bias_kbt_fn returned {values.shape[0]} values for epoch "
                    f"{epoch}; expected {len(samples)}",
                )

    replica_of_sample = np.asarray(
        [int(row.replica_idx) for row in samples], dtype=np.int64,
    )
    # log W_j is a property of the frozen noise realisation, so it is defined
    # for every replica, not just the one that produced the sample. That is the
    # same argument that licenses exchanges between replicas.
    stats = path_stat_arrays(samples)
    log_w_by_replica = {
        idx: joint_tempering_log_weight_from_sums_batch(
            stats.eps_quadratic,
            stats.linear,
            stats.quadratic,
            stats.noise_dof,
            score_scale=gamma,
            noise_scale=c,
        )
        for idx, (gamma, c, _) in ladder_rows.items()
    }

    state_keys = [
        (idx, epoch) for idx in sorted(ladder_rows) for epoch in unique_epochs
    ]
    key_to_state = {key: k for k, key in enumerate(state_keys)}
    u_kn = np.empty((len(state_keys), len(samples)), dtype=np.float64)
    for k, (idx, epoch) in enumerate(state_keys):
        bias_scale = ladder_rows[idx][2]
        bias_at_state = (
            bias_by_state[(idx, epoch)]
            if per_replica_bias_kbt_fn is not None
            else bias_by_epoch[epoch]
        )
        u_kn[k] = log_w_by_replica[idx] + bias_scale * bias_at_state

    state_of_sample = np.asarray(
        [key_to_state[(int(r), int(b))] for r, b in zip(replica_of_sample, epochs)],
        dtype=np.int64,
    )
    n_k = np.bincount(state_of_sample, minlength=len(state_keys)).astype(np.float64)

    return MBARStates(
        u_kn=u_kn,
        n_k=n_k,
        replica_of_state=tuple(int(idx) for idx, _ in state_keys),
        epoch_of_state=tuple(int(epoch) for _, epoch in state_keys),
        state_of_sample=state_of_sample,
        replica_of_sample=replica_of_sample,
    )


def _resolve_epochs(
    samples: Sequence[ReplicaCVSample],
    sample_epochs: Sequence[int] | None,
) -> np.ndarray:
    if sample_epochs is None:
        return np.zeros(len(samples), dtype=np.int64)
    epochs = np.asarray(list(sample_epochs), dtype=np.int64).reshape(-1)
    if epochs.shape[0] != len(samples):
        raise ValueError(
            f"sample_epochs has {epochs.shape[0]} entries but there are "
            f"{len(samples)} samples",
        )
    return epochs


def _recorded_bias(samples: Sequence[ReplicaCVSample]) -> np.ndarray:
    """``beta V`` as the sampler saw it, preferring the frozen static value."""
    return np.asarray(
        [
            float(
                row.frozen_bias_kbt
                if row.frozen_bias_kbt is not None
                else row.explore_bias_kbt,
            )
            for row in samples
        ],
        dtype=np.float64,
    )


def solve_pooled_mbar(
    rows: Sequence[ReplicaCVSample | Mapping[str, Any]],
    *,
    ladder: Sequence[Mapping[str, Any]],
    sample_epochs: Sequence[int] | None = None,
    bias_kbt_fn: BiasKbtFn | None = None,
    per_replica_bias_kbt_fn: PerReplicaBiasKbtFn | None = None,
    tol: float = 1e-11,
    max_iter: int = 1000,
    backend: str = "auto",
    device: str | None = "auto",
) -> MBARPooledResult:
    """Solve coupled MBAR over ``(replica, epoch)`` states and reweight to the base model.

    Paper: Eqs. (20)-(21) [eq:main-mbar]; SI Alg. S7 [alg:fes-state-reweight].

    See :func:`build_reduced_potential_matrix` for the arguments and
    :class:`MBARPooledResult` for what comes back. ``backend`` / ``device``
    are forwarded to :func:`~tps_cofolding.reweighting.mbar.solve_mbar_free_energies`.
    """
    states = build_reduced_potential_matrix(
        rows,
        ladder=ladder,
        sample_epochs=sample_epochs,
        bias_kbt_fn=bias_kbt_fn,
        per_replica_bias_kbt_fn=per_replica_bias_kbt_fn,
    )
    solution = solve_mbar_free_energies(
        states.u_kn,
        states.n_k,
        tol=tol,
        max_iter=max_iter,
        backend=backend,
        device=device,
    )
    log_w = mbar_log_weights(
        states.u_kn,
        states.n_k,
        solution.free_energies,
        backend=backend,
        device=device,
    )
    overlap = mbar_overlap_matrix(states.u_kn, states.n_k, solution.free_energies)
    return MBARPooledResult(
        log_weights=log_w,
        free_energies=solution.free_energies,
        states=states,
        solution=solution,
        overlap=overlap,
        ess_over_n=_ess_over_n(log_w),
    )


def _ess_over_n(log_weights: np.ndarray) -> float:
    """Kish effective sample fraction of already-normalised log weights."""
    log_w = np.asarray(log_weights, dtype=np.float64).reshape(-1)
    if log_w.size == 0:
        return float("nan")
    weights = np.exp(log_w - float(np.max(log_w)))
    total = float(np.sum(weights))
    return float(total * total / float(np.sum(weights**2)) / log_w.size)

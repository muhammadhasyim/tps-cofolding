"""Turn TPS replica samples into MBAR states over ``(rung, bias epoch)``.

Pooling replicas by giving each rung equal total weight is a choice, not an
estimator: it hands a rung that contributed almost no information the same say
as one that carried the run. MBAR instead solves for each state's free energy
and weights every sample by the mixture it actually came from. What makes that
affordable here is that the cross-evaluation matrix is analytic. A path's
weight at any rung follows from four persisted scalars
(:class:`~tps_cofolding.physics.tilt.PathStatSums`), so no trajectory has to be
re-scored, re-run, or even kept.

Reduced potentials
------------------
Take the untempered, unbiased path law ``P_1`` as the reference measure. Rung
``i`` running under bias epoch ``b`` samples ``P_i e^{-beta V_{i,b}}``, so

.. math::

    \\frac{\\mathrm{d}(P_i e^{-\\beta V_{i,b}})}{\\mathrm{d}P_1}
        = e^{-\\tilde u_{i,b}},
    \\qquad
    \\tilde u_{i,b}(\\Omega) = \\log W_i(\\Omega) + \\beta V_{i,b}(s(\\Omega)),

with ``log W_i = log(dP_1 / dP_i)`` the path weight this repo already computes
and ``beta V`` the OPES bias in units of ``kT``. Reading ``u~`` as an MBAR
reduced potential makes the base state ``u~_0 = 0`` by construction, and the
shared ``-log P_1(Omega)`` never appears because MBAR is invariant to a
per-sample offset of every state's potential.

Single-state reduction: with one state the base-state weight is
``w_n ∝ e^{u~_i} = e^{log W_i + beta V_i}``, which is exactly
:func:`~tps_cofolding.evaluation.tps.oneopes_fes.reweight_log_weights_for_samples`.

Bias epochs
-----------
In path-tempering modes the OPES kernels are shared across replicas, so the
epoch dimension is one bias per epoch rather than one per ``(rung, epoch)``
pair; rungs differ only by their ``bias_scale``. States are the product
``(rung, epoch)`` and are ordered by that pair.

A single epoch is the *freeze-then-static* reading of the run: it treats the
bias each sample saw as if it had been static throughout. That is exact once
deposition stops and is the recommended production setup. Splitting into
epochs is the data-efficient fallback for runs that adapted throughout, and it
comes with its own validity condition; see
:mod:`tps_cofolding.evaluation.tps.bias_epochs`.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from tps_cofolding.evaluation.tps.oneopes_fes import (
    PATH_STAT_FIELDS,
    ReplicaCVSample,
    filter_replica_samples,
    path_stat_arrays,
)
from tps_cofolding.physics.mbar import (
    MBARSolution,
    mbar_log_weights,
    mbar_overlap_matrix,
    solve_mbar_free_energies,
)
from tps_cofolding.physics.tilt import joint_tempering_log_weight_from_sums_batch

__all__ = [
    "BiasKbtFn",
    "MBARPooledResult",
    "MBARStates",
    "MissingPathStatistics",
    "PerReplicaBiasKbtFn",
    "build_reduced_potential_matrix",
    "mbar_pooled_log_weights",
    "solve_pooled_mbar",
]

#: Evaluates ``beta V_b`` at a batch of CVs: ``(epoch, cv[N, D]) -> [N]``.
#: Assumes one bias shared across every rung (up to ``bias_scale``); wrong for
#: an ``mw`` ladder with independent per-group kernels -- use
#: :data:`PerReplicaBiasKbtFn` there instead.
BiasKbtFn = Callable[[int, np.ndarray], np.ndarray]

#: Evaluates rung ``i``'s own ``beta V`` at a batch of CVs, at bias epoch
#: ``b``: ``(replica_idx, epoch, cv[N, D]) -> [N]``. This is the correct
#: cross-evaluator for an ``mw`` ladder with ``bias_sharing="per_group"``,
#: where each rung's OPES kernels are independent of every other rung's.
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
        The ``(rung, epoch)`` pair each state stands for, in state order.
    state_of_sample :
        State index of each sample, shape ``(N,)``.
    replica_of_sample :
        Rung each sample came from, shape ``(N,)``. Kept for per-replica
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
    """Build ``u~_{i,b}(Omega_n)`` for every ``(rung, epoch)`` state.

    Parameters
    ----------
    rows :
        Samples carrying path statistics; see
        :class:`~tps_cofolding.evaluation.tps.oneopes_fes.ReplicaCVSample`.
    ladder :
        Resolved rungs, one mapping per replica with keys ``replica_idx``,
        ``gamma``, ``c`` and optionally ``bias_scale``; see
        :func:`~tps_cofolding.evaluation.tps.replica_config.resolved_replica_ladder`.
    sample_epochs :
        Bias epoch of each sample. ``None`` puts every sample in epoch 0, the
        freeze-then-static reading.
    bias_kbt_fn :
        Evaluates ``beta V_b`` at a batch of CVs, assuming one bias shared
        across every rung. Required whenever more than one epoch is present,
        because a sample only ever recorded the bias of its *own* epoch. With
        a single epoch it defaults to that recorded value, preferring
        ``frozen_bias_kbt`` when the run froze deposition. Ignored when
        ``per_replica_bias_kbt_fn`` is given.
    per_replica_bias_kbt_fn :
        Evaluates rung ``i``'s own ``beta V_b`` at a batch of CVs. Use this
        instead of ``bias_kbt_fn`` for an ``mw`` ladder with
        ``bias_sharing="per_group"``, where cross-evaluating state ``i`` at a
        sample drawn on a *different* rung needs rung ``i``'s own kernels, not
        the sample's own recorded bias (which is a different rung's bias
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

    rungs = _ladder_by_replica(ladder)
    for row in samples:
        if int(row.replica_idx) not in rungs:
            raise ValueError(
                f"ladder has no entry for replica {row.replica_idx}; "
                f"got rungs {sorted(rungs)}",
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
        for idx in rungs:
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
    # for every rung, not just the one that produced the sample. That is the
    # same argument that licenses cross-rung replica exchange.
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
        for idx, (gamma, c, _) in rungs.items()
    }

    state_keys = [
        (idx, epoch) for idx in sorted(rungs) for epoch in unique_epochs
    ]
    key_to_state = {key: k for k, key in enumerate(state_keys)}
    u_kn = np.empty((len(state_keys), len(samples)), dtype=np.float64)
    for k, (idx, epoch) in enumerate(state_keys):
        bias_scale = rungs[idx][2]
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
    """Solve MBAR over the ``(rung, epoch)`` states and weight to the base state.

    See :func:`build_reduced_potential_matrix` for the arguments and
    :class:`MBARPooledResult` for what comes back. ``backend`` / ``device``
    are forwarded to :func:`~tps_cofolding.physics.mbar.solve_mbar_free_energies`.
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


def mbar_pooled_log_weights(
    rows: Sequence[ReplicaCVSample | Mapping[str, Any]],
    *,
    ladder: Sequence[Mapping[str, Any]],
    sample_epochs: Sequence[int] | None = None,
    bias_kbt_fn: BiasKbtFn | None = None,
    per_replica_bias_kbt_fn: PerReplicaBiasKbtFn | None = None,
    backend: str = "auto",
    device: str | None = "auto",
) -> np.ndarray:
    """Base-state ``log w_n``, a drop-in for the per-replica pooled weights."""
    return solve_pooled_mbar(
        rows,
        ladder=ladder,
        sample_epochs=sample_epochs,
        bias_kbt_fn=bias_kbt_fn,
        per_replica_bias_kbt_fn=per_replica_bias_kbt_fn,
        backend=backend,
        device=device,
    ).log_weights


def _ess_over_n(log_weights: np.ndarray) -> float:
    """Kish effective sample fraction of already-normalised log weights."""
    log_w = np.asarray(log_weights, dtype=np.float64).reshape(-1)
    if log_w.size == 0:
        return float("nan")
    weights = np.exp(log_w - float(np.max(log_w)))
    total = float(np.sum(weights))
    return float(total * total / float(np.sum(weights**2)) / log_w.size)

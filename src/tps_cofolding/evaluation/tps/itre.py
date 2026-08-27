"""Iterative Trajectory Reweighting (ITRE) for a time-dependent CV bias.

Giberti, Cheng, Tribello & Ceriotti, *J. Chem. Theory Comput.* **16**, 100
(2020) (arXiv:1911.01140). Under an adaptive bias ``V(s, t)`` the
instantaneous law is not the unbiased Boltzmann law; the usual umbrella
weight ``w ~ e^{beta V(s)}`` is only exact once ``V`` has frozen. While ``V``
is still growing, the missing piece is a scalar, time-dependent offset
``c(t)`` -- the average accumulated bias over the ensemble actually visited
-- so that ``w(t) ~ e^{beta[V(s(t), t) - c(t)]}``. ITRE solves for ``c(t)``
self-consistently from the trajectory alone (Eq. 13 of the paper), with no CV
grid and no exponential cost in dimension:

.. math::

    e^{-\\beta c(t)} = \\frac{\\int_0^t dt'\\,
        e^{\\beta[V(s(t'),t') - c(t') - V(s(t'),t)]}}
        {\\int_0^t dt'\\, e^{\\beta[V(s(t'),t') - c(t')]}}.

Discretizing continuous time onto a coarse grid of ``B`` bias snapshots
("epochs") turns this into a small causal fixed-point solve: ``c_b`` for
epoch ``b`` depends only on ``c_{b'}`` for ``b' <= b`` (already known), plus a
self-referential "own epoch" contribution which the fixed-point iteration in
:func:`solve_itre_offsets` resolves. A sample's own recorded bias *is*
``V_b(s)`` at its own epoch by definition, so that piece never needs a
cross-evaluator, and is used directly rather than trusting a reloaded
snapshot to reproduce it bit-for-bit.

Scope: what this module is not
-------------------------------
ITRE knows nothing about replica ladders, path Girsanov weights, score-scale
tempering, or OPES STATE kernels. It corrects exactly one thing: the missing
normalization of a *time-dependent* bias, for one Explore-sharing group (the
set of walkers that literally see the same kernel bank -- one shared group
under ``bias_sharing="global"``, one group per rung under
``bias_sharing="per_group"``; never the rung ladder itself). The corrected
weight composes with the cross-rung path weight and pooling policy exactly as
the raw recorded bias did before -- see :func:`apply_itre_time_correction`
and
:func:`~tps_cofolding.evaluation.tps.oneopes_fes.reweight_log_weights_pooled`.
Putting ITRE weights into the OPES kernel deposit itself (rather than into
post-hoc reweighting) is not standard ITRE and is deliberately not
implemented here.

After deposition freezes, a run has one epoch, and this reduces exactly to
the ordinary self-normalized ``e^{beta V}`` weight up to an additive constant
(see ``test_single_epoch_reduces_to_plain_snis``): ITRE has nothing left to
correct in that regime.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.special import logsumexp

from tps_cofolding.evaluation.tps.oneopes_fes import (
    ReplicaCVSample,
    filter_replica_samples,
)
from tps_cofolding.evaluation.tps.replica_config import MW_MODE
from tps_cofolding.physics.bias.reweighting import evaluate_bias_kbt_batch

__all__ = [
    "CrossBiasKbtFn",
    "ITREResult",
    "apply_itre_time_correction",
    "default_itre_groups",
    "group_bias_kbt_fn",
    "solve_itre_offsets",
]

#: Evaluates Explore-sharing group ``g``'s bias at epoch ``b``, at a batch of
#: CVs: ``(group, epoch, cv[N, D]) -> beta V_{g,b}(cv)[N]``.
CrossBiasKbtFn = Callable[[int, int, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class ITREResult:
    """One group's solved offsets and the corrected per-sample log-weights.

    Attributes
    ----------
    c :
        Offset ``c_b`` per epoch, shape ``(n_epochs,)``, dimensionless
        (``beta c``).
    log_weights :
        ``V_{e(n)}(s_n) - c_{e(n)}``, the ITRE-corrected replacement for the
        raw recorded bias, shape ``(N,)``, in the group's own sample order.
    converged, n_iter :
        Per-epoch convergence flag and iteration count of the inner
        fixed-point solve.
    residual :
        Last ``|c_b^{new} - c_b|`` of each epoch's inner loop. Below
        ``tol`` iff that epoch's ``converged`` flag is true (empty epochs
        report ``0.0`` and are treated as converged).
    """

    c: np.ndarray
    log_weights: np.ndarray
    converged: tuple[bool, ...]
    n_iter: tuple[int, ...]
    residual: tuple[float, ...]


def solve_itre_offsets(
    own_bias: np.ndarray | Sequence[float],
    epoch_of_sample: np.ndarray | Sequence[int],
    cross_bias_at_knot: Callable[[int], np.ndarray],
    *,
    n_epochs: int,
    tol: float = 1e-8,
    max_iter: int = 200,
) -> ITREResult:
    """Solve Eq. 13 of Giberti et al. on a discrete epoch grid, causally.

    Parameters
    ----------
    own_bias :
        ``beta V_{e(n)}(s_n)``, the bias each sample actually recorded, shape
        ``(N,)``.
    epoch_of_sample :
        Epoch index of each sample, in ``[0, n_epochs)``, shape ``(N,)``.
    cross_bias_at_knot :
        ``b -> beta V_b(s_n)`` for every sample ``n``, shape ``(N,)``. Only
        ever *needed* for samples with ``epoch_of_sample[n] < b`` (the
        causal, already-solved part of the history); the
        ``epoch_of_sample[n] == b`` entries are taken from ``own_bias``
        directly regardless of what this callable returns for them, since
        ``V_b(s_n) === own_bias[n]`` there by definition. That sidesteps any
        numerical mismatch between a recorded bias and a reloaded snapshot of
        the same epoch, and means a single-epoch problem never has to call
        this function meaningfully at all.
    n_epochs :
        Number of causally ordered epochs (bias snapshots), ``0..n_epochs-1``.
    tol, max_iter :
        Convergence controls for each epoch's inner fixed-point solve.

    Returns
    -------
    ITREResult

    Raises
    ------
    ValueError
        On shape mismatches, no samples, or an out-of-range epoch label.
    """
    own_bias = np.asarray(own_bias, dtype=np.float64).reshape(-1)
    epoch_of_sample = np.asarray(epoch_of_sample, dtype=np.int64).reshape(-1)
    n = own_bias.shape[0]
    if epoch_of_sample.shape[0] != n:
        raise ValueError(
            f"epoch_of_sample has {epoch_of_sample.shape[0]} entries but "
            f"own_bias has {n}",
        )
    if n == 0:
        raise ValueError("solve_itre_offsets needs at least one sample; got none")
    if int(n_epochs) < 1:
        raise ValueError(f"n_epochs must be >= 1; got {n_epochs}")
    if np.any(epoch_of_sample < 0) or np.any(epoch_of_sample >= n_epochs):
        raise ValueError(
            f"epoch_of_sample must be in [0, {n_epochs}); got range "
            f"[{int(epoch_of_sample.min())}, {int(epoch_of_sample.max())}]",
        )

    c = np.zeros(int(n_epochs), dtype=np.float64)
    converged: list[bool] = []
    n_iter: list[int] = []
    residual: list[float] = []
    for b in range(int(n_epochs)):
        mask_b = epoch_of_sample <= b
        if not np.any(mask_b):
            converged.append(True)
            n_iter.append(0)
            residual.append(0.0)
            continue
        mask_own_full = epoch_of_sample == b
        vb_all = np.asarray(cross_bias_at_knot(b), dtype=np.float64).reshape(-1)
        if vb_all.shape[0] != n:
            raise ValueError(
                f"cross_bias_at_knot({b}) returned {vb_all.shape[0]} values; "
                f"expected {n}",
            )
        own_b = own_bias[mask_b]
        prior_c = c[epoch_of_sample[mask_b]]
        mask_own = mask_own_full[mask_b]
        # V_b at a sample's own epoch equals its recorded bias exactly; use
        # that instead of whatever cross_bias_at_knot happened to return.
        vb_terms = np.where(mask_own, own_b, vb_all[mask_b])

        c_b = 0.0
        ok = False
        it = 0
        last_delta = 0.0
        for it in range(1, int(max_iter) + 1):
            log_den_terms = own_b - np.where(mask_own, c_b, prior_c)
            log_num_terms = log_den_terms - vb_terms
            c_b_new = float(logsumexp(log_den_terms) - logsumexp(log_num_terms))
            last_delta = abs(c_b_new - c_b)
            if last_delta < tol:
                c_b = c_b_new
                ok = True
                break
            c_b = c_b_new
        c[b] = c_b
        converged.append(ok)
        n_iter.append(it)
        residual.append(float(last_delta))

    log_weights = own_bias - c[epoch_of_sample]
    return ITREResult(
        c=c,
        log_weights=log_weights,
        converged=tuple(converged),
        n_iter=tuple(n_iter),
        residual=tuple(residual),
    )


def default_itre_groups(
    replica_indices: Sequence[int],
    *,
    tempering_mode: str | None,
    bias_sharing: str = "global",
) -> dict[int, int]:
    """Explore-sharing group per rung: one shared group, or one per rung.

    This mirrors
    :func:`~tps_cofolding.evaluation.tps.oneopes_fes.resolve_pooling_policy`'s
    reading of the ladder's bias topology, but for ITRE's *time* correction
    rather than SNIS pooling across rungs: a bias shared across the whole
    ladder needs one cooperative ``c(t)`` estimated from every walker's
    combined history; independent per-rung biases need one ``c_r(t)`` each,
    since pooling their histories together would average two different
    growing potentials into one nonsensical offset.
    """
    if tempering_mode == MW_MODE and str(bias_sharing).strip().lower() == "per_group":
        return {int(idx): int(idx) for idx in replica_indices}
    return {int(idx): 0 for idx in replica_indices}


def group_bias_kbt_fn(
    bias_by_group_per_epoch: Sequence[Mapping[int, Any]],
) -> CrossBiasKbtFn:
    """Adapt archived bias objects into the ``CrossBiasKbtFn`` ITRE needs.

    ``bias_by_group_per_epoch[epoch]`` maps a group id (see
    :func:`default_itre_groups`, or
    :func:`~tps_cofolding.physics.bias.checkpoint.group_of_replica_from_bias_graph`
    for a checkpoint-derived grouping) to that group's bias object at that
    epoch -- any :class:`~tps_cofolding.physics.bias.EnhancedSamplingBias`,
    restored from wherever the caller archived it (a dedicated bias-epoch
    snapshot, or a generation checkpoint's bias graph). Evaluation goes
    through :func:`~tps_cofolding.physics.bias.reweighting.evaluate_bias_kbt_batch`,
    so the ``bias_scale`` convention matches how ``explore_bias_kbt`` was
    originally recorded on a sample.
    """
    n_epochs = len(bias_by_group_per_epoch)

    def cross_bias_fn(group: int, epoch: int, cv: np.ndarray) -> np.ndarray:
        if epoch < 0 or epoch >= n_epochs:
            raise KeyError(f"epoch {epoch} out of range [0, {n_epochs})")
        by_group = bias_by_group_per_epoch[epoch]
        if group not in by_group:
            raise KeyError(f"group {group} has no archived bias at epoch {epoch}")
        return evaluate_bias_kbt_batch(by_group[group], cv)

    return cross_bias_fn


def apply_itre_time_correction(
    rows: Sequence[ReplicaCVSample | Mapping[str, Any]],
    *,
    group_of_replica: Mapping[int, int],
    epoch_of_sample: Sequence[int] | np.ndarray,
    cross_bias_fn: CrossBiasKbtFn,
    n_epochs: int,
    tol: float = 1e-8,
    max_iter: int = 200,
) -> tuple[list[ReplicaCVSample], dict[str, Any]]:
    """Replace each sample's raw bias with its ITRE time-corrected value.

    Partitions samples by *Explore-sharing group* (``group_of_replica``, see
    :func:`default_itre_groups` -- not the rung ladder), solves
    :func:`solve_itre_offsets` independently per group, and returns new rows
    with only ``explore_bias_kbt`` replaced by ``V(s,t) - c(t)``. Every other
    field -- in particular ``log_path_weight``, the cross-rung Girsanov
    factor -- is left untouched: composing this correction with tempered-rung
    pooling is the caller's job, via
    :func:`~tps_cofolding.evaluation.tps.oneopes_fes.reweight_log_weights_pooled`.

    Returns
    -------
    tuple
        The corrected rows (same order as
        :func:`~tps_cofolding.evaluation.tps.oneopes_fes.filter_replica_samples`
        would give for ``rows``) and a diagnostics dict keyed by group index
        (as a string, for JSON round-tripping) with that group's offsets,
        convergence, and sample count.
    """
    samples = filter_replica_samples(list(rows))
    if not samples:
        return [], {}
    epochs = np.asarray(list(epoch_of_sample), dtype=np.int64).reshape(-1)
    if epochs.shape[0] != len(samples):
        raise ValueError(
            f"epoch_of_sample has {epochs.shape[0]} entries but there are "
            f"{len(samples)} samples",
        )

    by_group: dict[int, list[int]] = {}
    for i, row in enumerate(samples):
        group = int(group_of_replica[int(row.replica_idx)])
        by_group.setdefault(group, []).append(i)

    corrected_bias = np.asarray(
        [
            float(row.frozen_bias_kbt if row.frozen_bias_kbt is not None else row.explore_bias_kbt)
            for row in samples
        ],
        dtype=np.float64,
    )
    diagnostics: dict[str, Any] = {}
    for group, indices in by_group.items():
        idx = np.asarray(indices, dtype=np.int64)
        own_bias = corrected_bias[idx]
        group_epochs = epochs[idx]
        group_cv = np.asarray([samples[i].cv for i in idx], dtype=np.float64)

        def _cross(b: int, *, _group: int = group, _cv: np.ndarray = group_cv) -> np.ndarray:
            return np.asarray(cross_bias_fn(_group, b, _cv), dtype=np.float64)

        result = solve_itre_offsets(
            own_bias,
            group_epochs,
            _cross,
            n_epochs=n_epochs,
            tol=tol,
            max_iter=max_iter,
        )
        corrected_bias[idx] = result.log_weights
        diagnostics[str(group)] = {
            "c": result.c.tolist(),
            "converged": list(result.converged),
            "n_iter": list(result.n_iter),
            "residual": list(result.residual),
            "n_samples": int(idx.size),
        }

    out_rows = [
        ReplicaCVSample(
            **{
                **row.__dict__,
                "explore_bias_kbt": float(corrected_bias[i]),
                # Pooling prefers frozen_bias_kbt when set; the time-corrected
                # value now lives in explore_bias_kbt and must be the one used.
                "frozen_bias_kbt": None,
            },
        )
        for i, row in enumerate(samples)
    ]
    return out_rows, diagnostics

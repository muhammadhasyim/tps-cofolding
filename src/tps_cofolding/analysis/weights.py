"""Weights that take the stored samples of a run back to the unbiased model distribution.

A run samples paths of the model under a bias, and a composite run also at tempered score scales. Every stored
sample ``n`` then represents the unbiased, untempered model with a weight ``w_n``, and an average under the model
is ``<A> = sum_n w_n A_n / sum_n w_n``. Three estimators of ``w_n`` are used, by kind of run:

``uniform``
    Independent generation: every draw comes from the model itself, ``ln w_n = 0``, and no draw is dropped.

``snis``
    Self-normalised importance sampling with the bias each sample was drawn under,

        ``ln w_n = a_r beta V(s_n) + beta V_mt,n + ln W_n``,

    where ``beta V`` is the OPES bias at the sample's CVs in ``kT``, ``a_r`` the factor by which the sample's
    replica scales it, ``V_mt`` the multithermal bias and ``W_n`` the path weight of a tempered replica (both
    zero on the untempered replica of the paper's runs). One normalisation ``sum_n w_n`` runs over the samples of
    all walkers. ``V`` is the bias in force *before* the sample's round deposited (:func:`pre_deposit_rows`),
    which is the one its move was accepted under; once the bias is frozen that is simply the frozen bias. A
    composite run whose replicas each carry their own bias is read from its untempered replica alone.

``epoch_mbar``
    For a run under one OPES bias that still moved after burn-in. The history of the bias is rebuilt by replaying
    the deposit journal and cut into ten epochs evenly spaced in rounds; each epoch is one thermodynamic state
    with the bias its walkers saw at the epoch's middle round, and the frozen bias is one more state. With the
    reduced potentials ``u_kn = a beta V_k(s_n) + c_n`` (``c_n`` the sample's own path and multithermal terms)
    the multistate Bennett acceptance ratio gives

        ``w_n = 1 / sum_k N_k exp(f_k - u_kn)``,

    the weight towards the unbiased state ``u = 0``, with ``N_k`` the samples drawn in state ``k`` and ``f_k``
    solved self-consistently. With a single state this is ``snis`` term for term.

Burn-in (:func:`burnin_mask`) drops the first part of every replica's samples, ordered by round (40% in the
paper's runs), before any of the weights is normalised or solved. :func:`load_cell` assembles all of this for one
run folder.
"""
from __future__ import annotations

import json
import logging
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from tps_cofolding.analysis.cell import (
    cell_kind,
    deposit_journal_path,
    newest_cv_dump,
    plane_columns,
    plane_spec,
    read_campaign,
    read_cv_dump,
)
from tps_cofolding.tps.samples import ReplicaCVSample
from tps_cofolding.reweighting.snis import reweight_log_weights_pooled

__all__ = [
    "CellRows",
    "CellSamples",
    "ESTIMATORS",
    "EpochMBARUnavailable",
    "EpochStates",
    "PreDepositReport",
    "burnin_mask",
    "effective_sample_size",
    "epoch_mbar_log_weights",
    "find_live_bank",
    "load_cell",
    "load_cell_rows",
    "opes_epoch_states",
    "pre_deposit_rows",
    "snis_log_weights",
    "uniform_log_weights",
]

logger = logging.getLogger(__name__)

#: What :func:`load_cell` accepts as ``estimator``; ``paper`` picks one of the other three by kind of run.
ESTIMATORS = ("paper", "uniform", "snis", "epoch_mbar")

#: Epochs the depositing phase of an OPES run is cut into.
N_EPOCHS = 10

#: Largest replica kept from a composite run whose replicas share one bias (``max_replica="auto"``).
SHARED_BIAS_MAX_REPLICA = 9

#: Stored samples at which a replayed final bias is compared with the run's own.
N_LIVE_CHECK = 20_000

_ROUND_RE = re.compile(r'"mc_step":\s*(-?\d+)')  # the journal spells the round ``mc_step``


# ---------------------------------------------------------------------------------------------- burn-in
def burnin_mask(
    round: np.ndarray,
    replica: np.ndarray,
    fraction: float,
    *,
    last_round: int | None = None,
) -> np.ndarray:
    """True for the samples kept after burn-in.

    Each replica is cut on its own: its ``n`` samples are ordered by round (samples of one round keep their
    stored order) and the first ``ceil(fraction * n)`` are dropped. The cut is a number of samples, so with
    several walkers per round it can fall inside a round. Samples of rounds after ``last_round`` are dropped and
    do not count towards ``n`` (default: the last round present).
    """
    step = np.asarray(round)
    ridx = np.asarray(replica)
    keep = np.zeros(step.shape, dtype=bool)
    if step.size == 0:
        return keep
    r_cut = int(step.max()) if last_round is None else int(last_round)
    live = step <= r_cut
    for rid in np.unique(ridx[live]):
        idx = np.flatnonzero(live & (ridx == rid))
        order = idx[np.argsort(step[idx], kind="stable")]
        keep[order[min(order.size, int(math.ceil(fraction * order.size))):]] = True
    return keep


# ------------------------------------------------------------------------------------- bias before a draw
@dataclass(frozen=True)
class PreDepositReport:
    """What :func:`pre_deposit_rows` did.

    Attributes
    ----------
    n_rows :
        Rows passed in.
    n_frozen :
        Rows that already carried a frozen bias and were left as they are.
    n_replaced :
        Rows whose recorded bias was replaced by the journal's pre-deposit value.
    n_swapped :
        Rows whose journal row holds another CV (the path was swapped in by a replica exchange after the
        deposit); they keep the recorded bias.
    n_missing :
        Rows without a journal row (or without a journal); they keep the recorded bias.
    timing :
        ``pre`` when every row that needed it was replaced, ``mixed`` when some were, ``post`` when none was.
    shift_kbt :
        Mean, median, maximum and minimum of recorded minus pre-deposit bias over the replaced rows (``kT``), or
        ``None`` when nothing was replaced.
    """

    n_rows: int
    n_frozen: int
    n_replaced: int
    n_swapped: int
    n_missing: int
    timing: str
    shift_kbt: dict[str, float] | None = None


def pre_deposit_rows(
    rows: Sequence[ReplicaCVSample],
    journal: Path | str | None,
) -> tuple[list[ReplicaCVSample], PreDepositReport]:
    """Rows carrying the bias they were drawn under: the bias before their round's deposit.

    A CV dump records the bias at each sample *after* the deposit of the sample's round. The deposit journal
    records, for the same round, replica and walker, the bias *before* it, which is the one the walker's move
    was made under. A row whose journal row carries the same CV takes the journal's OPES bias, and its
    multithermal bias where both record one. The pre-deposit value cannot be had by subtracting the sample's own
    kernel from the recorded bias: the other deposits of the round, the kernel merges and the normalisation all
    move with it. Every other row keeps its recorded value and is counted in the report: a row without a journal
    row, and a row whose journal row holds another CV. Rows that already carry a frozen bias are left untouched;
    after a freeze the bias no longer moves and the two values coincide.

    Returns the rows (new records only where a value was replaced) and a :class:`PreDepositReport`.
    """
    rows = list(rows)
    need: dict[tuple[int, int, int], int] = {}
    for i, r in enumerate(rows):
        if r.frozen_bias_kbt is None and r.frozen_total_bias_kbt is None:
            need[(int(r.mc_step), int(r.replica_idx), int(r.walker_idx))] = i
    n_frozen = len(rows) - len(need)
    if not need:
        return rows, PreDepositReport(len(rows), n_frozen, 0, 0, 0, "pre")
    journal = None if journal is None else Path(journal)
    if journal is None or not journal.is_file():
        logger.warning("no deposit journal (%s): the recorded, post-deposit bias is kept", journal)
        return rows, PreDepositReport(len(rows), n_frozen, 0, 0, len(need), "post")
    max_round = max(key[0] for key in need)
    out = list(rows)
    n_replaced = n_swapped = 0
    found: set[tuple[int, int, int]] = set()
    shifts: list[float] = []
    with journal.open(encoding="utf-8") as fh:
        for line in fh:
            m = _ROUND_RE.search(line)
            if m is None or int(m.group(1)) > max_round:
                continue
            d = json.loads(line)
            key = (int(d["mc_step"]), int(d.get("replica_idx", 0)), int(d.get("walker_idx", 0)))
            i = need.get(key)
            if i is None or key in found:
                continue
            found.add(key)
            r = rows[i]
            journal_cv = tuple(float(v) for v in d.get("cv") or ())
            if not journal_cv or not np.allclose(
                r.cv[: len(journal_cv)], journal_cv, rtol=0.0, atol=1e-6,
            ):
                n_swapped += 1
                continue
            pre = float(d["explore_bias_kbt"])
            multithermal = r.multithermal_bias_kbt
            if multithermal is not None and d.get("multithermal_bias_kbt") is not None:
                multithermal = float(d["multithermal_bias_kbt"])
            shifts.append(float(r.explore_bias_kbt) - pre)
            out[i] = replace(r, explore_bias_kbt=pre, multithermal_bias_kbt=multithermal)
            n_replaced += 1
    n_missing = len(need) - len(found)
    if n_missing:
        logger.warning("%d rows have no row in %s; their recorded bias is kept", n_missing, journal)
    shift = np.asarray(shifts)
    return out, PreDepositReport(
        n_rows=len(rows),
        n_frozen=n_frozen,
        n_replaced=n_replaced,
        n_swapped=n_swapped,
        n_missing=n_missing,
        timing="pre" if n_replaced == len(need) else ("mixed" if n_replaced else "post"),
        shift_kbt=({"mean": float(shift.mean()), "median": float(np.median(shift)), "max": float(shift.max()),
                    "min": float(shift.min())} if shift.size else None),
    )


# ------------------------------------------------------------------------------------------- estimators
def uniform_log_weights(n: int) -> np.ndarray:
    """``ln w = 0`` for ``n`` independent draws from the model."""
    return np.zeros(int(n), dtype=np.float64)


def snis_log_weights(
    rows: Sequence[ReplicaCVSample],
    *,
    tempering_mode: str | None = None,
    bias_scale: Mapping[int, float] | None = None,
) -> np.ndarray:
    """Unnormalised ``ln w_n = a_r beta V(s_n) + beta V_mt,n + ln W_n`` of every row.

    ``V`` is the frozen bias where a row carries one, otherwise the bias on the row (pass rows from
    :func:`pre_deposit_rows` to have it be the bias the sample was drawn under). ``bias_scale`` maps a replica to
    its ``a_r`` (1 where absent). The weights share one normalisation: they are not shifted per replica or per
    walker, and no row is dropped here.
    """
    return np.asarray(
        reweight_log_weights_pooled(
            rows,
            burnin_fraction=0.0,
            kbt0=1.0,  # unused by the weights (every term is stored in kT); the function asks for a positive value
            policy="opes_global",
            tempering_mode=tempering_mode,
            bias_scale_by_replica=dict(bias_scale) if bias_scale else None,
        ),
        dtype=np.float64,
    )


def effective_sample_size(log_weights: np.ndarray) -> float:
    """Kish effective sample size ``(sum_n w_n)^2 / sum_n w_n^2`` of a set of log-weights."""
    lw = np.asarray(log_weights, dtype=np.float64)
    if lw.size == 0:
        return 0.0
    w = np.exp(lw - lw.max())
    return float(w.sum() ** 2 / (w @ w))


class EpochMBARUnavailable(RuntimeError):
    """The stored data of a run cannot give the epoch states (the message says what is missing)."""


@dataclass
class EpochStates:
    """The epoch states of an OPES run, ready for the MBAR solve.

    Attributes
    ----------
    table :
        Reduced potentials of every sample under every state, evaluated on demand
        (:class:`~tps_cofolding.reweighting.epoch_mbar.OpesEpochMBAR`).
    starts, rounds :
        First round of each epoch and the round whose bias stands for it.
    last_deposit_round :
        Last round whose deposit could change the bias.
    live_bank :
        Which file the bias hyperparameters (and the bias the replay is compared with) came from.
    replay_check :
        Largest differences in ``kT`` between the replayed bias and what the run recorded.
    """

    table: Any
    starts: np.ndarray
    rounds: np.ndarray
    last_deposit_round: int
    live_bank: str
    replay_check: dict[str, Any] = field(default_factory=dict)

    @property
    def labels(self) -> list[str]:
        """A label per state: the epochs, then the final bias."""
        return list(self.table.state_labels)


def find_live_bank(generation: Path | str, run_dir: Path | str | None = None) -> tuple[Any, str]:
    """The OPES bias of a run as it was stored, and the name of what it was read from.

    The replay starts from an empty copy of this bias (its hyperparameters) and, when it is the bias of the
    generation itself, the replayed final bias is compared with it. In order: ``frozen_opes_bias.json`` of the
    generation; the last snapshot under ``bias_epochs/`` of the run folder (hyperparameters only); a
    ``live_opes_bank.json`` of the generation (the same bias exported from the restart state); the restart state
    ``rank_000/state.pt``. Returns ``(None, reason)`` when none exists.
    """
    from tps_cofolding.enhanced.opes.bias_epochs import discover_bias_epochs
    from tps_cofolding.reweighting.epoch_mbar import live_bank_from_state_pt, load_live_bank

    generation = Path(generation)
    frozen = generation / "frozen_opes_bias.json"
    if frozen.is_file():
        return load_live_bank(frozen), "frozen_opes_bias.json"
    if run_dir is not None:
        epochs = discover_bias_epochs(run_dir)
        if epochs:
            return load_live_bank(epochs[-1].path), f"bias_epochs/{epochs[-1].path.name} (hyperparameters only)"
    exported = generation / "live_opes_bank.json"
    if exported.is_file():
        return load_live_bank(exported), "live_opes_bank.json"
    state = generation / "rank_000" / "state.pt"
    if state.is_file():
        logger.warning("reading the OPES bias from %s (memory-mapped; slow on a large checkpoint)", state)
        return live_bank_from_state_pt(state), "state.pt"
    return None, "no frozen_opes_bias.json, bias_epochs/ snapshot, live_opes_bank.json or state.pt to take the bias from"


def _path_and_multithermal_terms(rows: Sequence[ReplicaCVSample]) -> np.ndarray:
    """``c_n = ln W_n + beta V_mt,n`` of every row, as the SNIS weight has them."""
    extra = np.empty(len(rows))
    for i, row in enumerate(rows):
        log_path_weight = 0.0 if row.log_path_weight is None else float(row.log_path_weight)
        multithermal = 0.0 if row.frozen_total_bias_kbt is not None else float(row.multithermal_bias_kbt or 0.0)
        extra[i] = log_path_weight + multithermal
    return extra


def opes_epoch_states(
    rows: Sequence[ReplicaCVSample],
    *,
    generation: Path | str,
    run_dir: Path | str | None = None,
    bias_scale: np.ndarray | None = None,
    n_epochs: int = N_EPOCHS,
) -> EpochStates:
    """The epoch states of a run under one OPES bias, from the replay of its deposit journal.

    ``rows`` are the samples as the CV dump stores them (with the recorded, post-deposit bias: the replay is
    checked against it) and ``generation`` the checkpoint generation they came from. The journal is replayed
    through an empty copy of the run's bias up to the last depositing round, with a snapshot at the middle round
    of each of ``n_epochs`` epochs. Three checks then compare the replay with what the run stored, and a
    difference beyond round-off raises
    :class:`~tps_cofolding.reweighting.epoch_mbar.ReplayMismatchError`: each journal row's recorded bias; the
    replayed final bias against the stored one and against the frozen bias recorded with the samples; and each
    snapshot against the bias recorded with the samples of the round before it (a dump records the bias after a
    round's deposit, which is the bias the next round saw).

    Raises :class:`EpochMBARUnavailable` when the journal or the bias is missing, or when the rows come from
    more than the untempered replica (the replay rebuilds one bias).
    """
    from tps_cofolding.reweighting.epoch_mbar import (
        build_opes_epoch_mbar,
        check_replay,
        epoch_layout,
        load_journal_records,
        replay_journal,
        static_bias_terms_kbt_from_state_pt,
    )

    generation = Path(generation)
    journal = generation / "rank_000" / "deposit_journal.jsonl"
    if not journal.is_file():
        raise EpochMBARUnavailable(f"no deposit journal at {journal}")
    live, source = find_live_bank(generation, run_dir)
    if live is None:
        raise EpochMBARUnavailable(source)
    n = len(rows)
    steps = np.fromiter((int(r.mc_step) for r in rows), dtype=np.int64, count=n)
    cv = np.asarray([r.cv for r in rows], dtype=np.float64)
    update_until = live.update_until
    max_round = int(steps.max()) if update_until is None else min(int(steps.max()), int(update_until))
    replicas = {int(r.replica_idx) for r in rows}
    if replicas != {0}:
        raise EpochMBARUnavailable(
            f"epoch MBAR replays one shared bias; the rows carry replicas {sorted(replicas)[:5]}",
        )
    records = load_journal_records(journal, max_step=max_round, replica_idx=0)
    if not records:
        raise EpochMBARUnavailable(f"deposit journal {journal} has no rows up to round {max_round}")
    journal_rounds = sorted({int(r.mc_step) for r in records})
    last_deposit = journal_rounds[-1] if update_until is None else min(journal_rounds[-1], int(update_until))
    starts, reps = epoch_layout(journal_rounds[0], last_deposit, n_epochs, available_steps=journal_rounds)
    replay = replay_journal(records, live, snapshot_steps=reps.tolist())
    logger.info("replayed %d journal rows to round %d (max |dV| %.2e kT)", replay.n_records, replay.last_step,
                replay.max_abs_err_kbt)

    scale = np.ones(n) if bias_scale is None else np.asarray(bias_scale, dtype=np.float64)
    walls_kbt, aux_kbt = static_bias_terms_kbt_from_state_pt(generation / "rank_000" / "state.pt", cv)
    static_sample_kbt = scale * walls_kbt + aux_kbt
    # the same stored samples every time, so that the reported differences are reproducible
    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(n, size=min(N_LIVE_CHECK, n), replace=False))
    frozen = np.array([rows[i].frozen_bias_kbt is not None and steps[i] > replay.last_deposit_step for i in pick])
    snapshots = {}
    for r in reps.tolist():
        at = np.flatnonzero(steps == int(r) - 1)
        if at.size:
            snapshots[int(r)] = (
                cv[at],
                np.array([rows[i].explore_bias_kbt for i in at], dtype=np.float64) - (walls_kbt[at] + aux_kbt[at]),
            )
    final_is_live = source in ("frozen_opes_bias.json", "live_opes_bank.json", "state.pt")
    report = check_replay(
        replay,
        live=live if final_is_live else None,
        live_cv=cv[pick] if final_is_live else None,
        recorded_cv=cv[pick[frozen]] if frozen.any() else None,
        recorded_kbt=(
            np.array([rows[i].frozen_bias_kbt for i in pick[frozen]], dtype=np.float64)
            - (walls_kbt[pick[frozen]] + aux_kbt[pick[frozen]])
            if frozen.any()
            else None
        ),
        snapshot_samples=snapshots,
    )
    table = build_opes_epoch_mbar(
        replay,
        starts=starts,
        reps=reps,
        steps=steps,
        cv=cv,
        bias_scale=scale,
        extra_n=_path_and_multithermal_terms(rows) + static_sample_kbt,
    )
    return EpochStates(table=table, starts=np.asarray(starts), rounds=np.asarray(reps),
                       last_deposit_round=int(replay.last_deposit_step), live_bank=source, replay_check=report)


def epoch_mbar_log_weights(states: EpochStates, keep: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Normalised MBAR log-weights of the kept samples towards the unbiased state, and a summary of the solve.

    MBAR is solved over the states the kept samples were drawn in (a state without kept samples does not enter
    the unbiased weights). The log-weights come in row order of ``keep`` and sum to one after exponentiation.
    The summary lists the states used, their sample counts ``N_k``, their ``f_k`` (``f = 0`` for the first),
    whether the solver converged and the effective sample size as a fraction of the kept samples.
    """
    from tps_cofolding.reweighting.epoch_mbar import solve_selected_states

    table = states.table
    res = solve_selected_states(table.state_of_sample, table.u_kn, np.asarray(keep, dtype=bool))
    summary = {
        "states": [table.state_labels[int(k)] for k in res.states],
        "n_k": res.n_k.astype(int).tolist(),
        "f_k": [float(v) for v in res.free_energies],
        "converged": bool(res.solution.converged),
        "gradient_norm": float(res.solution.gradient_norm),
        "ess_fraction": float(res.ess_over_n),
    }
    return res.log_weights, summary


# ------------------------------------------------------------------------------------------- one cell
@dataclass(frozen=True)
class CellSamples:
    """The kept samples of one run with their weights.

    Attributes
    ----------
    cv :
        ``(n, k)`` values of every stored CV; column ``j`` is ``cv_names[j]``.
    cv_names :
        Names of the stored CVs.
    log_weights :
        ``ln w_n`` towards the unbiased model: zero (``uniform``), unnormalised (``snis``) or normalised to
        ``sum_n w_n = 1`` (``epoch_mbar``). Only ratios of weights mean anything.
    round, walker, replica :
        Where each sample came from.
    estimator :
        The estimator actually used: ``uniform``, ``snis`` or ``epoch_mbar``. It differs from the one asked for
        when ``paper`` was resolved, or when epoch MBAR was not available and SNIS was used instead (``info``
        then says why).
    ess :
        Kish effective sample size ``(sum w)^2 / sum w^2``.
    kind :
        ``independent``, ``opes`` or ``composite``.
    plane :
        Names of the two CVs that span the campaign's plane.
    burnin_fraction :
        The burn-in fraction applied.
    last_round :
        The last round in the dump (before burn-in).
    info :
        Diagnostics: the dump read, the pre-deposit report, whether every kept sample was drawn under the frozen
        bias, and for epoch MBAR the epochs, the replay check and the solve.
    """

    cv: np.ndarray
    cv_names: tuple[str, ...]
    log_weights: np.ndarray
    round: np.ndarray
    walker: np.ndarray
    replica: np.ndarray
    estimator: str
    ess: float
    kind: str
    plane: tuple[str, str]
    burnin_fraction: float
    last_round: int
    info: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def n(self) -> int:
        """Number of kept samples."""
        return int(self.log_weights.shape[0])

    @property
    def ess_fraction(self) -> float:
        """Effective sample size as a fraction of the kept samples."""
        return self.ess / self.n if self.n else 0.0

    @property
    def weights(self) -> np.ndarray:
        """``w_n`` scaled so that the largest is one."""
        return np.exp(self.log_weights - self.log_weights.max())

    def column(self, name: str) -> np.ndarray:
        """The values of the CV called ``name``."""
        return self.cv[:, self.cv_names.index(name)]

    def on_plane(self, x: str | None = None, y: str | None = None) -> np.ndarray:
        """``(n, 2)`` values of two CVs (default: the campaign's plane)."""
        return np.stack([self.column(x or self.plane[0]), self.column(y or self.plane[1])], axis=1)


def _max_replica(max_replica: int | str | None, kind: str, bias_sharing: str) -> int | None:
    if max_replica == "auto":
        if kind != "composite":
            return None
        return 0 if bias_sharing == "per_group" else SHARED_BIAS_MAX_REPLICA
    return None if max_replica is None else int(max_replica)


def load_cell(
    run_dir: Path | str,
    campaign_yaml: Path | str | Mapping[str, Any],
    *,
    estimator: str = "paper",
    bias_timing: str = "pre",
    burnin_fraction: float | None = None,
    max_replica: int | str | None = "auto",
    finite_plane: bool = False,
    n_epochs: int = N_EPOCHS,
) -> CellSamples:
    """The kept samples of a run, from its newest CV dump, with weights towards the unbiased model.

    Parameters
    ----------
    run_dir :
        The run's output folder.
    campaign_yaml :
        The campaign the run was started from (its YAML file, or the mapping read from it). It gives the kind of
        run, the plane and the burn-in fraction.
    estimator :
        ``paper`` (default) uses ``uniform`` for independent generation, ``epoch_mbar`` for a run under one OPES
        bias unless every kept sample was drawn under the frozen bias, and ``snis`` otherwise (there SNIS and
        epoch MBAR are the same estimator). ``uniform``, ``snis`` and ``epoch_mbar`` ask for one of them;
        ``epoch_mbar`` is defined for a run under one OPES bias only, and falls back to ``snis`` with a warning
        when the run's files cannot give the epoch states.
    bias_timing :
        ``pre`` (default): SNIS with the bias in force before each draw (:func:`pre_deposit_rows`); ``post``:
        with the bias the dump recorded, after the deposit of the sample's round.
    burnin_fraction :
        Fraction of every replica's samples dropped (:func:`burnin_mask`). Default: none of the independent
        draws under ``uniform``; the campaign's ``study.fes.burnin_fraction`` in every other case.
    max_replica :
        Largest replica read. ``auto`` (default) reads every replica of a run that is not composite, the
        untempered replica of a composite run whose replicas each carry their own bias, and replicas 0 to 9 of
        one whose replicas share a bias. An integer sets the limit; ``None`` removes it.
    finite_plane :
        Also drop, before the weights are normalised or solved, the samples whose two plane CVs are not finite.
    n_epochs :
        Epochs of ``epoch_mbar``.

    Returns
    -------
    CellSamples
        The samples that passed burn-in, in the order the dump stores them.
    """
    if estimator not in ESTIMATORS:
        raise ValueError(f"estimator must be one of {ESTIMATORS}; got {estimator!r}")
    if bias_timing not in ("pre", "post"):
        raise ValueError(f"bias_timing must be 'pre' or 'post'; got {bias_timing!r}")
    run_dir = Path(run_dir)
    campaign = campaign_yaml if isinstance(campaign_yaml, Mapping) else read_campaign(campaign_yaml)
    spec = plane_spec(campaign)
    kind = cell_kind(campaign)
    if estimator == "epoch_mbar" and kind != "opes":
        raise ValueError(f"epoch MBAR is defined for a run under one OPES bias; this run is {kind}")
    dump_path = newest_cv_dump(run_dir)
    if dump_path is None:
        raise FileNotFoundError(f"no CV dump under {run_dir}")
    dump = read_cv_dump(dump_path)
    rows = dump.rows
    cap = _max_replica(max_replica, kind, dump.bias_sharing)
    if cap is not None:
        rows = [r for r in rows if int(r.replica_idx) <= cap]
    if not rows:
        raise ValueError(f"no samples in {dump_path}")
    n = len(rows)
    step = np.fromiter((int(r.mc_step) for r in rows), dtype=np.int64, count=n)
    replica = np.fromiter((int(r.replica_idx) for r in rows), dtype=np.int64, count=n)
    walker = np.fromiter((int(r.walker_idx) for r in rows), dtype=np.int64, count=n)
    cv = np.array([r.cv for r in rows], dtype=np.float64).reshape(n, -1)
    names = dump.cv_names if len(dump.cv_names) == cv.shape[1] else spec.dump_cvs
    if len(names) != cv.shape[1]:
        raise ValueError(f"{dump_path} stores {cv.shape[1]} CV columns but names {list(dump.cv_names)}; the "
                         f"campaign stores {list(spec.dump_cvs)}")
    ix, iy, name_x, name_y = plane_columns(dump.cv_names, spec)

    uniform = estimator == "uniform" or (estimator == "paper" and kind == "independent")
    scales = dump.bias_scale or None
    info: dict[str, Any] = {"dump": str(dump_path), "n_rows": n}
    if uniform:
        raw = uniform_log_weights(n)
        used = "uniform"
    else:
        if bias_timing == "pre":
            rows_drawn, report = pre_deposit_rows(rows, deposit_journal_path(dump_path))
            info["pre_deposit"] = report
        else:
            rows_drawn = rows
        raw = snis_log_weights(rows_drawn, tempering_mode=dump.tempering_mode, bias_scale=scales)
        used = "snis"
        del rows_drawn
    if burnin_fraction is None:
        fraction = 0.0 if (uniform and kind == "independent") else spec.burnin_fraction
    else:
        fraction = float(burnin_fraction)
    keep = burnin_mask(step, replica, fraction) & np.isfinite(raw)
    if finite_plane:
        keep &= np.isfinite(cv[:, [ix, iy]]).all(axis=1)
    frozen_all = all(r.frozen_bias_kbt is not None or r.frozen_total_bias_kbt is not None
                     for r, kept in zip(rows, keep) if kept)
    info["frozen_all_kept"] = bool(frozen_all)

    log_w = raw
    if estimator == "epoch_mbar" or (estimator == "paper" and kind == "opes" and not frozen_all):
        scale = np.array([float((scales or {}).get(int(k), 1.0)) for k in replica])
        try:
            states = opes_epoch_states(rows, generation=dump_path.parent, run_dir=run_dir, bias_scale=scale,
                                       n_epochs=n_epochs)
        except EpochMBARUnavailable as exc:
            logger.warning("epoch MBAR unavailable for %s (%s); using SNIS", run_dir, exc)
            info["fallback"] = str(exc)
        else:
            log_w = np.full(n, -np.inf)
            if keep.any():
                log_w[keep], summary = epoch_mbar_log_weights(states, keep)
                info["mbar"] = summary
            used = "epoch_mbar"
            info.update(epoch_starts=[int(s) for s in states.starts], epoch_rounds=[int(r) for r in states.rounds],
                        last_deposit_round=states.last_deposit_round, live_bank=states.live_bank,
                        replay_check=states.replay_check, state_labels=states.labels)
    kept = np.flatnonzero(keep)
    log_kept = log_w[kept]
    return CellSamples(
        cv=cv[kept],
        cv_names=tuple(names),
        log_weights=log_kept,
        round=step[kept],
        walker=walker[kept],
        replica=replica[kept],
        estimator=used,
        ess=effective_sample_size(log_kept),
        kind=kind,
        plane=(name_x, name_y),
        burnin_fraction=fraction,
        last_round=int(step.max()),
        info=info,
    )


# ------------------------------------------------------------------------------------- every row of a cell
@dataclass
class CellRows:
    """Every stored sample of one run, burn-in included, with weights that can be solved for any selection.

    :class:`CellSamples` holds the samples kept at the last round with their weights. An analysis that follows a
    run over its rounds needs every sample and, at each round, the weights of the samples kept at that round.

    Attributes
    ----------
    cv, cv_names :
        ``(n, k)`` values of the stored CVs and their names.
    round, walker, replica :
        Where each sample came from.
    raw :
        ``ln w_n`` of self-normalised importance sampling for every row, before burn-in: zero for ``uniform``,
        otherwise with the bias before each draw (``bias_timing="pre"``) or the recorded one.
    valid :
        True for the rows whose ``raw`` is finite; only those carry a weight.
    estimator :
        ``uniform``, ``snis`` or ``epoch_mbar``.
    kind, plane, burnin_fraction, last_round :
        As in :class:`CellSamples`; the burn-in fraction is the campaign's and is not applied here.
    info :
        Diagnostics: the dump read, the pre-deposit report, the epochs and the replay check of epoch MBAR, and
        ``fallback`` when epoch MBAR was asked for and could not be had.
    """

    cv: np.ndarray
    cv_names: tuple[str, ...]
    round: np.ndarray
    walker: np.ndarray
    replica: np.ndarray
    raw: np.ndarray
    valid: np.ndarray
    estimator: str
    kind: str
    plane: tuple[str, str]
    burnin_fraction: float
    last_round: int
    info: dict[str, Any] = field(default_factory=dict, repr=False)
    states: EpochStates | None = field(default=None, repr=False)

    @property
    def n(self) -> int:
        """Number of stored samples."""
        return int(self.raw.shape[0])

    def column(self, name: str) -> np.ndarray:
        """The values of the CV called ``name``."""
        return self.cv[:, self.cv_names.index(name)]

    def log_weights_of(self, mask: np.ndarray) -> np.ndarray:
        """``ln w`` of the rows selected by ``mask``, in row order.

        For ``uniform`` and ``snis`` these are the rows' own ``raw`` values. For ``epoch_mbar`` MBAR is solved
        again over the states the selected rows were drawn in, and the weights sum to one. The mask must select
        valid rows only.
        """
        sel = np.asarray(mask, dtype=bool)
        if not np.array_equal(sel & self.valid, sel):
            raise ValueError("the mask selects rows without a finite weight (combine it with .valid)")
        if self.states is None:
            return self.raw[sel]
        return epoch_mbar_log_weights(self.states, sel)[0]


def load_cell_rows(
    run_dir: Path | str,
    campaign_yaml: Path | str | Mapping[str, Any],
    *,
    estimator: str = "snis",
    bias_timing: str = "pre",
    max_replica: int | str | None = "auto",
    n_epochs: int = N_EPOCHS,
) -> CellRows:
    """Every stored sample of a run from its newest CV dump, with weights that can be solved at any round.

    Parameters
    ----------
    run_dir, campaign_yaml :
        As for :func:`load_cell`.
    estimator :
        ``snis`` (default), ``uniform`` or ``epoch_mbar``. Epoch MBAR is defined for a run under one OPES bias;
        when the run's files cannot give the epoch states it falls back to ``snis`` with a warning (``info`` then
        says why). A replay that disagrees with what the run stored raises
        :class:`~tps_cofolding.reweighting.epoch_mbar.ReplayMismatchError`.
    bias_timing, max_replica, n_epochs :
        As for :func:`load_cell`.
    """
    if estimator not in ("uniform", "snis", "epoch_mbar"):
        raise ValueError(f"estimator must be 'uniform', 'snis' or 'epoch_mbar'; got {estimator!r}")
    if bias_timing not in ("pre", "post"):
        raise ValueError(f"bias_timing must be 'pre' or 'post'; got {bias_timing!r}")
    run_dir = Path(run_dir)
    campaign = campaign_yaml if isinstance(campaign_yaml, Mapping) else read_campaign(campaign_yaml)
    spec = plane_spec(campaign)
    kind = cell_kind(campaign)
    if estimator == "epoch_mbar" and kind != "opes":
        raise ValueError(f"epoch MBAR is defined for a run under one OPES bias; this run is {kind}")
    dump_path = newest_cv_dump(run_dir)
    if dump_path is None:
        raise FileNotFoundError(f"no CV dump under {run_dir}")
    dump = read_cv_dump(dump_path)
    rows = dump.rows
    cap = _max_replica(max_replica, kind, dump.bias_sharing)
    if cap is not None:
        rows = [r for r in rows if int(r.replica_idx) <= cap]
    if not rows:
        raise ValueError(f"no samples in {dump_path}")
    n = len(rows)
    step = np.fromiter((int(r.mc_step) for r in rows), dtype=np.int64, count=n)
    replica = np.fromiter((int(r.replica_idx) for r in rows), dtype=np.int64, count=n)
    walker = np.fromiter((int(r.walker_idx) for r in rows), dtype=np.int64, count=n)
    cv = np.array([r.cv for r in rows], dtype=np.float64).reshape(n, -1)
    names = dump.cv_names if len(dump.cv_names) == cv.shape[1] else spec.dump_cvs
    if len(names) != cv.shape[1]:
        raise ValueError(f"{dump_path} stores {cv.shape[1]} CV columns but names {list(dump.cv_names)}; the "
                         f"campaign stores {list(spec.dump_cvs)}")
    _, _, name_x, name_y = plane_columns(dump.cv_names, spec)
    scales = dump.bias_scale or None
    info: dict[str, Any] = {"dump": str(dump_path), "n_rows": n}
    if estimator == "uniform":
        raw = uniform_log_weights(n)
    else:
        if bias_timing == "pre":
            rows_drawn, report = pre_deposit_rows(rows, deposit_journal_path(dump_path))
            info["pre_deposit"] = report
        else:
            rows_drawn = rows
        raw = snis_log_weights(rows_drawn, tempering_mode=dump.tempering_mode, bias_scale=scales)
        del rows_drawn
    used, states = ("uniform" if estimator == "uniform" else "snis"), None
    if estimator == "epoch_mbar":
        scale = np.array([float((scales or {}).get(int(k), 1.0)) for k in replica])
        try:
            states = opes_epoch_states(rows, generation=dump_path.parent, run_dir=run_dir, bias_scale=scale,
                                       n_epochs=n_epochs)
        except EpochMBARUnavailable as exc:
            logger.warning("epoch MBAR unavailable for %s (%s); using SNIS", run_dir, exc)
            info["fallback"] = str(exc)
        else:
            used = "epoch_mbar"
            info.update(epoch_starts=[int(s) for s in states.starts], epoch_rounds=[int(r) for r in states.rounds],
                        last_deposit_round=states.last_deposit_round, live_bank=states.live_bank,
                        replay_check=states.replay_check, state_labels=states.labels)
    return CellRows(
        cv=cv, cv_names=tuple(names), round=step, walker=walker, replica=replica, raw=raw,
        valid=np.isfinite(raw), estimator=used, kind=kind, plane=(name_x, name_y),
        burnin_fraction=float(spec.burnin_fraction), last_round=int(step.max()), info=info, states=states,
    )

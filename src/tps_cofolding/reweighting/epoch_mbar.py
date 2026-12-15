"""MBAR over the bias epochs of an OPES run, rebuilt by replaying its deposit journal.

With one bias state, MBAR is self-normalised importance sampling (SNIS): the
weight of a sample is ``e^{a beta V(s)}`` for whatever ``V`` it is credited
to. The SNIS reading of an adaptive run credits each sample with the bias it
was recorded under, or with the frozen bias once deposition stopped, and in
either case uses one state. To let MBAR combine the run's history properly,
the history has to be cut into states, and the run kept no copy of its bank
at earlier times. The deposit journal (one row per walker per round, written
*before* the bank update, with the bias each walker saw) is enough to rebuild
it: :func:`replay_journal` feeds the rows back through the bank's own
``update_batch`` in round order, from an empty copy of the live bank.

Exactness of the replay
-----------------------
The replay starts from the live bank's hyperparameters (``state_dict`` then
``reset_kernels``: adaptive-sigma walkers, ``num_walkers``, ``update_until``,
height cap and merge settings all carried over), keeps the live first-tick
no-op, passes each round's rows in journal order with their walker ids and
recorded height scales, and lets ``update_until`` stop it exactly where the
live bank stopped. Every row then checks it: before the round's update, the
replayed bank evaluated at the row's CV must equal the row's recorded
``explore_bias_kbt``, which the live run computed with the same
``batch_evaluate`` on the live bank. :func:`check_replay` raises
:class:`ReplayMismatchError` when any row or the final bank (against the
live one, e.g. ``frozen_opes_bias.json``) differs beyond round-off. One
thing is not replayable: a metadynamics bank with a neighbour list computes
its deposit weights through a list whose rebuild history depends on the
live acceptance-step evaluations, which are not journaled; that bank is held
to a looser tolerance (:func:`replay_tolerance_kbt`).

Epoch states
------------
Rounds ``1 .. last`` (``last`` = the final depositing round, ``update_until``
under a freeze) are cut into ``n_epochs`` epochs evenly spaced in rounds.
Epoch ``e`` stands for the bank its walkers saw at its representative round
(the midpoint by default), and every sample of the epoch is credited to it,
which is the usual epoch approximation (its error is the bank's drift across
the epoch; see :mod:`tps_cofolding.enhanced.opes.bias_epochs`). The final
bank is one more state: under a freeze it is exactly the bias of every
later sample, otherwise it holds no samples and does not affect the weights.
The reduced potential of sample ``n`` in state ``k`` is
``u_kn = a beta V_k(s_n) + c_n``, with ``c_n`` the sample's path and
multithermal terms (common to all states, kept so that the one-state case is
SNIS term for term); the target is the unbiased state ``u = 0``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tps_cofolding.io.journal import DepositRecord, records_from_payload
from tps_cofolding.enhanced.opes.bias import TorchOPESBias
from tps_cofolding.reweighting.mbar import (
    MBARSolution,
    mbar_log_weights,
    mbar_weight_matrix,
    solve_mbar_free_energies,
)

__all__ = [
    "DEFAULT_N_EPOCHS",
    "EpochMBARResult",
    "JournalReplay",
    "OpesEpochMBAR",
    "ReplayMismatchError",
    "assign_epoch_states",
    "build_opes_epoch_mbar",
    "check_replay",
    "epoch_layout",
    "evaluate_bank_kbt",
    "fresh_bank_like",
    "live_bank_from_state_pt",
    "load_journal_records",
    "load_live_bank",
    "replay_journal",
    "replay_tolerance_kbt",
    "solve_selected_states",
]

#: Epochs a run's depositing phase is cut into by default.
DEFAULT_N_EPOCHS = 10

#: Largest ``|V_replay - V_recorded|`` in ``kT`` accepted as round-off. The
#: recorded values went through the same float64 ``batch_evaluate`` on the
#: same kernels, so an exact replay differs only by summation order (2e-11 kT
#: measured on mek1 ``opes_explore``, 36,704 rows).
DEFAULT_REPLAY_ATOL_KBT = 1e-8

#: Tolerance for a metadynamics bank whose deposit weights went through a
#: neighbour list (see :func:`replay_tolerance_kbt`); 7.3e-6 kT measured on
#: chignolin ``opes_metad`` over 124,616 rows, 4.9e-7 kT on its final bank.
NLIST_REPLAY_ATOL_KBT = 1e-4

_STEP_RE = re.compile(r'"mc_step":\s*(-?\d+)')

#: Pair evaluations (points x kernels x dims) per chunk of :func:`evaluate_bank_kbt`.
_EVAL_BUDGET = 16_000_000


class ReplayMismatchError(RuntimeError):
    """The replayed bank does not reproduce what the live run recorded."""


def load_journal_records(
    path: Path | str,
    *,
    max_step: int | None = None,
    replica_idx: int | None = None,
) -> list[DepositRecord]:
    """Raw deposit rows of a ``deposit_journal.jsonl``, optionally up to ``max_step``.

    Rows past ``max_step`` are skipped before JSON parsing (a frozen run keeps
    journaling every round after its last deposit).
    """
    rows: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            if max_step is not None:
                m = _STEP_RE.search(line)
                if m is not None and int(m.group(1)) > int(max_step):
                    continue
            rows.append(json.loads(line))
    records = records_from_payload(rows)
    if replica_idx is not None:
        records = [rec for rec in records if int(rec.replica_idx) == int(replica_idx)]
    return records


def fresh_bank_like(live: TorchOPESBias, *, device: str | torch.device = "cpu") -> TorchOPESBias:
    """An empty bank with every hyperparameter of ``live``, ready to replay from round 1."""
    bank = TorchOPESBias.from_state_dict(live.state_dict(), device=device)
    bank.reset_kernels()
    bank.extra_bias_fn = getattr(live, "extra_bias_fn", None)
    bank.excluded_region_fn = getattr(live, "excluded_region_fn", None)
    return bank


def evaluate_bank_kbt(bank: TorchOPESBias, cv: np.ndarray) -> np.ndarray:
    """``beta V(s)`` of a bank at many CVs (leading ``bank.ndim`` columns), in chunks."""
    arr = np.asarray(cv, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    arr = arr[:, : int(bank.ndim)]
    n = arr.shape[0]
    out = np.empty(n, dtype=np.float64)
    chunk = max(256, _EVAL_BUDGET // max(1, int(bank.n_kernels) * int(bank.ndim)))
    for start in range(0, n, chunk):
        points = torch.as_tensor(arr[start:start + chunk], dtype=bank.dtype, device=bank.device)
        out[start:start + chunk] = (bank.batch_evaluate(points) / float(bank.kbt)).detach().cpu().numpy()
    return out


@dataclass
class JournalReplay:
    """A replayed bank history and the evidence that it matches the live one.

    Attributes
    ----------
    banks :
        ``round -> bank`` as the walkers of that round saw it (before the
        round's update), for every requested snapshot round.
    final :
        The bank after the last replayed round.
    first_step, last_step :
        First and last journaled rounds replayed.
    last_deposit_step :
        Last round whose update could deposit (``min(last_step, update_until)``).
    update_until :
        The live bank's freeze round, ``None`` if it never froze.
    n_records, n_checked :
        Rows replayed, and rows whose recorded bias was compared.
    max_abs_err_kbt, worst_step :
        Largest ``|V_replay - V_recorded|`` over the checked rows and its round.
    """

    banks: dict[int, TorchOPESBias]
    final: TorchOPESBias
    first_step: int
    last_step: int
    last_deposit_step: int
    update_until: int | None
    n_records: int
    n_checked: int
    max_abs_err_kbt: float
    worst_step: int | None


def replay_journal(
    records: Sequence[DepositRecord],
    template: TorchOPESBias,
    *,
    snapshot_steps: Sequence[int] = (),
    check: bool = True,
    device: str | torch.device = "cpu",
) -> JournalReplay:
    """Rebuild a bank's history from its raw deposit journal (see the module notes).

    ``records`` must be one bank's raw rows (one replica's, for a per-group
    ladder) in journal order; rows after the live freeze are ignored by the
    bank exactly as they were live.
    """
    if not records:
        raise ValueError("replay_journal needs at least one deposit record")
    if any(str(rec.source) != "raw" for rec in records):
        raise ValueError("replay_journal needs raw deposit rows, not a live_bank snapshot journal")
    bank = fresh_bank_like(template, device=device)
    kbt = float(bank.kbt)
    by_step: dict[int, list[int]] = {}
    for i, rec in enumerate(records):
        by_step.setdefault(int(rec.mc_step), []).append(i)
    wanted = {int(s) for s in snapshot_steps}
    banks: dict[int, TorchOPESBias] = {}
    max_err, worst, n_checked = 0.0, None, 0
    steps = sorted(by_step)
    for step in steps:
        idx = by_step[step]
        cv = torch.as_tensor([records[i].cv for i in idx], dtype=bank.dtype, device=bank.device)
        if step in wanted:
            banks[step] = bank.snapshot()
        if check:
            replayed = (bank.batch_evaluate(cv) / kbt).detach().cpu().numpy()
            recorded = np.asarray(
                [
                    records[i].kernel_bias_kbt
                    if records[i].kernel_bias_kbt is not None
                    else records[i].explore_bias_kbt
                    for i in idx
                ],
                dtype=np.float64,
            )
            err = float(np.max(np.abs(replayed - recorded)))
            n_checked += len(idx)
            if worst is None or err > max_err:
                max_err, worst = err, step
        heights = [records[i].height_scale_live for i in idx]
        if all(h is None or float(h) == 1.0 for h in heights):
            scales = None
        else:
            scales = torch.as_tensor(
                [1.0 if h is None else float(h) for h in heights], dtype=bank.dtype, device=bank.device,
            )
        bank.update_batch(cv, step, height_scales=scales, walker_ids=[int(records[i].walker_idx) for i in idx])
    update_until = bank.update_until
    last_step = steps[-1]
    last_deposit = last_step if update_until is None else min(last_step, int(update_until))
    return JournalReplay(
        banks=banks,
        final=bank,
        first_step=steps[0],
        last_step=last_step,
        last_deposit_step=last_deposit,
        update_until=update_until,
        n_records=len(records),
        n_checked=n_checked,
        max_abs_err_kbt=max_err,
        worst_step=worst,
    )


def replay_tolerance_kbt(bank: TorchOPESBias) -> float:
    """Tolerance :func:`check_replay` applies to a bank's replay.

    Round-off (:data:`DEFAULT_REPLAY_ATOL_KBT`) unless the bank evaluates its
    metadynamics deposit weights through a neighbour list. The list is rebuilt
    whenever a walker's CV leaves it, and the live run also evaluated the bank
    at proposals (Metropolis acceptance) that the journal does not record, so
    the live rebuild history (which kernels deposited since the last rebuild a
    deposit weight sees) cannot be replayed. Its effect is a ``~1e-5``
    relative perturbation of individual heights:
    :data:`NLIST_REPLAY_ATOL_KBT`.
    """
    return NLIST_REPLAY_ATOL_KBT if bool(getattr(bank, "nlist", False)) else DEFAULT_REPLAY_ATOL_KBT


def check_replay(
    replay: JournalReplay,
    *,
    live: TorchOPESBias | None = None,
    live_cv: np.ndarray | None = None,
    recorded_cv: np.ndarray | None = None,
    recorded_kbt: np.ndarray | None = None,
    snapshot_samples: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
    atol_kbt: float | None = None,
) -> dict[str, Any]:
    """Raise :class:`ReplayMismatchError` unless the replay reproduces the live run.

    Checks, each to ``atol_kbt`` (default :func:`replay_tolerance_kbt` of the
    final bank):

    * every journal row's recorded bias (measured during the replay);
    * the replayed final bank against the ``live`` bank (e.g.
      ``frozen_opes_bias.json`` or the checkpointed bank) at ``live_cv``;
    * the final bank against ``recorded_kbt`` at ``recorded_cv`` (the stored
      samples' ``frozen_bias_kbt`` after a freeze);
    * each snapshot bank against stored samples recorded with it,
      ``snapshot_samples[round] = (cv, explore_bias_kbt)``, which also proves
      the stored CV columns feed the bias in the right order. A CV dump
      records a sample's bias *after* its round's deposit (the journal row:
      before), so the samples recorded with the bank round ``r`` saw are those
      of round ``r - 1``.

    Returns the measured errors.
    """
    tol = replay_tolerance_kbt(replay.final) if atol_kbt is None else float(atol_kbt)
    report: dict[str, Any] = {
        "atol_kbt": tol,
        "n_records": replay.n_records,
        "n_checked": replay.n_checked,
        "journal_max_abs_err_kbt": replay.max_abs_err_kbt,
        "journal_worst_step": replay.worst_step,
    }
    if replay.n_checked and not replay.max_abs_err_kbt <= tol:
        raise ReplayMismatchError(
            f"replayed bank differs from the journal's recorded bias by {replay.max_abs_err_kbt:.3e} kT "
            f"(round {replay.worst_step}); tolerance {tol:.1e}",
        )
    if live is not None and live_cv is not None:
        mine = evaluate_bank_kbt(replay.final, live_cv)
        theirs = evaluate_bank_kbt(live, live_cv)
        err = float(np.max(np.abs(mine - theirs))) if mine.size else 0.0
        report["live_bank_max_abs_err_kbt"] = err
        report["live_bank_n_points"] = int(mine.size)
        if not err <= tol:
            raise ReplayMismatchError(
                f"replayed final bank differs from the live bank by {err:.3e} kT on {mine.size} stored samples",
            )
    if recorded_cv is not None and recorded_kbt is not None:
        mine = evaluate_bank_kbt(replay.final, recorded_cv)
        rec = np.asarray(recorded_kbt, dtype=np.float64).reshape(-1)
        err = float(np.max(np.abs(mine - rec))) if mine.size else 0.0
        report["frozen_samples_max_abs_err_kbt"] = err
        report["frozen_samples_n"] = int(mine.size)
        if not err <= tol:
            raise ReplayMismatchError(
                f"replayed final bank differs from the samples' recorded frozen bias by {err:.3e} kT",
            )
    if snapshot_samples:
        worst, n_pts = 0.0, 0
        for step, (cv, rec) in snapshot_samples.items():
            if int(step) not in replay.banks or len(rec) == 0:
                continue
            mine = evaluate_bank_kbt(replay.banks[int(step)], cv)
            err = float(np.max(np.abs(mine - np.asarray(rec, dtype=np.float64))))
            n_pts += int(mine.size)
            if err > worst:
                worst = err
            if not err <= tol:
                raise ReplayMismatchError(
                    f"replayed bank at round {step} differs from the stored samples' recorded bias by {err:.3e} kT",
                )
        report["snapshot_samples_max_abs_err_kbt"] = worst
        report["snapshot_samples_n"] = n_pts
    return report


def epoch_layout(
    first_step: int,
    last_deposit_step: int,
    n_epochs: int = DEFAULT_N_EPOCHS,
    *,
    representative: str = "mid",
    available_steps: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Epoch starts (evenly spaced in rounds) and each epoch's representative round.

    Returns ``(starts, reps)``: epoch ``e`` covers rounds
    ``[starts[e], starts[e+1])`` (the last one up to ``last_deposit_step``
    inclusive), and its bank is the one seen at round ``reps[e]``
    (``representative`` = ``mid``, ``start`` or ``end``), snapped to the
    nearest journaled round in ``available_steps`` within the epoch.
    """
    lo, hi = int(first_step), int(last_deposit_step)
    if hi < lo:
        raise ValueError(f"last_deposit_step {hi} precedes first_step {lo}")
    n = max(1, min(int(n_epochs), hi - lo + 1))
    edges = np.unique(np.floor(np.linspace(lo, hi + 1, n + 1)).astype(np.int64))
    starts, ends = edges[:-1], edges[1:] - 1
    if representative == "mid":
        reps = (starts + ends) // 2
    elif representative == "start":
        reps = starts.copy()
    elif representative == "end":
        reps = ends.copy()
    else:
        raise ValueError(f"representative must be mid, start or end; got {representative!r}")
    if available_steps is not None:
        avail = np.unique(np.asarray(list(available_steps), dtype=np.int64))
        for e in range(reps.size):
            inside = avail[(avail >= starts[e]) & (avail <= ends[e])]
            if inside.size:
                reps[e] = int(inside[np.argmin(np.abs(inside - reps[e]))])
    return starts, reps


def assign_epoch_states(
    steps: np.ndarray,
    starts: np.ndarray,
    last_deposit_step: int,
) -> np.ndarray:
    """State of each sample: its epoch, or ``len(starts)`` (the final bank) after ``last_deposit_step``.

    A sample of round ``t <= last_deposit_step`` saw the bank before round
    ``t``'s update, so it belongs to its epoch; a later sample saw the final
    bank. Samples before the first epoch go to epoch 0.
    """
    s = np.asarray(steps, dtype=np.int64)
    state = np.clip(np.searchsorted(np.asarray(starts, dtype=np.int64), s, side="right") - 1, 0, None)
    state[s > int(last_deposit_step)] = len(starts)
    return state


@dataclass
class EpochMBARResult:
    """MBAR over the epoch states for one selection of samples.

    ``log_weights`` are normalised base-state (unbiased) log weights of the
    selected samples, in selection order. ``states`` lists the sampled states
    the solve used (indices into :attr:`OpesEpochMBAR.state_labels`),
    ``n_k`` their counts, ``free_energies`` their ``f_k`` (gauge ``f_0 = 0``).
    ``weight_matrix`` (``(n, K)``) feeds the uncertainty functions of
    :mod:`tps_cofolding.reweighting.mbar`.
    """

    log_weights: np.ndarray
    states: np.ndarray
    n_k: np.ndarray
    free_energies: np.ndarray
    solution: MBARSolution
    weight_matrix: np.ndarray
    ess_over_n: float


def solve_selected_states(
    state_of_sample: np.ndarray,
    u_rows: Callable[[list[int], np.ndarray], np.ndarray],
    mask: np.ndarray | None = None,
    *,
    backend: str = "numpy",
) -> EpochMBARResult:
    """MBAR on a selection of samples, over the states those samples were drawn from.

    ``u_rows(states, mask)`` returns the ``(len(states), n_selected)`` reduced
    potentials. Only sampled states enter the base-state (``u = 0``) weights,
    so unsampled ones are never requested.
    """
    sos = np.asarray(state_of_sample, dtype=np.int64)
    sel = np.ones(sos.shape[0], dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    state = sos[sel]
    if state.size == 0:
        raise ValueError("no samples selected")
    states = np.unique(state)
    u = np.asarray(u_rows(states.tolist(), sel), dtype=np.float64).reshape(states.size, state.size)
    n_k = np.array([(state == k).sum() for k in states], dtype=np.float64)
    sol = solve_mbar_free_energies(u, n_k, backend=backend)
    log_w = mbar_log_weights(u, n_k, sol.free_energies, backend="numpy")
    w = np.exp(log_w - log_w.max())
    return EpochMBARResult(
        log_weights=log_w,
        states=states,
        n_k=n_k,
        free_energies=sol.free_energies,
        solution=sol,
        weight_matrix=mbar_weight_matrix(u, n_k, sol.free_energies),
        ess_over_n=float(w.sum() ** 2 / (w @ w) / w.size),
    )


@dataclass
class OpesEpochMBAR:
    """Reduced potentials of every sample under every epoch state, built lazily.

    Parameters
    ----------
    banks :
        One bank per state, in state order (epochs then the final bank).
    state_of_sample :
        State each sample was drawn under (:func:`assign_epoch_states`).
    cv :
        Sample CVs; the bias acts on the leading ``bank.ndim`` columns.
    bias_scale :
        ``a`` of each sample's replica (1 for an unscaled OPES cell).
    extra_n :
        Per-sample term common to all states (path weight + multithermal),
        as in the SNIS weight.
    state_labels :
        A label per state (e.g. ``epoch 3 @ round 210``, ``final``).
    """

    banks: list[TorchOPESBias]
    state_of_sample: np.ndarray
    cv: np.ndarray
    bias_scale: np.ndarray
    extra_n: np.ndarray
    state_labels: list[str]
    _rows: dict[int, np.ndarray] = field(default_factory=dict, repr=False)

    @property
    def n_states(self) -> int:
        return len(self.banks)

    def bias_row(self, state: int) -> np.ndarray:
        """``beta V_state`` at every sample (cached)."""
        k = int(state)
        if k not in self._rows:
            self._rows[k] = evaluate_bank_kbt(self.banks[k], self.cv)
        return self._rows[k]

    def u_kn(self, states: Sequence[int], mask: np.ndarray | None = None) -> np.ndarray:
        """``u_kn = a beta V_k + c_n`` for the given states and samples."""
        sel = slice(None) if mask is None else np.asarray(mask, dtype=bool)
        rows = [self.bias_scale[sel] * self.bias_row(k)[sel] + self.extra_n[sel] for k in states]
        return np.stack(rows) if rows else np.zeros((0, 0))

    def solve(self, mask: np.ndarray | None = None, *, backend: str = "numpy") -> EpochMBARResult:
        """MBAR over the states sampled by the selected samples, weights to the unbiased state.

        States holding none of the selected samples do not enter the base-state
        weights, so they are left out of the solve (and never evaluated).
        """
        return solve_selected_states(self.state_of_sample, self.u_kn, mask, backend=backend)

    def drift_kbt(self, mask: np.ndarray | None = None) -> list[float]:
        """``max_n |beta V_{e+1} - beta V_e|`` over the selected samples, per adjacent pair of states."""
        sel = slice(None) if mask is None else np.asarray(mask, dtype=bool)
        out = []
        for k in range(self.n_states - 1):
            d = np.abs(self.bias_row(k + 1)[sel] - self.bias_row(k)[sel])
            out.append(float(d.max()) if d.size else 0.0)
        return out


def build_opes_epoch_mbar(
    replay: JournalReplay,
    *,
    starts: np.ndarray,
    reps: np.ndarray,
    steps: np.ndarray,
    cv: np.ndarray,
    bias_scale: np.ndarray,
    extra_n: np.ndarray,
) -> OpesEpochMBAR:
    """Assemble :class:`OpesEpochMBAR` from a replay whose ``banks`` hold every ``reps`` round."""
    missing = [int(r) for r in reps if int(r) not in replay.banks]
    if missing:
        raise ValueError(f"replay has no snapshot for representative rounds {missing}")
    banks = [replay.banks[int(r)] for r in reps] + [replay.final]
    labels = [f"epoch {e} [{int(starts[e])}..] @ round {int(r)}" for e, r in enumerate(reps)]
    labels.append(
        f"final bank (round {replay.last_deposit_step}"
        + (", frozen)" if replay.update_until is not None and replay.last_step > replay.last_deposit_step else ")"),
    )
    return OpesEpochMBAR(
        banks=banks,
        state_of_sample=assign_epoch_states(steps, starts, replay.last_deposit_step),
        cv=np.asarray(cv, dtype=np.float64),
        bias_scale=np.asarray(bias_scale, dtype=np.float64),
        extra_n=np.asarray(extra_n, dtype=np.float64),
        state_labels=labels,
    )


def load_live_bank(path: Path | str) -> TorchOPESBias:
    """A kernel-state JSON (``frozen_opes_bias.json``, a ``bias_epochs`` snapshot) as a bank."""
    return TorchOPESBias.load_state(path, device="cpu")


def live_bank_from_state_pt(state_pt: Path | str, *, group: int = 0) -> TorchOPESBias:
    """The group's OPES bank from a generation ``state.pt`` (memory-mapped; slow on big files)."""
    from tps_cofolding.io.checkpoint.payload import load_bias_graph_from_checkpoint_payload
    from tps_cofolding.io.checkpoint.bias_graph import group_of_replica_from_bias_graph, restore_bias_graph_checkpoint

    payload = torch.load(Path(state_pt), map_location="cpu", weights_only=True, mmap=True)
    graph, _, _ = load_bias_graph_from_checkpoint_payload(payload)
    del payload
    built = restore_bias_graph_checkpoint(graph, device="cpu")
    sharing = group_of_replica_from_bias_graph(graph)
    slot0 = next(slot for slot, gid in sharing.items() if gid == int(group))
    current = graph.replica_slots[slot0].get("explore")
    seen: set[str] = set()
    while current is not None and str(current) not in seen:
        current = str(current)
        seen.add(current)
        obj = built[current]
        if isinstance(obj, TorchOPESBias):
            return obj
        record = graph.nodes.get(current)
        current = None if record is None else record.inner_id
    raise RuntimeError(f"no TorchOPESBias for group {group} in {state_pt}")


def static_bias_terms_kbt_from_state_pt(
    state_pt: Path | str,
    cv: np.ndarray,
    *,
    group: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(walls_kbt, aux_kbt)`` for static walls and umbrella restraints in ``state.pt``."""
    from tps_cofolding.enhanced.restraints import CompositeBias, HarmonicUmbrellaBias
    from tps_cofolding.io.checkpoint.bias_graph import (
        group_of_replica_from_bias_graph,
        restore_bias_graph_checkpoint,
    )
    from tps_cofolding.io.checkpoint.payload import load_bias_graph_from_checkpoint_payload

    arr = np.asarray(cv, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    n = arr.shape[0]
    walls_kbt = np.zeros(n, dtype=np.float64)
    aux_kbt = np.zeros(n, dtype=np.float64)
    state_path = Path(state_pt)
    if not state_path.is_file():
        return walls_kbt, aux_kbt
    payload = torch.load(state_path, map_location="cpu", weights_only=True, mmap=True)
    graph, _, _ = load_bias_graph_from_checkpoint_payload(payload)
    del payload
    has_wall_or_umb = any(
        rec.node_type in {"CompositeBias", "HarmonicUmbrellaBias"}
        for rec in graph.nodes.values()
    )
    if not has_wall_or_umb:
        return walls_kbt, aux_kbt
    built = restore_bias_graph_checkpoint(graph, device="cpu")
    sharing = group_of_replica_from_bias_graph(graph)
    slot0 = next((slot for slot, gid in sharing.items() if gid == int(group)), None)
    if slot0 is None:
        return walls_kbt, aux_kbt
    pts = torch.as_tensor(arr, dtype=torch.float64)
    current = graph.replica_slots[slot0].get("explore")
    seen: set[str] = set()
    while current is not None and str(current) not in seen:
        current = str(current)
        seen.add(current)
        obj = built[current]
        if isinstance(obj, CompositeBias) and obj.walls:
            for wall in obj.walls:
                kbt_w = float(getattr(wall, "kbt", 1.0) or 1.0)
                for row_i in range(n):
                    walls_kbt[row_i] += float(wall.evaluate(pts[row_i])) / kbt_w
        record = graph.nodes.get(current)
        current = None if record is None else record.inner_id
    for aux_id in graph.replica_slots[slot0].get("aux") or ():
        aux_obj = built.get(str(aux_id))
        inner_aux = getattr(aux_obj, "inner", aux_obj)
        if isinstance(inner_aux, HarmonicUmbrellaBias) and hasattr(aux_obj, "evaluate"):
            kbt_a = float(getattr(aux_obj, "kbt", 1.0) or 1.0)
            for row_i in range(n):
                aux_kbt[row_i] += float(aux_obj.evaluate(pts[row_i])) / kbt_a
    return walls_kbt, aux_kbt

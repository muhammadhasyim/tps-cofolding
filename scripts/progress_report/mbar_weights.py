"""Estimator and normalisation switches of the progress-report loaders.

``fes2d.load`` and ``convergence_basins.load_rows`` weight a cell's CV samples
towards the unbiased base state. Three keywords (CLI ``--estimator``,
``--normalization`` and ``--bias-timing`` in the scripts that call them) choose
how. ``snis`` / ``pooled`` / ``post`` is the weighting of before 20 Oct 2026,
served by the original code; the default bias timing is now ``pre``.

``estimator``
    ``snis`` (default)  self-normalised importance sampling with the recorded
                        biases (``reweight_log_weights_pooled``, policy
                        ``opes_global``); composite cells keep the untempered
                        rung when the bias is per group.
    ``mbar``            MBAR (:mod:`tps_cofolding.physics.mbar`) over states that
                        depend on the cell type:

                        * i.i.d.: one unbiased state; MBAR is uniform SNIS.
                        * OPES: bias epochs rebuilt by replaying the deposit
                          journal (:mod:`tps_cofolding.evaluation.tps.epoch_mbar`),
                          ``N_EPOCHS`` epochs evenly spaced in rounds over the
                          depositing phase plus the final (frozen) bank, every
                          sample evaluated under every sampled state. The replay
                          is verified row by row against the journal, and the
                          final bank against the live one and the samples'
                          recorded frozen bias; a mismatch raises. No journal
                          (or no bank to take the hyperparameters from) falls
                          back to SNIS with a warning and
                          ``estimator_used = "snis"``. A sample is credited to
                          the bank it was drawn under (the journal's
                          pre-update bank of its round); the CV dump records
                          the bias *after* the round's deposit, which is what
                          SNIS uses, so before a freeze the two readings also
                          differ by each round's own deposit (up to a few kT
                          in the first rounds, ~1e-3 kT after burn-in).
                        * composite: *rung-only with final banks*: one state per
                          rung, every rung's reduced potential evaluated with
                          that rung's checkpointed (final) kernel bank and
                          multithermal bias plus its path weight
                          (``composite_fes.rung_reduced_potentials``, the code the
                          page's ``mbar_rw`` surfaces use), all rungs pooled.
                          The banks' history is not resolved: every kept sample
                          is credited to the final banks. That is exact only
                          after a freeze; on a cell that never froze it is
                          biased (OCC_13226 composite_explore: rung 0 alone with
                          its final bank gives dF2 = 0.54 against 0.86 from SNIS
                          with the recorded bias; all 125 rungs 0.53).

``normalization``
    ``pooled`` (default) one normalisation over all samples.
    ``per_walker``       each walker's weights normalised on their own, walkers
                         then averaged with equal weight. A walker that never
                         refreshes its seed (initial noise and rigid motions,
                         ``eta_r``) samples its own conditional target; pooled
                         weights converge to the ``1/Z_r``-weighted mixture of the
                         walkers' conditional means, per-walker ones to their
                         equal average. Needs the seed lineage of each sample:
                         a single-rung cell without exchange or reshuffle has it
                         (``walker_idx``); a ladder does not (swaps move whole
                         seeds between slots and the dump records only the slot),
                         so a composite cell falls back to ``pooled`` with
                         ``normalization_used = "pooled"`` and the missing fields
                         named in ``normalization_note``.

``bias_timing``
    ``pre`` (default)    each sample carries the bias it was drawn under, the
                         pre-deposit bank of its round, from the deposit journal
                         (:func:`pre_deposit_rows`); frozen rows are untouched.
    ``post``             the CV dump's value, recorded after the round's deposit.
                         The two differ by the round's own deposit: up to 17 kT
                         in a cell's first rounds, 1e-4 kT on PF0708 opes_metad's
                         dF after burn-in, nothing on a cell frozen before it.

Burn-in is each rung's own ``mc_step``-ordered cut (``_post_burnin_indices``,
``convergence_basins.burnin_mask``), the same for every rung as for rung 0.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from scipy.special import logsumexp

logger = logging.getLogger(__name__)

ESTIMATORS = ("snis", "mbar")
NORMALIZATIONS = ("pooled", "per_walker")
DEFAULT_ESTIMATOR = "snis"
DEFAULT_NORMALIZATION = "pooled"
BIAS_TIMINGS = ("post", "pre")
#: ``pre``: the bank each sample was drawn under, from the deposit journal (``pre_deposit_rows``). It leaves every
#: frozen row alone, so a cell whose kept samples all follow its freeze gets exactly its old weights (checked on
#: mek1 ``opes_explore``: max |d log w| = 0 after burn-in); ``post`` (the CV dump's value, after the round's
#: deposit) reproduces the weights of before 20 Oct 2026 through the original code.
DEFAULT_BIAS_TIMING = "pre"
COMPOSITE = frozenset({"composite_metad", "composite_explore"})

#: Epochs of an OPES cell's depositing phase (``TPS_MBAR_EPOCHS`` overrides).
N_EPOCHS = int(os.environ.get("TPS_MBAR_EPOCHS", "10"))
#: Optional directory caching replayed epoch banks between runs (``TPS_MBAR_CACHE_DIR``).
CACHE_DIR = os.environ.get("TPS_MBAR_CACHE_DIR") or None
#: Torch device for the composite rung replay (``TPS_MBAR_DEVICE``).
DEVICE = os.environ.get("TPS_MBAR_DEVICE", "cpu")
#: Stored samples compared against the live bank.
N_LIVE_CHECK = 20_000

LINEAGE_MISSING = (
    "seed lineage not recorded: the CV dump gives each sample's rung (replica_idx), slot within the rung "
    "(walker_idx) and round (mc_step) only; replica swaps move whole seeds (x0, rigid motions) between slots, "
    "so a slot is not a seed. Missing: a per-sample seed/lineage id, or the slot permutation after every "
    "accepted swap"
)


def add_estimator_args(ap: Any) -> None:
    """``--estimator``, ``--normalization`` and ``--bias-timing`` on an ``argparse`` parser."""
    ap.add_argument("--estimator", choices=ESTIMATORS, default=DEFAULT_ESTIMATOR,
                    help="sample weights: snis (recorded biases, default) or mbar (epoch / rung states)")
    ap.add_argument("--normalization", choices=NORMALIZATIONS, default=DEFAULT_NORMALIZATION,
                    help="pooled (default) or per_walker (each seed lineage normalised alone, equal weights)")
    ap.add_argument("--bias-timing", dest="bias_timing", choices=BIAS_TIMINGS, default=DEFAULT_BIAS_TIMING,
                    help="bias a sample is reweighted with: pre (the bank it was drawn under, from the deposit "
                         "journal) or post (the CV dump's value, after its round's deposit); default "
                         f"{DEFAULT_BIAS_TIMING}")


def estimator_kwargs(args: Any) -> dict[str, str]:
    """The loader keywords an ``add_estimator_args`` namespace asks for, minus those at their defaults."""
    out = {}
    for key, default in (("estimator", DEFAULT_ESTIMATOR), ("normalization", DEFAULT_NORMALIZATION),
                         ("bias_timing", DEFAULT_BIAS_TIMING)):
        value = getattr(args, key, default)
        if value != default:
            out[key] = value
    return out


def uses_todays_code(estimator: str, normalization: str, bias_timing: str) -> bool:
    """True for the one combination the loaders still serve through their original code path."""
    check_choice(estimator, normalization)
    if bias_timing not in BIAS_TIMINGS:
        raise ValueError(f"bias_timing must be one of {BIAS_TIMINGS}; got {bias_timing!r}")
    return (estimator, normalization, bias_timing) == ("snis", "pooled", "post")


def check_choice(estimator: str, normalization: str) -> None:
    if estimator not in ESTIMATORS:
        raise ValueError(f"estimator must be one of {ESTIMATORS}; got {estimator!r}")
    if normalization not in NORMALIZATIONS:
        raise ValueError(f"normalization must be one of {NORMALIZATIONS}; got {normalization!r}")


def is_default(estimator: str, normalization: str) -> bool:
    check_choice(estimator, normalization)
    return estimator == DEFAULT_ESTIMATOR and normalization == DEFAULT_NORMALIZATION


def cell_kind(method: str) -> str:
    """``iid``, ``opes`` or ``composite``."""
    if method in COMPOSITE:
        return "composite"
    return "iid" if method == "iid" else "opes"


# ------------------------------------------------------------------------------------- bias timing
_STEP_RE = re.compile(r'"mc_step":\s*(-?\d+)')


def pre_deposit_rows(rows: Sequence[Any], dump_path: Path | None) -> tuple[list[Any], dict[str, Any]]:
    """Rows carrying the bias they were drawn under: the pre-deposit bank of their round.

    A CV dump records each sample's ``explore_bias_kbt`` (and ``multithermal_bias_kbt``) *after* its round's
    deposit; the deposit journal (``<checkpoint>/rank_000/deposit_journal.jsonl``) records, for the same
    ``(round, rung, walker)``, the values *before* it, which is the bank the walker's move was made under. In
    order of preference:

    (a) a row whose journal row carries the same CV takes the journal's values;
    (b) subtracting the sample's own kernel is not possible from stored data: the round's other deposits and
        merges, the normalisation ``Z`` and the KDE norm all move with it, so only the bank history (the journal
        replay) gives the pre-deposit value, and that is (a);
    (c) every other row keeps its recorded value and is counted: no journal, no journal row, or a journal row
        with another CV (the slot's path was swapped in by an exchange after the deposit, so the last move it
        went through, that exchange, used the post-deposit bias).

    Rows that already carry a frozen bias (``frozen_bias_kbt`` / ``frozen_total_bias_kbt``) are left untouched:
    after a freeze the bank no longer moves, so pre and post coincide, and leaving them makes the change exactly
    zero there. Returns the rows (new objects only where replaced) and a report.
    """
    from dataclasses import replace

    rows = list(rows)
    info: dict[str, Any] = {"bias_timing_requested": "pre", "n_rows": len(rows)}
    need: dict[tuple[int, int, int], int] = {}
    for i, r in enumerate(rows):
        if r.frozen_bias_kbt is None and r.frozen_total_bias_kbt is None:
            need[(int(r.mc_step), int(r.replica_idx), int(r.walker_idx))] = i
    info["n_frozen_kept"] = len(rows) - len(need)
    journal = None if dump_path is None else Path(dump_path).parent / "rank_000" / "deposit_journal.jsonl"
    if not need:
        info.update(bias_timing_used="pre", n_replaced=0, note="every row carries a frozen bias (pre = post)")
        return rows, info
    if journal is None or not journal.is_file():
        info.update(bias_timing_used="post", n_replaced=0, n_no_journal=len(need),
                    note="no deposit journal: the recorded (post-deposit) bias is kept")
        logger.warning("bias timing pre unavailable (no deposit journal next to %s); keeping the recorded bias", dump_path)
        return rows, info
    max_step = max(k[0] for k in need)
    out = list(rows)
    n_rep = n_swapped = 0
    found: set[tuple[int, int, int]] = set()
    changes = []
    with journal.open(encoding="utf-8") as fh:
        for line in fh:
            m = _STEP_RE.search(line)
            if m is None or int(m.group(1)) > max_step:
                continue
            d = json.loads(line)
            key = (int(d["mc_step"]), int(d.get("replica_idx", 0)), int(d.get("walker_idx", 0)))
            i = need.get(key)
            if i is None or key in found:
                continue
            found.add(key)
            r = rows[i]
            jcv = tuple(float(v) for v in d.get("cv") or ())
            if not jcv or tuple(float(v) for v in r.cv[: len(jcv)]) != jcv:
                n_swapped += 1
                continue
            pre = float(d["explore_bias_kbt"])
            mt = r.multithermal_bias_kbt
            if mt is not None and d.get("multithermal_bias_kbt") is not None:
                mt = float(d["multithermal_bias_kbt"])
            changes.append(float(r.explore_bias_kbt) - pre)
            out[i] = replace(r, explore_bias_kbt=pre, multithermal_bias_kbt=mt)
            n_rep += 1
    no_row = len(need) - len(found)
    ch = np.asarray(changes)
    info.update(
        bias_timing_used="pre" if n_rep == len(need) else ("mixed" if n_rep else "post"),
        n_replaced=n_rep, n_swapped_kept_post=n_swapped, n_no_journal_row=no_row, journal=str(journal),
        post_minus_pre_kbt=({"mean": float(ch.mean()), "median": float(np.median(ch)), "max": float(ch.max()),
                             "min": float(ch.min())} if ch.size else None),
    )
    if no_row:
        logger.warning("bias timing pre: %d rows of %s have no journal row; keeping their recorded bias", no_row, dump_path)
    return out, info


# ------------------------------------------------------------------------------------------ lineage
def walker_lineage(rows: Sequence[Any], dump_path: Path | None, kind: str) -> tuple[np.ndarray | None, str | None]:
    """Seed-lineage id of each row, or ``(None, reason)`` when the stored data cannot give it."""
    if kind == "composite":
        return None, LINEAGE_MISSING
    rid = np.fromiter((int(r.replica_idx) for r in rows), dtype=np.int64, count=len(rows))
    if np.unique(rid).size > 1:
        return None, LINEAGE_MISSING
    compat: dict[str, Any] = {}
    if dump_path is not None and (Path(dump_path).parent / "manifest.json").is_file():
        compat = (json.loads((Path(dump_path).parent / "manifest.json").read_text()).get("compatibility") or {})
    if not compat:
        return None, "no checkpoint manifest next to the dump: cannot confirm that walker_idx is the seed lineage"
    if int(compat.get("n_replicas") or 1) > 1 and int(compat.get("exchange_interval") or 0) > 0:
        return None, LINEAGE_MISSING
    if float(compat.get("reshuffle_prob") or 0.0) > 0.0:
        return None, "reshuffle moves (reshuffle_prob > 0) re-deal seeds between walkers; the dump does not record which"
    wid = np.fromiter((int(r.walker_idx) for r in rows), dtype=np.int64, count=len(rows))
    return wid, None


def _per_group(log_w: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Each group's log weights normalised to ``1/M`` (``M`` groups): per-walker SNIS."""
    out = np.empty_like(log_w)
    uniq = np.unique(groups)
    log_m = math.log(uniq.size)
    for g in uniq:
        m = groups == g
        out[m] = log_w[m] - logsumexp(log_w[m]) - log_m
    return out


# ------------------------------------------------------------------------------------- state tables
@dataclass
class StateTable:
    """MBAR states of a cell: the state of each row and a way to get ``u_kn`` rows."""

    state_of_sample: np.ndarray
    u_rows: Callable[[list[int], np.ndarray], np.ndarray]
    labels: list[str]
    info: dict[str, Any] = field(default_factory=dict)


def single_state_table(snis_raw: np.ndarray) -> StateTable:
    """One state whose MBAR weights are ``e^{raw}``: the recorded-bias (SNIS) reading as MBAR."""
    raw = np.where(np.isfinite(snis_raw), snis_raw, 0.0)
    return StateTable(
        state_of_sample=np.zeros(raw.shape[0], dtype=np.int64),
        u_rows=lambda states, sel: raw[sel][None, :],
        labels=["recorded bias (one state)"],
    )


def _extra_terms(rows: Sequence[Any]) -> tuple[np.ndarray, np.ndarray]:
    """Per-row ``(recorded beta V, path + multithermal term)`` exactly as the SNIS weight splits them."""
    bias = np.empty(len(rows))
    extra = np.empty(len(rows))
    for i, row in enumerate(rows):
        lpw = 0.0 if row.log_path_weight is None else float(row.log_path_weight)
        if row.frozen_total_bias_kbt is not None:
            bias[i], mt = float(row.frozen_total_bias_kbt), 0.0
        else:
            bias[i] = float(row.frozen_bias_kbt if row.frozen_bias_kbt is not None else row.explore_bias_kbt)
            mt = float(row.multithermal_bias_kbt or 0.0)
        extra[i] = lpw + mt
    return bias, extra


def _live_bank(ck: Path, cell_dir: Path | None) -> tuple[Any, str] | tuple[None, str]:
    """The live bank to copy hyperparameters from (and compare the replay with), and where it came from."""
    from tps_cofolding.evaluation.tps.bias_epochs import discover_bias_epochs
    from tps_cofolding.evaluation.tps.epoch_mbar import live_bank_from_state_pt, load_live_bank

    frozen = ck / "frozen_opes_bias.json"
    if frozen.is_file():
        return load_live_bank(frozen), "frozen_opes_bias.json"
    if cell_dir is not None:
        epochs = discover_bias_epochs(cell_dir)
        if epochs:
            return load_live_bank(epochs[-1].path), f"bias_epochs/{epochs[-1].path.name} (hyperparameters only)"
    # the same bank exported from state.pt (scripts/repro/export_opes_banks.py), for copies without state.pt
    exported = ck / "live_opes_bank.json"
    if exported.is_file():
        return load_live_bank(exported), "live_opes_bank.json"
    state = ck / "rank_000" / "state.pt"
    if state.is_file():
        logger.warning("MBAR: reading the OPES bank from %s (memory-mapped; slow on a large checkpoint)", state)
        return live_bank_from_state_pt(state), "state.pt"
    return None, "no frozen_opes_bias.json, bias_epochs/ snapshot, live_opes_bank.json or state.pt to take the bank from"


def _cache_key(journal: Path, live_source: str, n_epochs: int, extra: str) -> str:
    st = journal.stat()
    raw = json.dumps([str(journal.resolve()), st.st_size, st.st_mtime_ns, live_source, int(n_epochs), extra])
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def opes_epoch_table(
    rows: Sequence[Any],
    *,
    dump_path: Path,
    cell_dir: Path | None,
    bias_scale: np.ndarray,
    n_epochs: int = N_EPOCHS,
    cache_dir: str | Path | None = CACHE_DIR,
    log: Callable[[str], None] = logger.info,
) -> tuple[StateTable | None, str | None]:
    """Epoch states of an OPES cell from its journal replay, or ``(None, reason)`` to fall back to SNIS."""
    from tps_cofolding.evaluation.tps.epoch_mbar import (
        JournalReplay,
        build_opes_epoch_mbar,
        check_replay,
        epoch_layout,
        load_journal_records,
        replay_journal,
    )
    from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias

    ck = Path(dump_path).parent
    journal = ck / "rank_000" / "deposit_journal.jsonl"
    if not journal.is_file():
        return None, f"no deposit journal at {journal}"
    live, source = _live_bank(ck, cell_dir)
    if live is None:
        return None, source
    steps = np.fromiter((int(r.mc_step) for r in rows), dtype=np.int64, count=len(rows))
    cv = np.asarray([r.cv for r in rows], dtype=np.float64)
    uu = live.update_until
    max_step = int(steps.max()) if uu is None else min(int(steps.max()), int(uu))
    rids = {int(r.replica_idx) for r in rows}
    if rids != {0}:
        return None, f"epoch MBAR replays one shared bank; rows carry rungs {sorted(rids)[:5]}"
    t0 = time.time()
    cached = None
    cache_path = None
    if cache_dir:
        cache_path = Path(cache_dir) / f"epochs_{_cache_key(journal, source, n_epochs, str(max_step))}.json"
        if cache_path.is_file():
            cached = json.loads(cache_path.read_text())
    if cached is not None:
        starts, reps = np.asarray(cached["starts"]), np.asarray(cached["reps"])
        banks = {int(k): TorchOPESBias.from_state_dict(v) for k, v in cached["banks"].items()}
        replay = JournalReplay(
            banks=banks, final=TorchOPESBias.from_state_dict(cached["final"]), first_step=int(cached["first_step"]),
            last_step=int(cached["last_step"]), last_deposit_step=int(cached["last_deposit_step"]),
            update_until=cached["update_until"], n_records=int(cached["n_records"]), n_checked=int(cached["n_checked"]),
            max_abs_err_kbt=float(cached["max_abs_err_kbt"]), worst_step=cached["worst_step"],
        )
        log(f"    epoch banks from cache {cache_path.name}")
    else:
        records = load_journal_records(journal, max_step=max_step, replica_idx=0)
        if not records:
            return None, f"deposit journal {journal} has no rows up to round {max_step}"
        jsteps = sorted({int(r.mc_step) for r in records})
        last_dep = jsteps[-1] if uu is None else min(jsteps[-1], int(uu))
        starts, reps = epoch_layout(jsteps[0], last_dep, n_epochs, available_steps=jsteps)
        replay = replay_journal(records, live, snapshot_steps=reps.tolist())
        log(f"    replayed {replay.n_records} journal rows to round {replay.last_step} in {time.time() - t0:.0f}s "
            f"(max |dV| {replay.max_abs_err_kbt:.2e} kT)")
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps({
                "starts": starts.tolist(), "reps": reps.tolist(),
                "banks": {str(k): b.state_dict() for k, b in replay.banks.items()}, "final": replay.final.state_dict(),
                "first_step": replay.first_step, "last_step": replay.last_step,
                "last_deposit_step": replay.last_deposit_step, "update_until": replay.update_until,
                "n_records": replay.n_records, "n_checked": replay.n_checked,
                "max_abs_err_kbt": replay.max_abs_err_kbt, "worst_step": replay.worst_step,
            }))
    # verification against what the live run stored
    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(len(rows), size=min(N_LIVE_CHECK, len(rows)), replace=False))
    frozen = np.array([rows[i].frozen_bias_kbt is not None and steps[i] > replay.last_deposit_step for i in pick])
    # The CV dump records each sample's bias *after* its round's deposit (the journal: before), so the bank a
    # round r saw is the one the samples of round r - 1 were recorded with.
    snap = {}
    for r in reps.tolist():
        at = np.flatnonzero(steps == int(r) - 1)
        if at.size:
            snap[int(r)] = (cv[at], np.array([rows[i].explore_bias_kbt for i in at], dtype=np.float64))
    final_is_live = source in ("frozen_opes_bias.json", "live_opes_bank.json", "state.pt")
    report = check_replay(
        replay,
        live=live if final_is_live else None,
        live_cv=cv[pick] if final_is_live else None,
        recorded_cv=cv[pick[frozen]] if frozen.any() else None,
        recorded_kbt=np.array([rows[i].frozen_bias_kbt for i in pick[frozen]], dtype=np.float64) if frozen.any() else None,
        snapshot_samples=snap,
    )
    _, extra = _extra_terms(rows)
    table = build_opes_epoch_mbar(replay, starts=starts, reps=reps, steps=steps, cv=cv,
                                  bias_scale=bias_scale, extra_n=extra)
    return StateTable(
        state_of_sample=table.state_of_sample,
        u_rows=table.u_kn,
        labels=table.state_labels,
        info={"states": "opes_epochs", "n_epochs": int(len(starts)), "epoch_starts": [int(s) for s in starts],
              "epoch_rounds": [int(r) for r in reps], "last_deposit_round": int(replay.last_deposit_step),
              "live_bank": source, "replay_check": report, "_epoch_table": table},
    ), None


def final_bank_status(cell_dir: Path | None, steps_kept: np.ndarray) -> dict[str, Any]:
    """How much of a selection the final banks describe exactly: only samples drawn after the freeze.

    ``occupancy.json`` of the cell gives ``frozen`` and ``update_until``. Without a freeze every sample was drawn
    while the banks still moved (share 1). On OCC_13226 composite_explore (never frozen) the final-bank reading of
    rung 0 gives dF2 = 0.54 against 0.86 from its recorded bias over rounds 301..3000, and the gap closes as the
    window approaches the end (0.05 kT over the last 300 rounds).
    """
    occ: dict[str, Any] = {}
    if cell_dir is not None and (Path(cell_dir) / "occupancy.json").is_file():
        occ = json.loads((Path(cell_dir) / "occupancy.json").read_text())
    frozen = bool(occ.get("frozen"))
    uu = occ.get("update_until") if frozen else None
    steps = np.asarray(steps_kept, dtype=np.int64)
    if uu is None:
        share = 1.0 if steps.size else 0.0
    else:
        share = float(np.mean(steps <= int(uu))) if steps.size else 0.0
    return {"banks_frozen": frozen, "update_until": None if uu is None else int(uu),
            "share_kept_before_freeze": share, "occupancy_found": bool(occ)}


def composite_rung_table(
    rows: Sequence[Any],
    *,
    dump: dict[str, Any],
    dump_path: Path,
    device: str = DEVICE,
    log: Callable[[str], None] = logger.info,
) -> tuple[StateTable | None, str | None]:
    """Rung-only states with final banks (see the module notes), or ``(None, reason)``."""
    from scripts.progress_report.composite_fes import rung_reduced_potentials

    state = Path(dump_path).parent / "rank_000" / "state.pt"
    if not state.is_file():
        return None, f"no state.pt next to {dump_path}"
    ladder = {int(r["replica_idx"]): r for r in (dump.get("replica_ladder") or [])}
    rid = np.fromiter((int(r.replica_idx) for r in rows), dtype=np.int64, count=len(rows))
    n_rungs = int(rid.max()) + 1
    if sorted(ladder) != list(range(n_rungs)):
        return None, f"ladder rungs {sorted(ladder)[:5]}.. do not cover samples 0..{n_rungs - 1}"
    scale = np.array([float(ladder[k].get("bias_scale", 1.0) or 1.0) for k in range(n_rungs)])
    cv_all = np.asarray([r.cv for r in rows], dtype=np.float64)
    t0 = time.time()
    u_kn, _, _, bias_names = rung_reduced_potentials(state, list(rows), cv_all, rid, ladder, scale, device=device)
    log(f"    rung states: {n_rungs} rungs x {len(rows)} samples with the final banks of {state.parent.parent.name} "
        f"({time.time() - t0:.0f}s)")
    return StateTable(
        state_of_sample=rid,
        u_rows=lambda states, sel: u_kn[np.asarray(states, dtype=np.int64)][:, sel],
        labels=[f"rung {k} (gamma {float(ladder[k].get('gamma', 1.0)):.4g}, final bank)" for k in range(n_rungs)],
        info={"states": "composite_rungs_final_banks", "n_rungs": n_rungs, "bias_cvs": bias_names},
    ), None


# ------------------------------------------------------------------------------------- the weights
@dataclass
class CellWeights:
    """A cell's sample weights under the chosen estimator and normalisation.

    ``log_w`` has one entry per row passed in, ``-inf`` outside the selection
    (burn-in, rung cut). ``reweight_at(mask)`` gives the log weights of another
    selection (normalised as chosen; MBAR re-solved), ``bin_errors`` the
    standard errors of a binned profile.
    """

    log_w: np.ndarray
    estimator_used: str
    normalization_used: str
    walker: np.ndarray | None
    valid: np.ndarray
    info: dict[str, Any]
    _table: StateTable | None = field(default=None, repr=False)
    _snis_raw: np.ndarray | None = field(default=None, repr=False)
    _solved: dict[str, Any] = field(default_factory=dict, repr=False)

    # ------------------------------------------------------------------ weights of any selection
    def _solve(self, mask: np.ndarray):
        from tps_cofolding.evaluation.tps.epoch_mbar import solve_selected_states

        key = hashlib.sha1(np.packbits(mask).tobytes()).hexdigest()
        if key not in self._solved:
            if len(self._solved) > 4:
                self._solved.clear()
            self._solved[key] = solve_selected_states(self._table.state_of_sample, self._table.u_rows, mask)
        return self._solved[key]

    def reweight_at(self, mask: np.ndarray) -> np.ndarray:
        """Log weights of the rows in ``mask`` (in row order) under this estimator and normalisation."""
        sel = np.asarray(mask, dtype=bool) & self.valid
        if not np.array_equal(sel, np.asarray(mask, dtype=bool)):
            raise ValueError("reweight_at: mask selects rows without a finite weight (combine it with .valid)")
        if self.estimator_used == "snis":
            lw = self._snis_raw[sel]
            return _per_group(lw, self.walker[sel]) if self.normalization_used == "per_walker" else lw
        if self.normalization_used == "pooled":
            return self._solve(sel).log_weights
        groups = self.walker[sel]
        out = np.empty(int(sel.sum()))
        idx = np.flatnonzero(sel)
        uniq = np.unique(groups)
        for g in uniq:
            sub = np.zeros_like(sel)
            sub[idx[groups == g]] = True
            out[groups == g] = self._solve(sub).log_weights
        return out - math.log(uniq.size)

    # ------------------------------------------------------------------ errors
    def bin_errors(self, mask: np.ndarray, bin_index: np.ndarray, n_bins: int,
                   reference: str | int | None = "max") -> dict[str, Any]:
        """Profile ``F_b = -log p_b`` of the rows in ``mask`` with standard errors.

        ``bin_index`` has one entry per row in ``mask`` (``-1``: no bin).
        ``analytic``: the Shirts--Chodera asymptotic error of the pooled
        estimate (MBAR, or SNIS as one-state MBAR); it assumes independent
        samples. ``walker``: the between-walker (cluster) error, which counts
        every seed lineage as one independent unit and so absorbs the
        correlation along a walker's chain; needs the lineage.
        Each comes as ``se`` (of ``-log p_b``) and ``se_rel`` (of
        ``F_b - F_ref``, ``ref`` the most probable bin unless given).
        """
        from tps_cofolding.physics.mbar import mbar_binned_free_energies_from_weights

        sel = np.asarray(mask, dtype=bool)
        lw = self.reweight_at(sel)
        w = np.exp(lw - lw.max())
        bins = np.asarray(bin_index, dtype=np.int64)
        nb = int(n_bins)
        inside = (bins >= 0) & (bins < nb)
        p = np.bincount(bins[inside], weights=w[inside], minlength=nb) / w.sum()
        ref = int(np.argmax(p)) if reference == "max" else (-1 if reference is None else int(reference))
        with np.errstate(divide="ignore"):
            f = np.where(p > 0, -np.log(p), np.nan)
        out: dict[str, Any] = {"p": p, "f": f, "f_rel": f - f[ref] if ref >= 0 else np.full(nb, np.nan),
                               "reference": ref}
        if self.normalization_used == "pooled":
            if self.estimator_used == "mbar":
                res = self._solve(sel)
                a = mbar_binned_free_energies_from_weights(res.weight_matrix, res.n_k, w, bins, nb, reference=ref)
            else:  # SNIS is one-state MBAR: W_n = 1/N
                n = w.size
                a = mbar_binned_free_energies_from_weights(np.full((n, 1), 1.0 / n), np.array([float(n)]), w, bins, nb,
                                                           reference=ref)
            out["se_analytic"], out["se_rel_analytic"] = a.f_se, a.f_rel_se
        if self.walker is not None:
            out["se_walker"], out["se_rel_walker"] = walker_cluster_errors(
                w, self.walker[sel], bins, nb, ref, per_walker=self.normalization_used == "per_walker")
        return out


def walker_cluster_errors(w: np.ndarray, walker: np.ndarray, bins: np.ndarray, n_bins: int, ref: int,
                          *, per_walker: bool) -> tuple[np.ndarray, np.ndarray]:
    """Between-walker standard errors of ``-log p_b`` and of ``F_b - F_ref``.

    Walkers are the independent units. Pooled (ratio) estimate
    ``p_b = sum_r S_rb / sum_r S_r``: the cluster sandwich
    ``M/(M-1) sum_r (S_rb - p_b S_r)^2 / (sum_r S_r)^2``. Per-walker estimate
    ``p_b = mean_r q_rb`` with ``q_rb = S_rb / S_r``: ``var_r(q_rb) / M``.
    """
    nb = int(n_bins)
    uniq, g = np.unique(walker, return_inverse=True)
    m = uniq.size
    inside = (bins >= 0) & (bins < nb)
    s_rb = np.zeros((m, nb))
    np.add.at(s_rb, (g[inside], bins[inside]), w[inside])
    s_r = np.bincount(g, weights=w, minlength=m)
    nan = np.full(nb, np.nan)
    if m < 2:
        return nan, nan.copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        if per_walker:
            q = s_rb / s_r[:, None]
            p = q.mean(axis=0)
            se_abs = np.sqrt(q.var(axis=0, ddof=1) / m) / p
            se_rel = (np.sqrt(np.var(q / p - (q[:, [ref]] / p[ref] if ref >= 0 else 0.0), axis=0, ddof=1) / m)
                      if ref >= 0 else nan.copy())
        else:
            tot = s_r.sum()
            p = s_rb.sum(axis=0) / tot
            c = m / (m - 1.0)
            se_abs = np.sqrt(c * np.sum((s_rb - p * s_r[:, None]) ** 2, axis=0)) / tot / p
            se_rel = (np.sqrt(c * np.sum((s_rb / p - s_rb[:, [ref]] / p[ref]) ** 2, axis=0)) / tot
                      if ref >= 0 else nan.copy())
    se_abs = np.where(p > 0, se_abs, np.nan)
    se_rel = np.where(p > 0, se_rel, np.nan)
    if ref >= 0:
        se_rel[ref] = 0.0
    return se_abs, se_rel


def alt_weights(
    rows: Sequence[Any],
    *,
    method: str,
    dump: dict[str, Any],
    dump_path: Path | None,
    cell_dir: Path | None,
    keep: np.ndarray,
    snis_raw: np.ndarray,
    estimator: str,
    normalization: str,
    bias_scale_by_replica: dict[int, float] | None = None,
    n_epochs: int = N_EPOCHS,
    log: Callable[[str], None] = logger.info,
) -> CellWeights:
    """Weights of ``rows`` (selection ``keep``) under ``estimator`` and ``normalization``.

    ``snis_raw`` are today's per-row SNIS log weights of the same rows without
    burn-in; they define which rows are usable and are the ``snis`` weights.
    """
    check_choice(estimator, normalization)
    kind = cell_kind(method)
    raw = np.asarray(snis_raw, dtype=np.float64)
    valid = np.isfinite(raw)
    keep = np.asarray(keep, dtype=bool) & valid
    info: dict[str, Any] = {"kind": kind}
    walker = None
    norm_used = "pooled"
    lineage, reason = walker_lineage(rows, dump_path, kind)
    if lineage is not None:
        walker = lineage
    if normalization == "per_walker":
        if lineage is None:
            logger.warning("per_walker normalization unavailable for %s (%s); using pooled", method, reason)
            info["normalization_note"] = reason
        else:
            norm_used = "per_walker"
            info["n_walkers"] = int(np.unique(lineage[keep]).size)
    est_used, table = "snis", None
    if estimator == "mbar":
        if kind == "iid":
            table, why = single_state_table(raw), None
        elif kind == "opes":
            rid = np.fromiter((int(r.replica_idx) for r in rows), dtype=np.int64, count=len(rows))
            scale = np.array([float((bias_scale_by_replica or {}).get(int(k), 1.0)) for k in rid])
            table, why = opes_epoch_table(rows, dump_path=Path(dump_path), cell_dir=cell_dir, bias_scale=scale,
                                          n_epochs=n_epochs, log=log)
        else:
            table, why = composite_rung_table(rows, dump=dump, dump_path=Path(dump_path), log=log)
            if table is not None:
                steps = np.fromiter((int(r.mc_step) for r in rows), dtype=np.int64, count=len(rows))
                status = final_bank_status(cell_dir, steps[keep])
                table.info["final_banks"] = status
                if status["share_kept_before_freeze"] > 0.0:
                    logger.warning(
                        "composite MBAR for %s credits %.0f%% of the kept samples to final banks they were not drawn "
                        "under (banks frozen: %s): biased unless the banks had stopped moving",
                        method, 100.0 * status["share_kept_before_freeze"], status["banks_frozen"],
                    )
        if table is None:
            logger.warning("MBAR unavailable for %s (%s); falling back to SNIS", method, why)
            info["estimator_note"] = why
        else:
            est_used = "mbar"
            info.update({k: v for k, v in table.info.items() if not k.startswith("_")})
            info["state_labels"] = table.labels
    cw = CellWeights(log_w=np.full(raw.shape[0], -np.inf), estimator_used=est_used, normalization_used=norm_used,
                     walker=walker, valid=valid, info=info, _table=table, _snis_raw=raw)
    if keep.any():
        cw.log_w[keep] = cw.reweight_at(keep)
        if est_used == "mbar" and norm_used == "pooled":
            res = cw._solve(keep)
            info["mbar"] = {"states": [table.labels[int(k)] for k in res.states], "n_k": res.n_k.astype(int).tolist(),
                            "f_k": [round(float(v), 4) for v in res.free_energies],
                            "converged": bool(res.solution.converged), "grad": float(res.solution.gradient_norm),
                            "ess_over_n": res.ess_over_n}
    return cw

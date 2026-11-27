"""MBAR over the replicas of a composite run: every replica of the ladder as one thermodynamic state.

A composite run holds a ladder of replicas. Replica ``k`` samples paths tempered by a score scale ``gamma_k`` and
a noise scale ``c_k`` under its own OPES bias on the collective variables, scaled by ``a_k``, and its own
multithermal bias. A sample ``n`` of any replica has, in the state of replica ``k``, the reduced potential

    ``u_kn = ln W_k(n) + a_k [beta V_k(s_n) + beta V_mt,k(n)]``,

where ``W_k(n)`` is the path weight of the sample's path at ``(gamma_k, c_k)``, computed in closed form from the
four path sums stored with every sample, ``V_k`` the OPES bias of replica ``k`` at the sample's collective
variables, and ``V_mt,k`` its multithermal bias at the sample's surrogate energy ``-ln W`` evaluated at the
replica's own scales (:func:`ladder_reduced_potentials`). The weight of a sample towards the unbiased, untempered
model (``u = 0``) is the MBAR weight

    ``w_n = 1 / sum_k N_k exp(f_k - u_kn)``,

with ``N_k`` the samples kept from replica ``k`` and ``f_k`` solved self-consistently
(:func:`ladder_mbar_log_weights`). With the untempered replica alone this is self-normalised importance sampling
with that replica's bias.

**Every bias is the final one.** The biases are read from the restart state of the run as they stood at its last
checkpoint, and every kept sample is credited to them. That is exact only for samples drawn after the biases had
stopped moving. A run whose biases still moved credits its earlier samples to biases they were not drawn under,
and the estimate is biased by the drift (:func:`final_bias_status` says how much of a selection this concerns).
The landscapes of the paper therefore read a ladder from its untempered replica with the bias in force before
each draw (:func:`~tps_cofolding.analysis.weights.load_cell`); this estimator is the one behind the reweighted
curve of the paper's first figure.

Reading the biases needs the restart state ``rank_000/state.pt`` beside the CV dump.
"""
from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from tps_cofolding.analysis.cell import (
    CVDump,
    deposit_journal_path,
    newest_cv_dump,
    plane_columns,
    plane_spec,
    read_campaign,
    read_cv_dump,
)
from tps_cofolding.analysis.weights import (
    CellSamples,
    burnin_mask,
    effective_sample_size,
    pre_deposit_rows,
    snis_log_weights,
)
from tps_cofolding.tps.samples import ReplicaCVSample

__all__ = [
    "ExchangeStatistics",
    "LadderStates",
    "exchange_statistics",
    "final_bias_status",
    "ladder_mbar_log_weights",
    "ladder_reduced_potentials",
    "ladder_states",
    "load_ladder_cell",
    "prefix_ess_fraction",
    "replica_cuts",
]

logger = logging.getLogger(__name__)

#: Largest replicas of the ladder at which the estimate is tabulated when replicas are added one cut at a time.
CUTS = (0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96)
#: Samples whose bias is evaluated in one batch.
BATCH = 16384


def replica_cuts(n_replicas: int, cuts: Sequence[int] = CUTS) -> list[int]:
    """The cuts below the last replica, and the last replica."""
    last = n_replicas - 1
    return sorted({k for k in cuts if k < last} | {last})


def prefix_ess_fraction(log_weights: np.ndarray, replica: np.ndarray, n_replicas: int) -> list[float | None]:
    """Effective sample size, as a fraction of their number, of the samples of replicas ``0..K`` for every ``K``,
    for weights that do not depend on ``K`` (three significant digits; ``None`` where there is none)."""
    ok = np.isfinite(log_weights)
    w = np.exp(log_weights[ok] - log_weights[ok].max())
    r = replica[ok]
    s1 = np.bincount(r, weights=w, minlength=n_replicas).cumsum()
    s2 = np.bincount(r, weights=w * w, minlength=n_replicas).cumsum()
    n = np.bincount(r, minlength=n_replicas).cumsum()
    with np.errstate(invalid="ignore", divide="ignore"):
        out = s1 * s1 / s2 / n
    return [float(f"{v:.3g}") if np.isfinite(v) else None for v in out]


@dataclass(frozen=True)
class ExchangeStatistics:
    """The ladder of a composite run and the exchanges between its neighbouring replicas.

    Attributes
    ----------
    score_scale :
        The score scale ``gamma`` of every replica, the untempered one first.
    walkers :
        Walkers of every replica.
    tried, accepted :
        Exchanges tried and accepted between replicas ``k`` and ``k + 1``, for every ``k``.
    """

    score_scale: np.ndarray
    walkers: np.ndarray
    tried: np.ndarray
    accepted: np.ndarray

    @property
    def acceptance(self) -> np.ndarray:
        """Accepted over tried for every neighbouring pair (``nan`` where none was tried)."""
        return np.divide(self.accepted, self.tried, out=np.full_like(self.accepted, np.nan), where=self.tried > 0)


def exchange_statistics(state_pt: Path | str) -> ExchangeStatistics:
    """The ladder and the exchange counts of a composite run from its restart state.

    The state records every move of the run; an exchange carries the two replicas it swapped (stored under
    ``rung_pair``, the name the files use for a pair of replicas) and whether it was accepted.
    """
    import torch

    state = torch.load(state_pt, map_location="cpu", mmap=True, weights_only=True)
    ladder = state["replica_ladder"]
    n = len(ladder)
    tried = np.zeros(n - 1)
    accepted = np.zeros(n - 1)
    for event in state["event_stats"]:
        if event.get("move") != "exchange":
            continue
        a, b = event["rung_pair"]
        k = min(int(a), int(b))
        if 0 <= k < n - 1:
            tried[k] += 1
            accepted[k] += bool(event["accepted"])
    return ExchangeStatistics(
        score_scale=np.array([float(r.get("gamma", 1.0)) for r in ladder]),
        walkers=np.array([int(r.get("n_walkers", 1)) for r in ladder]),
        tried=tried, accepted=accepted,
    )


# ------------------------------------------------------------------------------------ the biases of the run
def _composite_biases(state_pt: Path, device: str) -> dict[int, Any]:
    """``replica -> composite bias`` as the restart state holds them."""
    import torch

    from tps_cofolding.io.checkpoint.payload import unpack_run_state_payload
    from tps_cofolding.io.checkpoint.bias_graph import attach_bias_graph_to_replicas, restore_bias_graph_checkpoint
    from tps_cofolding.enhanced.unwrap import as_composite_bias as as_composite_oneopes_bias

    payload = torch.load(state_pt, map_location="cpu", weights_only=True)
    run_state, graph = unpack_run_state_payload(payload)
    del payload
    try:
        built = restore_bias_graph_checkpoint(graph, device=device)
    except Exception:  # noqa: BLE001 - fall back to the CPU when the device cannot hold the biases
        built = restore_bias_graph_checkpoint(graph, device="cpu")
    attach_bias_graph_to_replicas(run_state.replicas, graph, built)
    out: dict[int, Any] = {}
    for slot, rep in enumerate(run_state.replicas):
        comp = as_composite_oneopes_bias(rep.explore_bias)
        if comp is None:
            continue
        replica = int(rep.group_idx) if getattr(rep, "group_idx", None) is not None else slot
        out.setdefault(replica, comp)
    return out


def _multithermal_kbt(comp: Any, u: Any) -> Any:
    """``beta V_mt(u)`` of a replica's multithermal bias for a batch of surrogate energies (zero when it has not
    been initialised)."""
    import torch

    if not comp._multithermal_ready():
        return torch.zeros_like(u)
    mt = comp.multithermal
    der = mt.der_ecv.to(dtype=torch.float64, device="cpu")
    df = mt.delta_f.to(dtype=torch.float64, device="cpu")
    kbt = float(mt.kbt)
    diff = -der[None, :] * u[:, None] + df[None, :] / kbt
    lse = torch.logsumexp(diff, dim=1)
    return -(lse - math.log(float(mt.delta_f_size)))


def ladder_reduced_potentials(
    state_pt: Path | str,
    rows: Sequence[ReplicaCVSample],
    replica_ladder: Sequence[Mapping[str, Any]],
    *,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """``u_kn`` of every sample in the state of every replica, with each replica's final bias.

    Parameters
    ----------
    state_pt :
        The restart state the biases are read from.
    rows :
        The samples, of every replica.
    replica_ladder :
        The settings of every replica as the CV dump stores them: ``replica_idx``, the score scale ``gamma``, the
        noise scale ``c`` and the factor ``bias_scale`` (each 1 where absent). The ladder must cover replicas
        ``0`` to the largest replica among the rows.

    Returns
    -------
    u_kn :
        ``(n_replicas, n)`` reduced potentials.
    own_log_path_weight, own_bias :
        For every sample, ``ln W`` and ``beta (V + V_mt)`` in the state of its own replica.
    bias_cvs :
        Names of the collective variables the OPES biases act on (the first columns of the stored ones).
    """
    import torch

    from tps_cofolding.enhanced.tempering.path_weight import joint_tempering_log_weight_from_sum_tensors

    ladder = {int(r["replica_idx"]): r for r in replica_ladder}
    n = len(rows)
    replica = np.fromiter((int(r.replica_idx) for r in rows), dtype=np.int64, count=n)
    n_replicas = int(replica.max()) + 1
    if sorted(ladder) != list(range(n_replicas)):
        raise ValueError(f"the ladder has replicas {sorted(ladder)[:5]}.. and does not cover samples of replicas "
                         f"0..{n_replicas - 1}")
    comps = _composite_biases(Path(state_pt), device)
    if sorted(comps) != list(range(n_replicas)):
        raise ValueError(f"the restart state has composite biases for replicas {sorted(comps)[:5]}.., expected "
                         f"0..{n_replicas - 1}")
    # a stored factor of zero is read as one, as a missing one is
    scale = np.array([float(ladder[k].get("bias_scale", 1.0) or 1.0) for k in range(n_replicas)])
    ndim = int(comps[0].main_ndim)
    bias_cvs = list(comps[0].cv_names)
    sums = {
        key: torch.as_tensor(np.array([getattr(r, name) or 0.0 for r in rows], dtype=np.float64))
        for key, name in (("e", "path_eps_quadratic"), ("l", "path_score_linear"), ("q", "path_score_quadratic"),
                          ("d", "path_noise_dof"))
    }
    cv = torch.as_tensor(np.asarray([r.cv for r in rows], dtype=np.float64)[:, :ndim])
    u_kn = np.empty((n_replicas, n), dtype=np.float64)
    own_log_w = np.empty(n, dtype=np.float64)
    own_bias = np.empty(n, dtype=np.float64)
    for k in range(n_replicas):
        comp = comps[k]
        gamma = torch.tensor(float(ladder[k].get("gamma", 1.0)), dtype=torch.float64)
        c = torch.tensor(float(ladder[k].get("c", 1.0)), dtype=torch.float64)
        log_w = joint_tempering_log_weight_from_sum_tensors(sums["e"], sums["l"], sums["q"], sums["d"],
                                                            score_scale=gamma, noise_scale=c)
        parts = [comp.kernel.evaluate_batch(cv[s:s + BATCH]).detach().to("cpu", torch.float64)
                 for s in range(0, n, BATCH)]
        v_kernel = torch.cat(parts) / float(comp.kbt)
        gamma_own = torch.tensor(float(comp.score_scale), dtype=torch.float64)
        c_own = torch.tensor(float(comp.noise_scale), dtype=torch.float64)
        surrogate = -joint_tempering_log_weight_from_sum_tensors(sums["e"], sums["l"], sums["q"], sums["d"],
                                                                 score_scale=gamma_own, noise_scale=c_own)
        v = (v_kernel + _multithermal_kbt(comp, surrogate)).numpy()
        u_kn[k] = log_w.numpy() + scale[k] * v
        mine = replica == k
        own_log_w[mine] = log_w.numpy()[mine]
        own_bias[mine] = v[mine]
    return u_kn, own_log_w, own_bias, bias_cvs


# ------------------------------------------------------------------------------------------- the states
@dataclass
class LadderStates:
    """The replica states of a composite run, ready for the MBAR solve.

    Attributes
    ----------
    replica :
        The replica each sample was drawn in, which is its state.
    u_kn :
        ``(n_replicas, n)`` reduced potentials of every sample in every state.
    labels :
        One label per state.
    bias_cvs :
        The collective variables the OPES biases act on.
    """

    replica: np.ndarray
    u_kn: np.ndarray
    labels: list[str]
    bias_cvs: list[str] = field(default_factory=list)

    @property
    def n_replicas(self) -> int:
        return int(self.u_kn.shape[0])

    def rows_of(self, states: Sequence[int], selection: np.ndarray) -> np.ndarray:
        """Reduced potentials of the selected samples in the given states."""
        return self.u_kn[np.asarray(states, dtype=np.int64)][:, selection]


def ladder_states(
    rows: Sequence[ReplicaCVSample],
    dump: CVDump,
    generation: Path | str,
    *,
    device: str = "cpu",
) -> LadderStates:
    """The replica states of a composite run from the rows of its CV dump and the restart state of the same
    checkpoint generation. Raises ``FileNotFoundError`` when the generation holds no restart state."""
    state = Path(generation) / "rank_000" / "state.pt"
    if not state.is_file():
        raise FileNotFoundError(f"no restart state at {state}: the biases of the replicas cannot be read")
    u_kn, _, _, bias_cvs = ladder_reduced_potentials(state, rows, dump.replica_ladder, device=device)
    ladder = {int(r["replica_idx"]): r for r in dump.replica_ladder}
    replica = np.fromiter((int(r.replica_idx) for r in rows), dtype=np.int64, count=len(rows))
    labels = [f"replica {k} (gamma {float(ladder[k].get('gamma', 1.0)):.4g}, final bias)"
              for k in range(u_kn.shape[0])]
    return LadderStates(replica=replica, u_kn=u_kn, labels=labels, bias_cvs=bias_cvs)


def ladder_mbar_log_weights(
    states: LadderStates,
    keep: np.ndarray,
    *,
    max_replica: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Normalised MBAR log-weights of the kept samples towards the unbiased model, and a summary of the solve.

    MBAR runs over the replicas the kept samples were drawn in; with ``max_replica`` only the samples of replicas
    up to it are kept. The log-weights come in row order of the selection and sum to one after exponentiation.
    """
    from tps_cofolding.reweighting.epoch_mbar import solve_selected_states

    sel = np.asarray(keep, dtype=bool)
    if max_replica is not None:
        sel = sel & (states.replica <= int(max_replica))
    res = solve_selected_states(states.replica, states.rows_of, sel)
    summary = {
        "states": [states.labels[int(k)] for k in res.states],
        "n_k": res.n_k.astype(int).tolist(),
        "f_k": [float(v) for v in res.free_energies],
        "converged": bool(res.solution.converged),
        "gradient_norm": float(res.solution.gradient_norm),
        "ess_fraction": float(res.ess_over_n),
    }
    return res.log_weights, summary


def final_bias_status(run_dir: Path | str | None, kept_rounds: np.ndarray) -> dict[str, Any]:
    """How much of a selection the final biases do not describe: the samples drawn before the biases froze.

    ``occupancy.json`` of the run folder says whether the biases are frozen and the last round whose deposit
    changed them. Without a freeze every sample was drawn while they still moved (a share of one).
    """
    occupancy: dict[str, Any] = {}
    if run_dir is not None and (Path(run_dir) / "occupancy.json").is_file():
        occupancy = json.loads((Path(run_dir) / "occupancy.json").read_text(encoding="utf-8"))
    frozen = bool(occupancy.get("frozen"))
    update_until = occupancy.get("update_until") if frozen else None
    steps = np.asarray(kept_rounds, dtype=np.int64)
    if update_until is None:
        share = 1.0 if steps.size else 0.0
    else:
        share = float(np.mean(steps <= int(update_until))) if steps.size else 0.0
    return {"biases_frozen": frozen, "update_until": None if update_until is None else int(update_until),
            "share_kept_before_freeze": share, "occupancy_found": bool(occupancy)}


def load_ladder_cell(
    run_dir: Path | str,
    campaign_yaml: Path | str | Mapping[str, Any],
    *,
    bias_timing: str = "pre",
    burnin_fraction: float | None = None,
    max_replica: int | None = None,
    finite_plane: bool = True,
    device: str = "cpu",
) -> CellSamples:
    """The kept samples of every replica of a composite run with MBAR weights over the ladder.

    Parameters
    ----------
    run_dir, campaign_yaml :
        The run folder and the campaign it was started from.
    bias_timing :
        Decides which samples carry a weight at all (those whose importance weight with the bias before the
        draw, ``pre``, or the recorded bias, ``post``, is finite). The MBAR weights use the final biases.
    burnin_fraction :
        Fraction of every replica's samples dropped (default: the campaign's).
    max_replica :
        Largest replica pooled (default: all).
    finite_plane :
        Drop, before the solve, the samples whose two plane CVs are not finite.

    Returns
    -------
    CellSamples
        With ``estimator = "ladder_mbar"``; ``info`` holds the solve and :func:`final_bias_status`.
    """
    run_dir = Path(run_dir)
    campaign = campaign_yaml if isinstance(campaign_yaml, Mapping) else read_campaign(campaign_yaml)
    spec = plane_spec(campaign)
    dump_path = newest_cv_dump(run_dir)
    if dump_path is None:
        raise FileNotFoundError(f"no CV dump under {run_dir}")
    dump = read_cv_dump(dump_path)
    rows = dump.rows
    if not rows:
        raise ValueError(f"no samples in {dump_path}")
    n = len(rows)
    step = np.fromiter((int(r.mc_step) for r in rows), dtype=np.int64, count=n)
    replica = np.fromiter((int(r.replica_idx) for r in rows), dtype=np.int64, count=n)
    walker = np.fromiter((int(r.walker_idx) for r in rows), dtype=np.int64, count=n)
    cv = np.array([r.cv for r in rows], dtype=np.float64).reshape(n, -1)
    ix, iy, name_x, name_y = plane_columns(dump.cv_names, spec)
    rows_drawn = pre_deposit_rows(rows, deposit_journal_path(dump_path))[0] if bias_timing == "pre" else rows
    raw = snis_log_weights(rows_drawn, tempering_mode=dump.tempering_mode, bias_scale=dump.bias_scale or None)
    del rows_drawn
    fraction = float(spec.burnin_fraction) if burnin_fraction is None else float(burnin_fraction)
    keep = burnin_mask(step, replica, fraction)
    if finite_plane:
        keep &= np.isfinite(cv[:, [ix, iy]]).all(axis=1)
    keep &= np.isfinite(raw)
    if max_replica is not None:
        keep &= replica <= int(max_replica)
    states = ladder_states(rows, dump, dump_path.parent, device=device)
    log_w, summary = ladder_mbar_log_weights(states, keep)
    status = final_bias_status(run_dir, step[keep])
    if status["share_kept_before_freeze"] > 0.0:
        logger.warning(
            "MBAR over the ladder of %s credits %.0f%% of the kept samples to final biases they were not drawn "
            "under (biases frozen: %s): biased unless the biases had stopped moving",
            run_dir, 100.0 * status["share_kept_before_freeze"], status["biases_frozen"],
        )
    kept = np.flatnonzero(keep)
    return CellSamples(
        cv=cv[kept], cv_names=tuple(dump.cv_names), log_weights=log_w, round=step[kept], walker=walker[kept],
        replica=replica[kept], estimator="ladder_mbar", ess=effective_sample_size(log_w), kind="composite",
        plane=(name_x, name_y), burnin_fraction=fraction, last_round=int(step.max()),
        info={"dump": str(dump_path), "n_rows": n, "mbar": summary, "final_biases": status,
              "state_labels": states.labels, "bias_cvs": states.bias_cvs},
    )

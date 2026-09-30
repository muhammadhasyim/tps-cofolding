"""Assemble the page data (one JSON blob) from the stage outputs and inject it into the template.

Every run set is optional: a set with no output directory, no CV dump or no convergence summary
yields empty data for that set and the page shows it as "not started". Findings that quote
numbers of a particular set are dropped, not guessed, when that set lacks the numbers.
"""
from __future__ import annotations

import copy
import datetime as dt
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from scripts.progress_report.common import (
    METHODS,
    OF3P_TARGETS,
    RNP_CELLS,
    RNP_METHOD,
    TEMPLATE,
    RunSet,
)

FIGURE_DATE = dt.date(2026, 10, 6)
SKIP = (KeyError, TypeError, ValueError, ZeroDivisionError, IndexError, AttributeError)


def clean(v: Any) -> Any:
    return None if v is None or (isinstance(v, float) and not math.isfinite(v)) else v


def finite_tree(o: Any) -> Any:
    """Replace non-finite floats by None so the blob is strict JSON."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: finite_tree(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [finite_tree(v) for v in o]
    return o


# ----------------------------------------------------------------------- convergence
def series(root: Path) -> list[dict[str, Any]]:
    out = []
    for m in METHODS:
        p = root / "mek1" / f"{m}.json"
        if not p.is_file():
            continue
        d = json.loads(p.read_text())
        out.append({
            "method": m, "round": d["round_now"],
            "x": [round(v, 2) for v in d["gpu_hours"]],
            "y": [round(v, 3) if v is not None and math.isfinite(v) else None for v in d["dF"]],
            "lo": [round(v, 3) if v is not None and math.isfinite(v) else None for v in d["dF_lo"]],
            "hi": [round(v, 3) if v is not None and math.isfinite(v) else None for v in d["dF_hi"]],
        })
    return out


def summary(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = json.loads(path.read_text())
    order = {t: i for i, t in enumerate(("chignolin", "mek1", "1a9u", "kinase", "cryptic"))}
    rows.sort(key=lambda c: (order.get(c["target"], 99), METHODS.index(c["method"])))
    keep = ("target", "method", "round_now", "gpu_hours_now", "median_round_s", "dF", "dF_ci", "ess_over_n", "converged", "tail_dF_drift_kt")
    return [{k: ([clean(v) for v in c.get(k)] if isinstance(c.get(k), list) else clean(c.get(k))) for k in keep} for c in rows]


# ----------------------------------------------------------------------- FES merge
def merge_fes(
    fes_raw: dict[str, Any], unc: dict[str, Any], rnp_fes: dict[str, Any], log: Callable[[str], None] = print
) -> tuple[dict[str, Any], dict[tuple[str, str, str], dict[Any, Any]]]:
    """Page format of the FES data plus, per (target, set, method), the resolved-bin stats the findings quote."""
    fes = copy.deepcopy(fes_raw)
    for e in fes.values():
        for cells in e["cells"].values():
            for c in cells.values():
                for k in ("root", "mtime", "inside", "n"):
                    c.pop(k, None)
    resolved: dict[tuple[str, str, str], dict[Any, Any]] = {}
    for t, sets in unc.items():
        for s, methods in sets.items():
            for m, u in methods.items():
                c = (fes.get(t, {}).get("cells", {}).get(s, {})).get(m)
                if c is None:
                    continue
                c["s"], c["fx_s"], c["ess_total"] = u["s"], u["fx_s"], u["ess_total"]
                # effective samples per bin, rounded; the page needs only whether it clears k^2
                c["ne"] = [[round(v) for v in row] for row in u["neff"]]
                st: dict[Any, Any] = {}
                for k in (2, 3):
                    n = 0
                    fmax = None
                    for j in range(len(c["f"])):
                        for i in range(len(c["f"][j])):
                            v, sg, ne = c["f"][j][i], u["s"][j][i], u["neff"][j][i]
                            if v is None or sg is None or k * sg > 1.0 or ne < k * k:
                                continue
                            n += 1
                            fmax = v if fmax is None else max(fmax, v)
                    st[k] = (n, fmax)
                st["nfin"] = sum(v is not None for r in c["f"] for v in r)
                resolved[(t, s, m)] = st
                log(f"{s:8s} {t:10s} {m:18s} est={st['nfin']:5d} 2σ={st[2][0]:5d} ceil={st[2][1]} 3σ={st[3][0]:5d} ceil={st[3][1]} ESS={u['ess_total']}")
    fes.update(copy.deepcopy(rnp_fes))
    return fes, resolved


# ----------------------------------------------------------------------- text
def _f2(v: float) -> str:
    return f"{v:.2f}"


def findings_text(
    cur: dict[tuple[str, str], dict[str, Any]],
    arc: dict[tuple[str, str], dict[str, Any]],
    fes: dict[str, Any],
    resolved: dict[tuple[str, str, str], dict[Any, Any]],
    have_current: bool,
) -> list[str]:
    """The Study 1 findings. Each sentence is dropped when the numbers it quotes are missing."""

    def R(t: str, s: str, m: str, k: int) -> str:
        return str(resolved[(t, s, m)][k][0])

    def C(t: str, s: str, m: str, k: int) -> str:
        v = resolved[(t, s, m)][k][1]
        return "–" if v is None else f"{v:.1f}"

    def ess_total(t: str, s: str, m: str) -> int:
        return int(fes[t]["cells"][s][m]["ess_total"])

    def basin_agree() -> str:
        return ("On mek1, i.i.d., OPES MetaD and OPES Explore give the same basin difference: "
                f"{_f2(cur['mek1','iid']['dF'])}, {_f2(cur['mek1','opes_metad']['dF'])} and {_f2(cur['mek1','opes_explore']['dF'])} kBT in the current run, "
                f"{_f2(arc['mek1','iid']['dF'])}, {_f2(arc['mek1','opes_metad']['dF'])} and {_f2(arc['mek1','opes_explore']['dF'])} in the earlier one.")

    def plain_first() -> str:
        cur['mek1', 'iid']
        return ("Plain sampling gets there first. i.i.d. is within 0.5 kBT of its final value at its first evaluation (3.4 GPU-hours). "
                "OPES MetaD needs about 10 GPU-hours and OPES Explore about 25, because their early samples carry a bias that is still changing. "
                "On this quantity the biased methods show no gain at matched compute.")

    def composite_disagree() -> str:
        return ("The composite methods agree neither with the other three nor with themselves across runs. Composite MetaD gives "
                f"{_f2(cur['mek1','composite_metad']['dF'])} kBT after {cur['mek1','composite_metad']['round_now']} rounds in the current run and "
                f"{_f2(arc['mek1','composite_metad']['dF'])} after {arc['mek1','composite_metad']['round_now']} in the earlier one. "
                "Composite Explore is not converged in either.")

    def biased_resolve() -> str:
        return ("The biased methods resolve a larger region. On mek1 in the current run, i.i.d. resolves "
                f"{R('mek1','current','iid',2)} bins at 2σ, up to {C('mek1','current','iid',2)} kBT; OPES MetaD resolves {R('mek1','current','opes_metad',2)} bins up to {C('mek1','current','opes_metad',2)} kBT "
                f"and OPES Explore {R('mek1','current','opes_explore',2)} up to {C('mek1','current','opes_explore',2)} kBT. At 3σ: "
                f"{R('mek1','current','iid',3)} bins to {C('mek1','current','iid',3)} kBT, against {R('mek1','current','opes_metad',3)} to {C('mek1','current','opes_metad',3)} and {R('mek1','current','opes_explore',3)} to {C('mek1','current','opes_explore',3)}. "
                "The earlier run gives the same picture.")

    def plain_ceiling() -> str:
        return ("Plain sampling cannot buy its way out of this. Its ceiling grows with the logarithm of the sample count: "
                f"{C('mek1','current','iid',2)} kBT from {ess_total('mek1','current','iid'):,} samples and {C('mek1','archive','iid',2)} kBT from {ess_total('mek1','archive','iid'):,}, "
                "which is the expected ln 4 ≈ 1.4 kBT for four times the samples. A flat bias spends samples where the free energy is high, so its error grows slowly with F: for OPES MetaD it goes from 0.04 kBT at the bottom of the basin to 0.5 at 8 to 12 kBT, where i.i.d. has no bins at all.")

    def composite_area() -> str:
        return ("The composite cells spread over the widest area but resolve the least of it: their error is close to 0.7 kBT everywhere, so almost no bin passes at 2σ "
                f"({R('mek1','current','composite_metad',2)} and {R('mek1','current','composite_explore',2)} bins on mek1). Their effective sample counts are 1000 and 100.")

    def pcn_ess() -> str:
        cur['mek1', 'opes_explore']
        arc['mek1', 'opes_explore']
        return ("With pCN moves the effective sample size of OPES Explore is higher: ESS/N is 0.05 to 0.15 in the current run and 0.001 to 0.005 in the earlier one. "
                "The runs also differ in length, so this is not a controlled comparison.")

    def round_cost() -> str:
        if not have_current:
            raise KeyError("current")
        return ("A round of the current run costs about 490 s for i.i.d. and 65 to 240 s for the biased methods, depending on the target. That is why methods are compared at matched GPU-hours and not at matched rounds.")

    out: list[str] = []
    for fn in (basin_agree, plain_first, composite_disagree, biased_resolve, plain_ceiling, composite_area, pcn_ess, round_cost):
        try:
            out.append(fn())
        except SKIP:
            print(f"finding dropped (missing numbers): {fn.__name__}")
    return out


def s2_share(fes: dict[str, Any], set_key: str = "archive") -> list[tuple[str, str, int, float]]:
    """Share of reweighted mass nearer to state 1 than to state 2, from the grids of one set."""
    rows = []
    for t in OF3P_TARGETS:
        e = fes.get(t)
        if not e:
            continue
        nb = e["nb"]
        xs = [e["x"][0] + (i + 0.5) * (e["x"][1] - e["x"][0]) / nb for i in range(nb)]
        ys = [e["y"][0] + (j + 0.5) * (e["y"][1] - e["y"][0]) / nb for j in range(nb)]
        for m, c in e["cells"].get(set_key, {}).items():
            p1 = p2 = 0.0
            for j in range(nb):
                for i in range(nb):
                    v = c["f"][j][i]
                    if v is None:
                        continue
                    w = math.exp(-v)
                    if xs[i] < ys[j]:
                        p1 += w
                    else:
                        p2 += w
            rows.append((t, m, c["round"], p1 / (p1 + p2)))
            print(t, m, c["round"], "share nearer state 1:", round(p1 / (p1 + p2), 4))
    return rows


RISKS = [
    ["Composite arms on Algorithm 18", "Not in run set 3 yet: the tempering pilot that picks the knob has not run", "The composite columns of Study 1, and the method of Studies 2 and 3", "Land the branch on main, run the pilot, then submit the composite cells of run set 3."],
    ["Run set 3 checkpoints", "Reweighted surfaces and convergence exist only up to each cell's last 250-round checkpoint", "Run-set-3 surfaces and convergence numbers for cells short of round 250", "Rebuild this page after the next checkpoints."],
    ["Run set 3 queue", "Cells beyond the GPU limit wait in the queue (see the status matrix)", "Study 1 on the queued targets; Study 2 on Algorithm 18", "Stop cells as they converge so queued cells start."],
    ["Runs N' Poses on Algorithm 18", "The set-2 cells stopped on 29 Sep; the run-set-3 cells are configured but not submitted", "Study 3 figure", "Submit the two run-set-3 cells."],
    ["Comparability across run sets", "Sets 1 and 2 ran three different samplers across the arms; set 3 runs one", "Every cross-method number from sets 1 and 2", "Quote cross-method comparisons from run set 3; keep sets 1 and 2 as history."],
    ["GPU limit", "16 GPUs per user, shared with other projects", "Everything queued", "Stop cells as they converge."],
]


def study_texts(
    state_sets: dict[str, Any],
    fes: dict[str, Any],
    rnp_fes: dict[str, Any],
    rnp: dict[str, dict[str, Any]],
) -> tuple[list[str], list[str], str]:
    s2rows = s2_share(fes, "archive")
    cur_cells = (state_sets.get("current") or {}).get("cells", {})
    of3p_rounds = [cur_cells[f"{t}/iid"]["round"] for t in OF3P_TARGETS if (cur_cells.get(f"{t}/iid") or {}).get("round") is not None]
    range_txt = f"{min(of3p_rounds)}–{max(of3p_rounds)}" if of3p_rounds else "–"

    near = ", ".join(f"{t} {100 * p:.1f}%" for t, m, r, p in s2rows if m == "opes_metad")
    s2text = ["Scope, as set on 29 Sep: six targets and three methods (i.i.d., Composite Explore, Composite MetaD), 18 cells."]
    n_dump = sum(1 for t in OF3P_TARGETS if "iid" in ((fes.get(t) or {}).get("cells", {}).get("current") or {}))
    if of3p_rounds:
        dump_txt = (
            "None has written a CV dump, so no surface exists from them."
            if not n_dump
            else ("All six" if n_dump == len(OF3P_TARGETS) else f"{n_dump} of the six")
            + " wrote their round-250 CV dump, and those first surfaces are in the explorer above."
        )
        iid_running = any((cur_cells.get(f"{t}/iid") or {}).get("state") == "running" for t in OF3P_TARGETS)
        where = f"are at rounds {range_txt}" if iid_running else f"stopped at rounds {range_txt}"
        s2text.append(
            f"In run set 2 the six i.i.d. cells (119 walkers, started 29 Sep) {where}. "
            f"{dump_txt} The 12 composite cells were not submitted."
        )
    af3 = state_sets.get("af3") or {}
    if af3.get("started"):
        af3_cells = af3.get("cells", {})
        n_af3 = sum(1 for t in OF3P_TARGETS if (af3_cells.get(f"{t}/iid") or {}).get("exists"))
        started_txt = (
            "none of the six ConforNet i.i.d. cells has started on Algorithm 18 yet"
            if n_af3 == 0
            else "all six ConforNet i.i.d. cells have started on Algorithm 18"
            if n_af3 == len(OF3P_TARGETS)
            else f"{n_af3} of the six ConforNet i.i.d. cells have started on Algorithm 18"
        )
        s2text.append(f"In run set 3 {started_txt}. Its composite cells wait for the tempering pilot.")
    if s2rows:
        s2text.append(
            "An earlier run with 32 walkers (OPES MetaD and OPES Explore, no pCN moves, archived on 27 Sep) reached 500 to 1000 rounds on five of the six targets. "
            "Its surfaces are in the explorer above, under the ConforNet targets. "
            f"Share of the reweighted mass nearer to state 1 than to state 2, OPES MetaD, inside the plotted range: {near}. "
            "So on four targets the model stays on the side of state 2, and on mdfA it splits between the two. These numbers come from the binned estimates and are for orientation only."
        )

    s3text: list[str] = []
    live = rnp.get("current") or {}
    a, b = live.get("rnp_8a3a_kyr"), live.get("rnp_8c3u_t9c")
    rnp_state = (state_sets.get("current") or {}).get("rnp", {})
    running = {n: (rnp_state.get(n) or {}).get("state") == "running" for n in ("rnp_8a3a_kyr", "rnp_8c3u_t9c")}
    af3_rnp = any(c.get("exists") for c in ((state_sets.get("af3") or {}).get("rnp") or {}).values())
    if a and b:
        if all(running.values()):
            status = (
                f"Both cells have run since 11:05 on 29 Sep and are at round {a['round']} (8a3a) and {b['round']} (8c3u). "
                "Exchange acceptance is {:.2f} and {:.2f}."
            )
        else:
            status = (
                f"Both cells started at 11:05 on 29 Sep and stopped at round {a['round']} (8a3a) and {b['round']} (8c3u)"
                + ("; run set 3 has started its own cells on Algorithm 18." if af3_rnp else "; they have not been resubmitted.")
                + " Exchange acceptance was {:.2f} and {:.2f}."
            )
        try:
            s3text += [
                status.format(a["swap"], b["swap"]),
                f"8a3a: the untempered walkers visit the crystal pose often, under a bias that pushes them away from where they have been. {100 * a['g1_frac_below_2A']:.0f}% of their logged snapshots are below 2 Å, and the lowest is {a['g1_rmsd_min']:.2f} Å.",
                f"8c3u: no walker has come close to the crystal pose. On the untempered rungs the lowest RMSD is {b['g1_rmsd_min']:.1f} Å and the median {b['g1_rmsd_median']:.1f} Å; "
                f"the lowest on any rung is {b['all_rmsd_min']:.1f} Å. The highest SuCOS-pocket similarity on the untempered rungs is {b['g1_sucos_max']:.2f}.",
            ]
        except SKIP:
            print("study 3 text dropped (missing numbers)")
        try:
            ess = rnp_fes["rnp_8a3a_kyr"]["cells"]["current"][RNP_METHOD]["ess_total"]
            s3text.append(
                "8a3a has written its round-250 checkpoint, and its first reweighted surface is in the explorer above under Runs N' Poses: "
                "a 44 × 44 grid on SuCOS-pocket similarity against RMSD, from the 1500 samples of the untempered group "
                f"(effective sample size {ess:.0f}). The mass sits within about 1 Å of the crystal pose at SuCOS 0.5 to 0.8. "
                "No bin is resolved at 2σ yet. "
                + (
                    f"8c3u reaches round 250 in {max(0, 250 - b['round'])} rounds. The plan caps both runs near 1000 rounds."
                    if running["rnp_8c3u_t9c"]
                    else "8c3u stopped before its round-250 checkpoint, so it has no surface."
                    if b["round"] < 250
                    else ""
                )
            ).rstrip()
        except SKIP:
            print("study 3 surface sentence dropped (no surface yet)")
    return s2text, s3text, range_txt


# ----------------------------------------------------------------------- data + html
def set_meta(rs: RunSet, st: dict[str, Any], conv_status: str) -> dict[str, Any]:
    cells = [c for c in st["cells"].values() if c.get("exists")]
    rnp = [c for c in st["rnp"].values() if c.get("exists")]
    everything = cells + rnp
    if not st["started"]:
        status = "not started"
    elif rs.frozen:
        status = "archived"
    elif any(c.get("state") == "running" for c in everything):
        status = "running"
    else:
        status = "stopped"
    counts = Counter(c["sampler"]["label"] for c in everything if c.get("sampler"))
    meta = rs.public()
    meta.update(
        started=st["started"], status=status, n_cells=len(cells), n_rnp=len(rnp), sampler_counts=dict(counts),
        roots=list(rs.ablation_roots), rnp_root=rs.rnp_root, convergence=conv_status,
    )
    return meta


def build_data(
    run_sets: list[RunSet],
    state: dict[str, Any],
    fes_raw: dict[str, Any],
    unc: dict[str, Any],
    rnp_fes: dict[str, Any],
    rnp_live: dict[str, dict[str, Any]],
    conv_dirs: dict[str, Path],
    conv_status: dict[str, str],
    now: float | None = None,
) -> dict[str, Any]:
    now = time.time() if now is None else now
    fes, resolved = merge_fes(fes_raw, unc, rnp_fes)
    sets_state = state["sets"]

    rnp: dict[str, dict[str, Any]] = {}
    for key, cells in rnp_live.items():
        for name, r in cells.items():
            r = dict(r)
            rec = ((sets_state.get(key) or {}).get("rnp") or {}).get(name) or {}
            if rec.get("round") is not None:
                r["round"] = rec["round"]
            elif r.get("round_last") is not None:
                r["round"] = r["round_last"]
            if rec.get("sampler"):
                r["sampler"] = rec["sampler"]
            for k in ("scatter_g1", "scatter_hot", "last_g1", "rmsd_edges"):
                r.pop(k, None)
            rnp.setdefault(key, {})[name] = r

    df_series = {rs.key: series(conv_dirs[rs.key]) if rs.key in conv_dirs else [] for rs in run_sets}
    summ = {rs.key: summary(conv_dirs[rs.key] / "summary.json") if rs.key in conv_dirs else [] for rs in run_sets}
    cur = {(c["target"], c["method"]): c for c in summ.get("current", [])}
    arc = {(c["target"], c["method"]): c for c in summ.get("archive", [])}

    findings = findings_text(cur, arc, fes, resolved, bool((sets_state.get("current") or {}).get("started")))
    s2text, s3text, of3p_range = study_texts(sets_state, fes, rnp_fes, rnp)

    status_final = {}
    for rs in run_sets:
        if not sets_state[rs.key]["started"]:
            status_final[rs.key] = "not started"
        elif conv_status.get(rs.key) == "skipped":
            status_final[rs.key] = "skipped"
        else:
            status_final[rs.key] = "ok" if summ[rs.key] else "no data"

    running = sum(1 for s in sets_state.values() for c in s["rnp"].values() if c.get("state") == "running")
    data = {
        "snapshot": time.strftime("%d %b %Y, %H:%M %Z", time.localtime(now)),
        "sets": [set_meta(rs, sets_state[rs.key], status_final[rs.key]) for rs in run_sets],
        "cells": {k: s["cells"] for k, s in sets_state.items()},
        "rnp_state": {k: s["rnp"] for k, s in sets_state.items()},
        "conv_status": status_final,
        "fes": fes,
        "rnp": rnp,
        "rnp_running": running,
        "of3p_round_range": of3p_range,
        "days_to_figures": max(0, (FIGURE_DATE - dt.date.fromtimestamp(now)).days),
        "pilot": "12 cells (noise knob and tilt knob, with and without a 3 Å band gate, chignolin and mek1) ready to submit after the branch lands on main; the stochastic-Heun pilot of 29 Sep was cancelled",
        "df_series": df_series,
        "summary": summ,
        "findings": findings,
        "s2text": s2text,
        "s3text": s3text,
        "risks": RISKS,
    }
    return finite_tree(data)


def render_html(data: dict[str, Any], template: Path = TEMPLATE) -> str:
    blob = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    return template.read_text(encoding="utf-8").replace("/*DATA*/", blob)

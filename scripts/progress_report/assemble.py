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
    fes: dict[str, Any],
    resolved: dict[tuple[str, str, str], dict[Any, Any]],
    focus: str,
) -> list[str]:
    """The Study 1 findings of the run set ``focus``. Each sentence is dropped when the numbers it quotes are missing."""

    def R(t: str, m: str, k: int) -> str:
        return str(resolved[(t, focus, m)][k][0])

    def C(t: str, m: str, k: int) -> str:
        v = resolved[(t, focus, m)][k][1]
        return "–" if v is None else f"{v:.1f}"

    def ess_total(t: str, m: str) -> int:
        return int(fes[t]["cells"][focus][m]["ess_total"])

    def basin_agree() -> str:
        return ("On mek1, the basin difference reads "
                f"{_f2(cur['mek1','iid']['dF'])} kBT from i.i.d., {_f2(cur['mek1','opes_metad']['dF'])} from OPES MetaD and "
                f"{_f2(cur['mek1','opes_explore']['dF'])} from OPES Explore.")

    def composite_basin() -> str:
        return ("The composite cells read "
                f"{_f2(cur['mek1','composite_metad']['dF'])} kBT (Composite MetaD, round {cur['mek1','composite_metad']['round_now']}) and "
                f"{_f2(cur['mek1','composite_explore']['dF'])} kBT (Composite Explore, round {cur['mek1','composite_explore']['round_now']}) for the same difference.")

    def biased_resolve() -> str:
        return ("How far up each method resolves the mek1 surface: i.i.d. resolves "
                f"{R('mek1','iid',2)} bins at 2σ, up to {C('mek1','iid',2)} kBT; OPES MetaD {R('mek1','opes_metad',2)} bins up to {C('mek1','opes_metad',2)} kBT; "
                f"OPES Explore {R('mek1','opes_explore',2)} up to {C('mek1','opes_explore',2)} kBT. At 3σ: "
                f"{R('mek1','iid',3)} bins to {C('mek1','iid',3)} kBT, {R('mek1','opes_metad',3)} to {C('mek1','opes_metad',3)} and {R('mek1','opes_explore',3)} to {C('mek1','opes_explore',3)}.")

    def composite_area() -> str:
        return ("On mek1 the composite cells resolve "
                f"{R('mek1','composite_metad',2)} (MetaD) and {R('mek1','composite_explore',2)} (Explore) bins at 2σ, from effective sample sizes of "
                f"{ess_total('mek1','composite_metad'):,} and {ess_total('mek1','composite_explore'):,}.")

    def sample_sizes() -> str:
        return ("Effective sample sizes behind the mek1 surfaces: "
                f"{ess_total('mek1','iid'):,} (i.i.d.), {ess_total('mek1','opes_metad'):,} (OPES MetaD) and {ess_total('mek1','opes_explore'):,} (OPES Explore).")

    out: list[str] = []
    for fn in (basin_agree, composite_basin, biased_resolve, composite_area, sample_sizes):
        try:
            out.append(fn())
        except SKIP:
            print(f"finding dropped (missing numbers): {fn.__name__}")
    return out


def s2_share(fes: dict[str, Any], set_key: str) -> list[tuple[str, str, int, float]]:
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
    ["Queue", "Cells beyond the GPU limit wait in the queue (see the status matrix)", "Every study", "Stop cells as they converge so queued cells start."],
    ["Checkpoints", "A reweighted surface exists only up to a cell's last 250-round checkpoint", "Cells short of round 250, which includes every restarted cell", "Rebuild this page after the next checkpoints."],
    ["Restarted cells", "The 1a9u column and the Explore cells of mek1, kinase and cryptic restarted from round 0 on 3 Oct at a 40 kBT OPES barrier", "Their entries in Study 1", "None; they need rounds."],
    ["Runs N' Poses", "Both cells were resubmitted on 3 Oct after a campaign-file fix and have no surface yet", "Study 3 figure", "Check the swap acceptance over their first rounds."],
    ["ConforNet i.i.d. reference", "The six i.i.d. cells were first submitted on 3 Oct, after the composite cells", "The unbiased reference of Study 2", "None; they need rounds."],
    ["GPU limit", "16 GPUs per user, shared with other projects", "Everything queued", "Stop cells as they converge."],
]


def study_texts(
    state_sets: dict[str, Any],
    fes: dict[str, Any],
    rnp_fes: dict[str, Any],
    rnp: dict[str, dict[str, Any]],
    focus: str,
) -> tuple[list[str], list[str], str]:
    """Study 2 and Study 3 paragraphs for the run set ``focus``, and the round range of its ConforNet i.i.d. cells."""
    st = state_sets.get(focus) or {}
    cells = st.get("cells", {})
    of3p_rounds = [cells[f"{t}/iid"]["round"] for t in OF3P_TARGETS if (cells.get(f"{t}/iid") or {}).get("round") is not None]
    range_txt = f"{min(of3p_rounds)}–{max(of3p_rounds)}" if of3p_rounds else "–"

    s2text = ["Scope: six targets and three methods (i.i.d., Composite Explore, Composite MetaD), 18 cells."]
    n_iid = sum(1 for t in OF3P_TARGETS if (cells.get(f"{t}/iid") or {}).get("exists"))
    n_comp = sum(
        1 for t in OF3P_TARGETS for m in ("composite_metad", "composite_explore") if (cells.get(f"{t}/{m}") or {}).get("exists")
    )
    n_dump = sum(1 for t in OF3P_TARGETS if "iid" in ((fes.get(t) or {}).get("cells", {}).get(focus) or {}))
    iid_txt = (
        "None of the six ConforNet i.i.d. cells has written output yet"
        if n_iid == 0
        else f"{'All six' if n_iid == len(OF3P_TARGETS) else f'{n_iid} of the six'} ConforNet i.i.d. cells have output, at rounds {range_txt}"
    )
    dump_txt = "" if not n_dump else f" {n_dump} of them have a round-250 CV dump and a first surface in the explorer above."
    s2text.append(f"{iid_txt}.{dump_txt} {n_comp} of the 12 composite cells have output.")
    s2rows = s2_share(fes, focus)
    near = ", ".join(f"{t} {100 * p:.1f}%" for t, m, r, p in s2rows if m == "iid")
    if near:
        s2text.append(
            f"Share of the reweighted mass nearer to state 1 than to state 2, i.i.d., inside the plotted range: {near}. "
            "These numbers come from the binned estimates and are for orientation only."
        )

    s3text: list[str] = []
    live = rnp.get(focus) or {}
    a, b = live.get("rnp_8a3a_kyr"), live.get("rnp_8c3u_t9c")
    rnp_state = st.get("rnp", {})
    if a and b:
        try:
            s3text += [
                f"8a3a is at round {a['round']} and 8c3u at round {b['round']}. Exchange acceptance is {a['swap']:.2f} and {b['swap']:.2f}.",
                f"8a3a: {100 * a['g1_frac_below_2A']:.0f}% of the logged snapshots of the untempered walkers are below 2 Å from the crystal pose, and the lowest is {a['g1_rmsd_min']:.2f} Å.",
                f"8c3u: on the untempered rungs the lowest RMSD is {b['g1_rmsd_min']:.1f} Å and the median {b['g1_rmsd_median']:.1f} Å; "
                f"the lowest on any rung is {b['all_rmsd_min']:.1f} Å. The highest SuCOS-pocket similarity on the untempered rungs is {b['g1_sucos_max']:.2f}.",
            ]
        except SKIP:
            print("study 3 text dropped (missing numbers)")
    else:
        states = {n: (rnp_state.get(n) or {}).get("state", "none") for n in ("rnp_8a3a_kyr", "rnp_8c3u_t9c")}
        words = {"queue": "queued", "requeue": "stopped and requeued", "none": "not started", "running": "running", "early": "in its first rounds", "stopped": "stopped"}
        s3text.append(
            f"8a3a is {words.get(states['rnp_8a3a_kyr'], states['rnp_8a3a_kyr'])} and 8c3u is "
            f"{words.get(states['rnp_8c3u_t9c'], states['rnp_8c3u_t9c'])}; neither has a log to report from yet."
        )
    for name, short in (("rnp_8a3a_kyr", "8a3a"), ("rnp_8c3u_t9c", "8c3u")):
        try:
            ess = rnp_fes[name]["cells"][focus][RNP_METHOD]["ess_total"]
            s3text.append(
                f"{short} has a reweighted surface in the explorer above under Runs N' Poses, on SuCOS-pocket similarity against RMSD, "
                f"from the untempered group (effective sample size {ess:.0f})."
            )
        except SKIP:
            print(f"study 3 surface sentence dropped for {short} (no surface yet)")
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
    # The set the page's text describes: the first one that has output (the template's FOCUS).
    focus = next((rs.key for rs in run_sets if sets_state[rs.key]["started"]), run_sets[0].key if run_sets else "af3")
    cur = {(c["target"], c["method"]): c for c in summ.get(focus, [])}

    findings = findings_text(cur, fes, resolved, focus)
    s2text, s3text, of3p_range = study_texts(sets_state, fes, rnp_fes, rnp, focus)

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
        "pilot": "a mean tilt along the prefix velocity, no gate, hottest rung at shift −0.2 (12 pilot cells on chignolin and mek1; the noise knob cost as many rungs and followed the harmonic law less closely)",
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

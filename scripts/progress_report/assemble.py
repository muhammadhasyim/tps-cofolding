"""Assemble the page data (one JSON blob) from the stage outputs and inject it into the template.

Every run set is optional: a set with no output directory, no CV dump or no convergence summary
yields empty data for that set and the page shows it as "not started". Findings that quote
numbers of a particular set are dropped, not guessed, when that set lacks the numbers.
"""
from __future__ import annotations

import base64
import copy
import datetime as dt
import json
import math
import time
import zlib
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import numpy as np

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
                if u.get("full") and c.get("full"):
                    uf, cf = u["full"], c["full"]
                    cf["s"], cf["fx_s"] = uf["s"], uf["fx_s"]
                    cf["ne"] = [[round(v) for v in row] for row in uf["neff"]]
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


METHOD_LABEL = {
    "iid": "i.i.d.",
    "opes_metad": "OPES MetaD",
    "opes_explore": "OPES Explore",
    "composite_metad": "Composite MetaD",
    "composite_explore": "Composite Explore",
}


def findings_text(
    cur: dict[tuple[str, str], dict[str, Any]],
    fes: dict[str, Any],
    resolved: dict[tuple[str, str, str], dict[Any, Any]],
    focus: str,
) -> list[str]:
    """The Study 1 findings of the run set ``focus`` on mek1.

    Each sentence lists the methods that have the number it quotes and is
    dropped when fewer than two (one for the composite sentence) have it.
    """
    target = "mek1"

    def have(fn: Callable[[str], str]) -> list[str]:
        parts = []
        for m in METHOD_LABEL:
            try:
                parts.append(fn(m))
            except SKIP:
                continue
        return parts

    def basin(m: str) -> str:
        c = cur[target, m]
        if c["dF"] is None:
            raise KeyError(m)
        tail = f", round {c['round_now']}" if m.startswith("composite") else ""
        return f"{_f2(c['dF'])} kBT ({METHOD_LABEL[m]}{tail})"

    def bins(k: int) -> Callable[[str], str]:
        def one(m: str) -> str:
            n, ceil = resolved[(target, focus, m)][k]
            if ceil is None:
                raise KeyError(m)
            return f"{n} bins up to {ceil:.1f} kBT ({METHOD_LABEL[m]})"

        return one

    def ess(m: str) -> str:
        return f"{int(fes[target]['cells'][focus][m]['ess_total']):,} ({METHOD_LABEL[m]})"

    out: list[str] = []
    for lead, parts, tail in (
        ("On mek1 the basin difference reads ", have(basin), "."),
        ("Resolved at 2σ on mek1: ", have(bins(2)), "."),
        ("Resolved at 3σ: ", have(bins(3)), "."),
        ("Effective sample sizes behind these surfaces: ", have(ess), "."),
    ):
        if len(parts) >= 2:
            out.append(lead + ", ".join(parts) + tail)
        else:
            print(f"finding dropped (fewer than two methods have numbers): {lead.strip()}")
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
    if not st.get("rnp"):  # the set has no Runs N' Poses cells (no rnp_root): Study 3 is not written
        return s2text, s3text, range_txt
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
    cj = rnp_state.get("rnp_8cjg_uv3") or {}
    if cj.get("exists"):
        rnd = cj.get("round")
        s3text.append(
            "8cjg / UV3 is 7-bromotryptophan in a flavoprotein, released on 14 Jun 2023, after the Boltz-2 cutoff. Its Runs N' Poses similarity to the "
            "training set is 0, no training system has a similar ligand, and Boltz-2's top-ranked pose is correct (ligand RMSD 1.09 Å, LDDT-PLI 0.81). "
            "It runs Composite MetaD with 148 walkers on a 137-rung tilt ladder (1.3 nat per rung to shift -0.2; "
            "the 1 nat recipe would need 157 rungs, more than there are walkers), "
            + (f"at round {rnd}." if rnd is not None else "started.")
        )
        s3text.append(
            "8cjg biases the paper's headline score, pocket coverage times shape-aligned SuCOS, computed exactly on each walker's ligand, against RMSD. "
            "Its reference set is four FAD and NADP systems: on the crystal pose the shape-aligned SuCOS to them is 0.41 to 0.42 and the pocket coverage "
            "0 (FAD) or 0.18 (NADP), so the crystal pose itself scores 0.08 on this axis (Runs N' Poses, with its own pocket alignment: 0). "
            "Walkers near the crystal pose score 0.09 to 0.14, mostly because their 6 Å pocket aligns a few more residues to the NADP pocket."
        )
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


def lambda_plan() -> dict[str, Any]:
    """Cells planned for Lambda (lambda/manifest.json + plan.json, written by scripts/lambda/); empty if absent."""
    root = Path(__file__).resolve().parents[2] / "lambda"
    try:
        manifest = json.loads((root / "manifest.json").read_text())["cells"]
        plan = json.loads((root / "plan.json").read_text())
    except (OSError, ValueError, KeyError):
        return {}
    placed = {c["id"]: (h["label"], c["gpu"]) for h in plan["hosts"] for c in h["cells"]}
    cells = []
    for c in manifest:
        host = placed.get(c["id"])
        cells.append({
            "id": c["id"], "set": {"ablation_5x11_af3": "af3", "ablation_5x11_af3_nofreeze": "af3_nofreeze"}.get(c["id"].split("/")[0]),
            "target": c["target"], "method": c["id"].rsplit("/", 1)[1], "model": c.get("model_id") or "boltz2",
            "mem_gib": c.get("mem_gib"), "wave": 1 if host else 2,
            "host": f"{host[0]} · GPU {host[1]}" if host else None,
        })
    # What is running on Lambda right now (scripts/lambda/fleet_status.py; host labels only, no addresses).
    live: dict[str, dict[str, Any]] = {}
    updated = None
    try:
        rj = json.loads((root / "running.json").read_text())
        updated = rj.get("updated")
        live = {c["id"]: c for c in rj.get("cells", []) if c.get("alive")}
    except (OSError, ValueError):
        pass
    for c in cells:
        r = live.get(c["id"])
        if r:
            c["running"] = {"host": r["host"], "gpu": r["gpu_name"].replace("NVIDIA ", ""), "gpu_short": r["gpu_short"],
                            "mem_used_gib": round(r["mem_used_mib"] / 1024, 1), "mem_total_gib": round(r["mem_total_mib"] / 1024),
                            "util": r["util"], "round": r["checkpoint_round"],
                            "live_round": r.get("live_round"), "rounds_per_h": r.get("rounds_per_h")}
    # Instances: label, GPU and the ssh login line (no keys), so a later session can find them again.
    hosts = []
    try:
        for label, h in json.loads((root / "hosts.json").read_text()).items():
            cur = next((cid for cid, r in live.items() if r["host"] == label), None)
            hosts.append({"label": label, "gpu": h["gpu_short"], "ssh": f"ssh ubuntu@{h['ip']}", "cell": cur.split("/", 1)[1] if cur else None})
    except (OSError, ValueError):
        pass
    return {"fleet": ", ".join(f"{h['label']} ({len(h['cells'])} cells)" for h in plan["hosts"]), "running_updated": updated, "cells": cells,
            "hosts": hosts, "key": "Torch Compute (private key: ~/.ssh/id_ed25519_lambda on Torch)", "fs": "/lambda/nfs/tps-cofolding-project"}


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
    for rs in run_sets:
        # A set restricted to the ConforNet targets is a twin of those cells on another model.
        if rs.key == focus or not rs.targets or not set(rs.targets) <= set(OF3P_TARGETS):
            continue
        states = Counter(c.get("state", "none") for c in sets_state[rs.key]["cells"].values())
        n_fes = sum(len(((fes.get(t) or {}).get("cells", {}).get(rs.key) or {})) for t in rs.targets)
        s2text.append(
            f"{rs.label}: the same campaigns on {rs.of3p_label or 'another model'}, to show whether ConforNet deepens a basin "
            f"the base model already has or creates a new one. Of {sum(states.values()) - states['none']} submitted cells, {states['running']} running, "
            f"{states['queue'] + states['requeue']} queued, {states['stopped'] + states['early']} stopped; "
            f"{n_fes} have a surface in the explorer above."
        )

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
        "lambda": lambda_plan(),
    }
    return finite_tree(data)


def resolve_kind_blocks(text: str, kind: str) -> str:
    """Resolve the template's per-page markers for ``kind`` (full, boltz or confornet; see page_scope.py).

    ``<!--block:NAME-->...<!--/block:NAME-->`` defines a block and removes it from its place;
    ``<!--slot:NAME:k1,k2-->`` puts that block there on the pages k1, k2 and nothing elsewhere;
    ``<!--for:k1,k2-->...<!--/for-->`` keeps its content on those pages only (blocks may nest).
    """
    import re

    blocks: dict[str, str] = {}

    def grab(m: re.Match) -> str:
        blocks[m.group(1)] = m.group(2)
        return ""

    text = re.sub(r"<!--block:(\w+)-->(.*?)<!--/block:\1-->", grab, text, flags=re.S)
    text = re.sub(r"<!--slot:(\w+):([\w,]+)-->", lambda m: blocks.get(m.group(1), "") if kind in m.group(2).split(",") else "", text)
    # innermost blocks first: a block that contains no further opening marker, repeated until none is left
    inner = re.compile(r"<!--for:([\w,]+)-->((?:(?!<!--for:).)*?)<!--/for-->", re.S)
    while True:
        text, n = inner.subn(lambda m: m.group(2) if kind in m.group(1).split(",") else "", text)
        if not n:
            return text


def render_html(data: dict[str, Any], template: Path = TEMPLATE, kind: str | None = None) -> str:
    kind = kind or (data.get("page") or {}).get("kind") or "full"
    blob = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    return resolve_kind_blocks(template.read_text(encoding="utf-8"), kind).replace("/*DATA*/", blob)


# ---------------------------------------------------------------------------- full-extent view
FULL_PAGE_FILE = "fes_full.json"
PAIRS_PAGE_FILE = "fes_pairs.json"
RUNGS_PAGE_FILE = "fes_rungs.json"  # per-rung surfaces of the composite cells (rung_fes.py)  # written by the FES pass (fes2d.pair_surfaces); --skip-fes keeps the last one
#: Per-cell surface grids of the page (fes) and of the composite cells (fes_comp): fetched when the page loads.
CELLS_PAGE_FILE = "fes_cells.json"


def _pack16(rows: list[list[Any]], scale: float) -> str:
    """Rows of floats (None = no value) -> zlib + base64 of little-endian uint16 (value / scale), 65535 = None."""
    a = np.array([[np.nan if v is None else v for v in r] for r in rows], dtype=np.float64)
    q = np.full(a.shape, 65535, dtype="<u2")
    ok = np.isfinite(a)
    q[ok] = np.minimum(np.rint(a[ok] / scale), 65534).astype("<u2")
    return base64.b64encode(zlib.compress(np.ascontiguousarray(q).tobytes(), 9)).decode("ascii")


def split_full(data: dict[str, Any]) -> dict[str, Any]:
    """Move the full-extent surfaces out of the page data into the payload of ``fes_full.json``.

    The page loads that file only when the full-extent view is chosen, which keeps the page itself
    under the artifact size limit. Surfaces are packed as uint16: F in steps of 0.05 kBT, sigma_F in
    steps of 0.001 kBT, effective samples as integers (capped at 65534).
    """
    out: dict[str, Any] = {"fes": {}, "comp": {}}
    for t, e in (data.get("fes") or {}).items():
        vf = e.pop("views_full", None)
        cells: dict[str, Any] = {}
        for set_key, methods in (e.get("cells") or {}).items():
            for m, c in methods.items():
                f = c.pop("full", None)
                if not f or not vf or set_key not in vf:
                    continue
                rec = {"f": _pack16(f["f"], 0.05), "fx": f["fx"], "fx_s": f.get("fx_s"), "inside": f.get("inside")}
                if f.get("s") is not None:
                    rec["s"] = _pack16(f["s"], 0.001)
                    rec["ne"] = _pack16(f["ne"], 1.0)
                cells.setdefault(set_key, {})[m] = rec
        if vf and cells:
            out["fes"][t] = {"views": vf, "cells": cells}
    comp = data.get("fes_comp") or {}
    for t, methods in (comp.get("cells") or {}).items():
        for m, r in methods.items():
            sf, inf = r.pop("surf_full", None), r.pop("inside_full", None)
            if sf:
                out["comp"].setdefault(t, {})[m] = {"surf": sf, "inside": inf}
    out["comp_set"] = comp.get("set")
    return out

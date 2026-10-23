#!/usr/bin/env python
"""One leader-line figure per case study, built from ``landscape_states`` (states, strings, transition states),
``path_structures`` (the structure at each mark) and ``render_path_insets`` (the insets).

Stages:

``route``   the path the figure follows: from the most populated state, every robust state reached through neighbour
            pairs (depth-first), with the transition states of each step in path order; each inset's ghost is the
            structure before it on the path. Writes ``landscape_states/{target}_route.json``.
``figure``  the figure (see ``figure``).
``rows``    several targets stacked as lettered rows of one figure (p38 alpha with ligands; Runs N' Poses).

    python -m scripts.paper.case_figures route --targets mek1
    python -m scripts.paper.case_figures figure --targets mek1
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from scripts.paper.landscape_states import OUT as LS, log

#: States above this -ln p are not drawn (they rest on the biased cells alone, at the edge of their reach; the json
#: and the appendix list them).
F_MAX = 20.0


def tkey(e: dict, j: int) -> str:
    return f"T{e['from']}-{e['to']}-{j}"


def route(t: str, tag: str = "") -> dict:
    from scripts.paper.path_structures import marks_of

    doc = json.loads((LS / f"{t}{tag}.json").read_text())
    marks = marks_of(doc)
    bx, by = (doc["x"][1] - doc["x"][0]) / doc["nb"], (doc["y"][1] - doc["y"][0]) / doc["nb"]
    # every consensus state up to F_MAX reached from the most populated one along strings (an edge whose barrier top
    # failed the saddle checks is followed too, its top left unmarked); edges with transition states go first
    # a state the structure picker found to be the same conformation as another (``same_as``) is not a state of its
    # own: it and the strings to it are left out
    sp = LS / f"{t}{tag}_structures.json"
    same = {m["key"] for m in json.loads(sp.read_text())["marks"] if m.get("same_as")} if sp.is_file() else set()
    states = {s["id"]: s for s in doc["states"] if s["F"] <= F_MAX and f"S{s['id']}" not in same}
    edges = [e for e in doc["edges"] if e.get("valid") and e["from"] in states and e["to"] in states]
    start = int(max(states.values(), key=lambda s: s["population_pooled"])["id"])
    order, prev, steps, seen = [f"S{start}"], {}, [], {start}

    def visit(a):
        nxt = []
        for e in edges:
            if a in (e["from"], e["to"]):
                b = int(e["to"] if e["from"] == a else e["from"])
                if b not in seen:
                    h = max((ts["F"] for ts in e["transition_states"]), default=max(e["F"]))
                    nxt.append((not e["transition_states"], h, b, e))
        for _n, _h, b, e in sorted(nxt, key=lambda x: x[:2]):
            if b in seen:
                continue
            seen.add(b)
            fwd = e["from"] == a
            # the saddles and the robust intermediates of this step, in path order (keys as path_structures writes them)
            items = [(m["s"], m["key"]) for m in marks if m.get("edge") == [e["from"], e["to"]] and m["kind"] != "state"]
            items.sort(reverse=not fwd)
            last = f"S{a}"
            keys = []
            for _s, k in items:
                mk = next(m for m in marks if m["key"] == k)
                if mk["kind"] == "intermediate" and any(
                        np.hypot((mk["xy"][0] - o["xy"][0]) / bx, (mk["xy"][1] - o["xy"][1]) / by) <= 3
                        for o in marks if o["key"] in order):
                    continue  # the same flat stretch reached by another string, already shown
                order.append(k)
                prev[k] = last
                last = k
                keys.append(k)
            order.append(f"S{b}")
            prev[f"S{b}"] = last
            steps.append({"from": a, "to": b, "edge": [e["from"], e["to"]], "forward": fwd, "transition_states": keys})
            visit(b)

    visit(start)
    # states no string reaches (islands of the support): their own sub-routes, lowest first
    for s in sorted(set(states) - seen, key=lambda i: states[i]["F"]):
        if s not in seen:
            order.append(f"S{s}")
            seen.add(s)
            visit(s)
    out = {"target": t, "reading": tag or "pooled", "start": start, "order": order, "prev": prev, "steps": steps,
           "unreached": sorted(set(states) - seen)}
    (LS / f"{t}{tag}_route.json").write_text(json.dumps(out, indent=1))
    log(f"{t}{tag} route: {' -> '.join(order)}" + (f"; not reached {out['unreached']}" if out["unreached"] else ""))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["route", "figure", "rows"])
    ap.add_argument("--targets", nargs="+", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--name", help="rows: the stacked figure's name (fig_case_{name})")
    a = ap.parse_args()
    if a.stage == "rows":
        from scripts.paper.case_figure_draw import figure_rows

        figure_rows(a.targets, a.name, tag=a.tag)
        return
    for t in a.targets:
        if a.stage == "route":
            route(t, a.tag)
        else:
            from scripts.paper.case_figure_draw import figure

            figure(t, a.tag)


if __name__ == "__main__":
    main()

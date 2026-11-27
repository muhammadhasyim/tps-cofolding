"""The route through the states of a landscape: the order in which its states and marked string points are shown.

A landscape document holds a string for every pair of neighbouring states. A figure, a table or a calculation
along the strings needs them in one order. Three steps give it, each a function of plain documents:

:func:`walk_states`
    from the most populated state, every state reached along valid strings, depth first, the strings with a
    transition state before those without and lower barriers first; each step lists the transition states and
    the robust intermediates of its string in the order they are passed. States that no string reaches follow,
    lowest first. A state whose representative structure is the conformation of another (``same_as`` in the
    document of structures) is left out with its strings.
:func:`continuous_route`
    the same steps reordered into one walk without a jump: a chain is walked from the end nearest the first
    state; a tree from one end of its longest path to the other, each side branch out and back.
:func:`independent_paths`
    where the states branch, every branch becomes a path of its own that is walked once: the longest chain of
    steps is path 1 and every side branch a further path, which starts at the state it leaves and, on its
    string, at the first image that earlier paths have not walked (``first_image``). No stretch of string is
    then walked twice. :func:`continuous_route` applies it.
:func:`thin_route`
    a route with more marks than can be shown keeps its states only.

The route is a plain document::

    {"start": 2, "order": ["S2", "T2-3-0", "S3", ...], "prev": {"T2-3-0": "S2", ...},
     "steps": [{"from": 2, "to": 3, "edge": [2, 3], "forward": true, "transition_states": ["T2-3-0"], "path": 1}],
     "unreached": [], "label_order": [...], "independent_paths": 5}

``order`` lists the marks in the order shown and ``prev`` the mark shown before each; a step walks the string
``edge`` of the landscape document from state ``from`` to state ``to`` (``forward`` false: against the direction
the string is stored in). ``label_order`` keeps the order of the states before the branches were separated, so
that numbers given to the states by their place in it stay the same.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from tps_cofolding.analysis.documents import Consensus, Reading, plain
from tps_cofolding.analysis.representatives import RepresentativeSettings, marks_of
from tps_cofolding.analysis.settings import RouteSettings

__all__ = ["continuous_route", "independent_paths", "shared_images", "state_numbers", "thin_route", "walk_states"]


def _plain(document: Reading | Consensus | Mapping[str, Any]) -> Mapping[str, Any]:
    return plain(document) if isinstance(document, (Reading, Consensus)) else document


def walk_states(
    document: Reading | Consensus | Mapping[str, Any],
    same_as: Sequence[str] = (),
    settings: RouteSettings = RouteSettings(),
    marks: RepresentativeSettings = RepresentativeSettings(),
) -> dict[str, Any]:
    """The depth-first route of a landscape document (see the module docstring).

    ``same_as`` are the keys of the states that are the conformation of another state (``S3``); they and the
    strings to them are left out.
    """
    doc = _plain(document)
    all_marks = marks_of(doc, marks)
    bx, by = (doc["x"][1] - doc["x"][0]) / doc["nb"], (doc["y"][1] - doc["y"][0]) / doc["nb"]
    same = set(same_as)
    states = {s["id"]: s for s in doc["states"] if s["F"] <= settings.f_max and f"S{s['id']}" not in same}
    edges = [e for e in doc["edges"] if e.get("valid") and e["from"] in states and e["to"] in states]
    start = int(max(states.values(), key=lambda s: s["population_pooled"])["id"])
    order, prev, steps, seen = [f"S{start}"], {}, [], {start}

    def visit(a: int) -> None:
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
            items = [(m["s"], m["key"]) for m in all_marks if m.get("edge") == [e["from"], e["to"]] and m["kind"] != "state"]
            items.sort(reverse=not fwd)
            last = f"S{a}"
            keys = []
            for _s, k in items:
                mk = next(m for m in all_marks if m["key"] == k)
                if mk["kind"] == "intermediate" and any(
                        np.hypot((mk["xy"][0] - o["xy"][0]) / bx, (mk["xy"][1] - o["xy"][1]) / by) <= settings.same_flat_bins
                        for o in all_marks if o["key"] in order):
                    continue  # the same flat stretch reached by another string, already on the route
                order.append(k)
                prev[k] = last
                last = k
                keys.append(k)
            order.append(f"S{b}")
            prev[f"S{b}"] = last
            steps.append({"from": a, "to": b, "edge": [e["from"], e["to"]], "forward": fwd, "transition_states": keys})
            visit(b)

    visit(start)
    for s in sorted(set(states) - seen, key=lambda i: states[i]["F"]):  # states no string reaches, lowest first
        if s not in seen:
            order.append(f"S{s}")
            seen.add(s)
            visit(s)
    return {"start": start, "order": order, "prev": prev, "steps": steps, "unreached": sorted(set(states) - seen)}


def _adjacency(steps: Sequence[Mapping[str, Any]]) -> dict[int, list[tuple[int, Mapping[str, Any]]]]:
    adj: dict[int, list[tuple[int, Mapping[str, Any]]]] = {}
    for st in steps:
        adj.setdefault(st["from"], []).append((st["to"], st))
        adj.setdefault(st["to"], []).append((st["from"], st))
    return adj


def _oriented(st: Mapping[str, Any], a: int) -> dict[str, Any]:
    """The step walked from state ``a``: its marks reversed when that is against its recorded direction."""
    if st["from"] == a:
        return dict(st)
    return {**st, "from": st["to"], "to": st["from"], "forward": not st["forward"],
            "transition_states": list(reversed(st["transition_states"]))}


def _reach(adj: Mapping[int, list], a: int) -> set[int]:
    seen, todo = {a}, [a]
    while todo:
        for v, _st in adj[todo.pop()]:
            if v not in seen:
                seen.add(v)
                todo.append(v)
    return seen


def continuous_route(
    route: Mapping[str, Any],
    document: Reading | Consensus | Mapping[str, Any],
    bin_size: Sequence[float] | None = None,
    settings: RouteSettings = RouteSettings(),
) -> dict[str, Any]:
    """The route as one walk along the strings, and where the states branch as independent paths.

    ``route`` is what :func:`walk_states` returns, ``document`` the landscape document it was made from and
    ``bin_size`` the size of a bin of its surface on each axis (see :func:`independent_paths`).
    """
    R = dict(route)
    steps = R["steps"]
    if not steps:
        return R
    adj = _adjacency(steps)

    def far(a: int, comp: set) -> tuple[int, dict]:
        dist, todo = {a: 0}, [a]
        while todo:
            u = todo.pop()
            for v, _st in adj[u]:
                if v in comp and v not in dist:
                    dist[v] = dist[u] + 1
                    todo.append(v)
        return max(dist, key=lambda v: (dist[v], -v)), dist

    def subtree(v: int, parent: int) -> set:
        seen, todo = {v}, [v]
        while todo:
            u = todo.pop()
            for w, _st in adj[u]:
                if w != parent and w not in seen:
                    seen.add(w)
                    todo.append(w)
        return seen

    def walk(a: int, end: int, parent: int | None, out: list) -> None:
        kids = [(v, st) for v, st in adj[a] if v != parent]
        on_way = [k for k in kids if end in subtree(k[0], a)]
        for v, st in [k for k in kids if k not in on_way] + on_way:
            out.append(_oriented(st, a))
            walk(v, end, a, out)
            if (v, st) not in on_way:
                out.append({**_oriented(st, v), "transition_states": [], "retrace": True})

    new: list[dict[str, Any]] = []
    done: set[int] = set()
    comps = []
    for s0 in [R["start"]] + sorted(adj):
        if s0 in adj and s0 not in done:
            comp = subtree(s0, -1)
            done |= comp
            comps.append((s0, comp))
    for s0, comp in comps:
        deg = {v: len(adj[v]) for v in comp}
        leaves = [v for v in comp if deg[v] == 1]
        if max(deg.values()) <= 2:  # a chain: from the end nearest the first state
            _f, dist = far(s0, comp)
            a = min(leaves, key=lambda v: (dist[v], v))
        else:  # a tree: between the ends of its longest path, the end nearer the first state first
            u, _d = far(s0, comp)
            w, _d = far(u, comp)
            _f, dist = far(s0, comp)
            a = u if dist[u] <= dist[w] else w
        b, _d = far(a, comp)
        walk(a, b, None, new)
    first = R["order"][0]  # the most populated state; first even when no string reaches it
    order: list[str] = [first] if int(first[1:]) not in adj else []
    prev: dict[str, str] = {}
    last = None
    for st in new:
        if last is None or f"S{st['from']}" != last:
            if f"S{st['from']}" not in order:
                order.append(f"S{st['from']}")
            last = f"S{st['from']}"
        if st.get("retrace"):
            last = f"S{st['to']}"
            continue
        for k in st["transition_states"] + [f"S{st['to']}"]:
            order.append(k)
            prev[k] = last
            last = k
    seen_keys = set(order)
    order += [k for k in R["order"] if k not in seen_keys]  # states no string reaches
    R.update(steps=new, order=order, prev=prev, start=new[0]["from"], continuous=True)
    return independent_paths(R, document, bin_size, settings)


def shared_images(u: np.ndarray, walked: np.ndarray, settings: RouteSettings = RouteSettings()) -> np.ndarray:
    """Which images of a string (``u``, in bins) lie on stretches already walked.

    An image is shared when it lies within ``overlap_bins`` of an image of ``walked`` or of an earlier image of
    the string itself that is not its neighbour along the string (a string that doubles back). A shared run
    shorter than ``min_overlap_images`` that touches neither end of the string is a crossing and is not shared.
    """
    r = settings.overlap_bins
    n = len(u)
    over = np.zeros(n, dtype=bool)
    if len(walked):
        over |= np.min(np.hypot(u[:, None, 0] - walked[None, :, 0], u[:, None, 1] - walked[None, :, 1]), axis=1) <= r
    spacing = float(np.median(np.hypot(*np.diff(u, axis=0).T))) if n > 1 else 1.0
    window = int(np.ceil(3.0 * r / max(spacing, 1e-6)))
    for j in range(window + 1, n):
        if np.min(np.hypot(*(u[: j - window] - u[j]).T)) <= r:
            over[j] = True
    j = 0
    while j < n:
        if over[j]:
            k = j
            while k < n and over[k]:
                k += 1
            if k - j < settings.min_overlap_images and j > 0 and k < n:
                over[j:k] = False
            j = k
        else:
            j += 1
    return over


def independent_paths(
    route: Mapping[str, Any],
    document: Reading | Consensus | Mapping[str, Any],
    bin_size: Sequence[float] | None = None,
    settings: RouteSettings = RouteSettings(),
) -> dict[str, Any]:
    """The route with every branch as a path of its own that is walked once.

    A route whose steps form chains without a way back is returned unchanged. Otherwise the longest chain
    through the tree of steps is path 1 and every side branch a further path (``path`` of its steps), which
    starts at the state it leaves; ``first_image`` of its first step is the first image of its string that
    earlier paths have not walked (:func:`shared_images`). Distances are measured in bins: ``bin_size`` is the
    size of a bin of the document's surface on each axis (default: the extent of all strings over 120).
    """
    R = dict(route)
    doc = _plain(document)
    steps = [st for st in R["steps"] if not st.get("retrace")]
    adj = _adjacency(steps)
    if not steps or (not any(st.get("retrace") for st in R["steps"]) and max(len(v) for v in adj.values()) <= 2):
        return R

    def longest(a: int, banned: set[int]) -> list[tuple[int, Mapping[str, Any]]]:
        best: list[tuple[int, Mapping[str, Any]]] = []
        for v, st in adj[a]:
            if v not in banned:
                tail = [(v, st)] + longest(v, banned | {a})
                if len(tail) > len(best):
                    best = tail
        return best

    if bin_size is None:
        every = np.vstack([np.asarray(e["string_xy"], dtype=float) for e in doc["edges"]])
        size = np.ptp(every, axis=0) / 120.0
    else:
        size = np.asarray(bin_size, dtype=float)
    out: list[dict[str, Any]] = []
    visited: set[int] = set()
    walked = np.empty((0, 2))

    def images(st: Mapping[str, Any]) -> np.ndarray:
        e = next(e for e in doc["edges"] if [e["from"], e["to"]] == list(st["edge"]))
        P = np.asarray(e["string_xy"], dtype=float) / size
        return P if st["forward"] else P[::-1]

    def add_path(a: int, chain: list[tuple[int, Mapping[str, Any]]], number: int) -> None:
        nonlocal walked
        here = a
        for j, (v, st) in enumerate(chain):
            step = {**_oriented(st, here), "path": number}
            P = images(step)
            if j == 0 and number > 1 and len(walked):
                over = shared_images(P, walked, settings)
                first = 0
                while first < len(P) - 2 and over[first]:
                    first += 1
                if first:
                    step["first_image"] = first
                    P = P[first:]
            out.append(step)
            walked = np.vstack([walked, P])
            visited.update({here, v})
            here = v

    n_paths = 0
    for s0 in [R["start"]] + sorted(adj):
        if s0 in visited or s0 not in adj:
            continue
        ends = [(len(longest(n, set())), -n, n) for n in sorted(_reach(adj, s0))]
        a = max(ends)[2]
        n_paths += 1
        add_path(a, longest(a, set()), n_paths)
        pending = True
        while pending:
            pending = False
            for u in [x for x in sorted(visited) if x in _reach(adj, s0)]:
                free = [(v, st) for v, st in adj[u] if v not in visited]
                if free:
                    side = longest(u, {x for x in visited if x != u})
                    n_paths += 1
                    add_path(u, side, n_paths)
                    pending = True
                    break
    label_order = R.get("label_order") or [k for k in R["order"] if k.startswith("S")]
    order: list[str] = []
    prev: dict[str, str] = {}
    last = None
    for st in out:
        start = f"S{st['from']}"
        if last != start:
            if start not in order:
                order.append(start)
            last = start
        for k in st["transition_states"] + [f"S{st['to']}"]:
            order.append(k)
            prev[k] = last
            last = k
    order += [k for k in R["order"] if k not in order]
    return {**R, "steps": out, "order": order, "prev": prev, "start": out[0]["from"], "label_order": label_order,
            "independent_paths": n_paths}


def thin_route(route: Mapping[str, Any], settings: RouteSettings = RouteSettings()) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """A route with more than ``max_marks`` marks reduced to its states, each shown after the state before it.

    Returns the route to show and, when it was thinned, the full route as well (else ``None``). The transition
    states stay in the landscape document.
    """
    R = dict(route)
    if len(R["order"]) <= settings.max_marks:
        return R, None
    order = [k for k in R["order"] if k.startswith("S")]
    thin = {**R, "prev": {b: a for a, b in zip(order, order[1:])}, "order": order,
            "steps": [{**st, "transition_states": []} for st in R["steps"]],
            "thinned": "states only; transition states in the tables"}
    return thin, R


def state_numbers(route: Mapping[str, Any]) -> dict[str, int]:
    """The number each state is shown with: its place among the states of ``label_order`` where the route has
    one (the order before branches were separated), else of ``order``, counted from one."""
    keys = route.get("label_order") or [k for k in route["order"] if k.startswith("S")]
    return {k: i + 1 for i, k in enumerate(keys)}

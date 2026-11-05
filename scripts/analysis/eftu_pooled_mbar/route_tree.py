"""One route over the strings of a plane, walking every stretch once.

The basin-pair strings of a plane share valleys: S1-S2 and S1-S3 run together until they part, and S2-S3 walks back through
S1. Drawn one after the other they count the shared stretches twice. Here the strings are cut where they overlap, joined at
the points where they part, and read as a graph of stretches. The route is the simple path through that graph that passes the
most marked states (then the longest), so it reads as one line, starting at whichever of its two ends is lower, not at the
deepest state. What a line cannot hold, a side valley, comes after it as a run walking outward from its junction, after a
gap. No stretch appears twice, and each image remembers the string and image it came from (``src``), so frames tagged on
that string still land on the route.

``build_route`` is geometry only; ``gallery`` supplies the strings and marks.
"""
from __future__ import annotations

from typing import Any

import numpy as np

OVERLAP_BINS = 2.5
MIN_OVERLAP_IMAGES = 3
MARK_BINS = 2.0
MAX_PATHS = 200_000


def _overlap_mask(u: np.ndarray, kept: np.ndarray, r: float) -> np.ndarray:
    """Images within ``r`` bins of kept stretches or of the string's own earlier images (a string that doubles back).
    Runs shorter than ``MIN_OVERLAP_IMAGES`` away from the string's ends are crossings, not shared stretches."""
    n = len(u)
    over = np.zeros(n, dtype=bool)
    if len(kept):
        over |= np.min(np.hypot(u[:, None, 0] - kept[None, :, 0], u[:, None, 1] - kept[None, :, 1]), axis=1) <= r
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
            if k - j < MIN_OVERLAP_IMAGES and j > 0 and k < n:
                over[j:k] = False
            j = k
        else:
            j += 1
    return over


def _cut_strings(strings: list[dict[str, Any]], r: float) -> tuple[list[dict[str, Any]], list[tuple[int, int, int, int]]]:
    """Non-overlapping sections and attachments ``(section, its end index, target section, target image)``."""
    sections: list[dict[str, Any]] = []
    attach: list[tuple[int, int, int, int]] = []

    def nearest(p: np.ndarray, skip: int) -> tuple[int, int] | None:
        best, where = float("inf"), None
        for k, sec in enumerate(sections):
            if k == skip:
                continue
            d = np.hypot(*(sec["u"] - p).T)
            i = int(np.argmin(d))
            if d[i] < best:
                best, where = float(d[i]), (k, i)
        return where

    for e in strings:
        u = np.asarray(e["string_u"], dtype=np.float64)
        xy = np.asarray(e["string_xy"], dtype=np.float64)
        f = np.asarray(e["F"], dtype=np.float64)
        kept = np.vstack([s["u"] for s in sections]) if sections else np.empty((0, 2))
        over = _overlap_mask(u, kept, r)
        j = 0
        while j < len(u):
            if over[j]:
                j += 1
                continue
            k = j
            while k < len(u) and not over[k]:
                k += 1
            if k - j >= 2:
                sections.append(dict(u=u[j:k], xy=xy[j:k], F=f[j:k], src=[(e["path_id"], i) for i in range(j, k)]))
                me = len(sections) - 1
                if j > 0 and (t := nearest(u[j], me)) is not None:
                    attach.append((me, 0, *t))
                if k < len(u) and (t := nearest(u[k - 1], me)) is not None:
                    attach.append((me, k - j - 1, *t))
            j = k
    return sections, attach


def _pieces(sections: list[dict[str, Any]], attach: list[tuple[int, int, int, int]]) -> list[dict[str, Any]]:
    """Sections split at their junctions, with node ids; a section joining another starts at the junction image."""
    parent: dict[tuple[int, int], tuple[int, int]] = {}

    def find(a: tuple[int, int]) -> tuple[int, int]:
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    cuts: dict[int, set[int]] = {k: {0, len(s["u"]) - 1} for k, s in enumerate(sections)}
    for me, end, t, i in attach:
        n = len(sections[t]["u"])
        i = 0 if i <= 1 else (n - 1 if i >= n - 2 else i)  # a junction at the very end of a stretch is that end
        cuts[t].add(i)
        parent[find((me, end))] = find((t, i))
    pieces = []
    for k, s in enumerate(sections):
        marks = sorted(cuts[k])
        for a, b in zip(marks[:-1], marks[1:]):
            pieces.append(dict(u=s["u"][a:b + 1], xy=s["xy"][a:b + 1], F=s["F"][a:b + 1], src=s["src"][a:b + 1],
                               a=find((k, a)), b=find((k, b))))
    # a section's free end joined to a junction: draw across the small gap to the junction image
    points = {}
    for k, s in enumerate(sections):
        for i in cuts[k]:
            points.setdefault(find((k, i)), []).append((s["u"][i], s["xy"][i], s["F"][i]))
    for p in pieces:
        for side, node, idx in (("a", p["a"], 0), ("b", p["b"], -1)):
            hub_u, hub_xy, hub_f = points[node][0]
            if np.hypot(*(p["u"][idx] - hub_u)) > 1e-9:
                pre = side == "a"
                p["u"] = np.vstack([hub_u, p["u"]] if pre else [p["u"], hub_u])
                p["xy"] = np.vstack([hub_xy, p["xy"]] if pre else [p["xy"], hub_xy])
                p["F"] = np.concatenate([[hub_f], p["F"]] if pre else [p["F"], [hub_f]])
                p["src"] = [None] + p["src"] if pre else p["src"] + [None]
    for p in pieces:
        p["length"] = float(np.sum(np.hypot(*np.diff(p["u"], axis=0).T)))
    return pieces


def _best_path(pieces: list[dict[str, Any]], unused: set[int], starts: set | None, covers: list[set[str]]) -> list[tuple[int, bool]]:
    """The simple path through ``unused`` pieces, from a node of ``starts`` if given, passing the most marks, then longest;
    as ``(piece, forward)`` in walking order."""
    adj: dict[Any, list[tuple[int, Any, bool]]] = {}
    for k in unused:
        adj.setdefault(pieces[k]["a"], []).append((k, pieces[k]["b"], True))
        adj.setdefault(pieces[k]["b"], []).append((k, pieces[k]["a"], False))
    best: list[tuple[int, bool]] = []
    best_score = (-1, -1.0)
    seen = 0

    def walk(node, used: list[tuple[int, bool]], nodes: set) -> None:
        nonlocal best, best_score, seen
        seen += 1
        names: set[str] = set()
        for k, _ in used:
            names |= covers[k]
        score = (len(names), sum(pieces[k]["length"] for k, _ in used))
        if score > best_score and used:
            best, best_score = list(used), score
        if seen > MAX_PATHS:
            return
        for k, other, forward in adj.get(node, []):
            if other not in nodes and all(k != q for q, _ in used):
                walk(other, used + [(k, forward)], nodes | {other})

    from_nodes = [n for n in adj if starts is None or n in starts] or list(adj)
    for n in from_nodes:
        walk(n, [], {n})
    return best


def build_route(strings: list[dict[str, Any]], marks_u: dict[str, Any], r: float = OVERLAP_BINS) -> list[dict[str, Any]]:
    """Runs of the route, the line first: ``{"string_u", "string_xy", "F", "src", "marks"}`` with marks in walking order."""
    sections, attach = _cut_strings(strings, r)
    if not sections:
        return []
    pieces = _pieces(sections, attach)
    covers = []
    for p in pieces:
        covers.append({name for name, q in marks_u.items() if np.min(np.hypot(*(p["u"] - np.asarray(q, dtype=np.float64)).T)) <= MARK_BINS})
    runs: list[dict[str, Any]] = []
    unused = set(range(len(pieces)))
    visited: set = set()
    while unused:
        chosen = _best_path(pieces, unused, visited or None, covers)
        if not chosen:
            break
        parts = []
        for k, forward in chosen:
            p = pieces[k]
            step = 1 if forward else -1
            parts.append((p["u"][::step], p["xy"][::step], p["F"][::step], p["src"][::step]))
            unused.discard(k)
            visited |= {p["a"], p["b"]}
        u = np.vstack([x[0][1:] if i else x[0] for i, x in enumerate(parts)])
        xy = np.vstack([x[1][1:] if i else x[1] for i, x in enumerate(parts)])
        f = np.concatenate([x[2][1:] if i else x[2] for i, x in enumerate(parts)])
        src = [s for i, x in enumerate(parts) for s in (x[3][1:] if i else x[3])]
        if not runs and f[-1] < f[0]:  # the line starts at its lower end; which state that is does not matter
            u, xy, f, src = u[::-1], xy[::-1], f[::-1], src[::-1]
        where = {name: int(np.argmin(np.hypot(*(u - np.asarray(q, dtype=np.float64)).T))) for name, q in marks_u.items()
                 if np.min(np.hypot(*(u - np.asarray(q, dtype=np.float64)).T)) <= MARK_BINS}
        runs.append(dict(string_u=u.tolist(), string_xy=xy.tolist(), F=f.tolist(), src=src,
                         marks=sorted(where, key=where.get)))
    return runs


def route_length(runs: list[dict[str, Any]]) -> float:
    return float(sum(np.sum(np.hypot(*np.diff(np.asarray(r["string_u"]), axis=0).T)) for r in runs))


def max_double_count(runs: list[dict[str, Any]], r: float = 1.0, min_images: int = 6) -> int:
    """Longest stretch (images) of one run lying within ``r`` bins of an earlier run or of its own earlier images, far back."""
    worst = 0
    earlier = np.empty((0, 2))
    for run in runs:
        u = np.asarray(run["string_u"], dtype=np.float64)
        over = np.zeros(len(u), dtype=bool)
        if len(earlier):
            over |= np.min(np.hypot(u[:, None, 0] - earlier[None, :, 0], u[:, None, 1] - earlier[None, :, 1]), axis=1) <= r
        spacing = float(np.median(np.hypot(*np.diff(u, axis=0).T))) if len(u) > 1 else 1.0
        window = int(np.ceil(6.0 * r / max(spacing, 1e-6)))
        for j in range(window + 1, len(u)):
            over[j] |= np.min(np.hypot(*(u[: j - window] - u[j]).T)) <= r
        c = 0
        for flag in over:
            c = c + 1 if flag else 0
            worst = max(worst, c)
        earlier = np.vstack([earlier, u])
    return worst if worst >= min_images else 0

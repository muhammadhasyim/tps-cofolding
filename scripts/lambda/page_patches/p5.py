"""Fifth patch: show the LIVE round (from occupancy.json) and the rounds-per-hour of each cell running on Lambda,
not only the round of its last checkpoint (which stays 0 until round 250)."""


def patch5(s: str) -> str:
    if "rn.live_round" in s:
        return s

    def sub(old: str, new: str) -> None:
        nonlocal s
        assert s.count(old) == 1, f"anchor count {s.count(old)}: {old[:70]!r}"
        s = s.replace(old, new)

    # matrix: a round line under the 'running on Lambda' pill
    sub("'Lambda if budget'));\n          td.appendChild(box); tr.appendChild(td);",
        "'Lambda if budget'));\n"
        "          if (lc && lc.running) box.appendChild(el('span', { 'class': 'num small' }, 'round ' + (lc.running.live_round || 0) + (lc.running.rounds_per_h ? ' \\u00b7 ' + lc.running.rounds_per_h + '/h' : '')));\n"
        "          td.appendChild(box); tr.appendChild(td);")
    # Lambda table, 'Running now' column
    sub("(rn.round ? 'round ' + rn.round : 'seeding')",
        "(rn.live_round ? 'round ' + rn.live_round + ' \\u00b7 ' + (rn.rounds_per_h || '?') + '/h' : 'seeding') + (rn.round ? ' \\u00b7 checkpoint ' + rn.round : '')")
    return s

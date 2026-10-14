"""Sixth patch: look up a cell's Lambda entry by (run set, target/method), so every run set that has cells on
Lambda (af3, af3_nofreeze, ...) gets its Lambda pill in the status matrix, not only 'af3'."""


def patch6(s: str) -> str:
    if "LAM[c.set + ':'" in s:
        return s

    def sub(old: str, new: str) -> None:
        nonlocal s
        assert s.count(old) == 1, f"anchor count {s.count(old)}: {old[:80]!r}"
        s = s.replace(old, new)

    sub("if (c.set === 'af3') LAM[c.target + '/' + c.method] = c;",
        "if (c.set) LAM[c.set + ':' + c.target + '/' + c.method] = c;")
    sub("var lc = msel === 'af3' ? LAM[tg + '/' + m] : null;",
        "var lc = LAM[msel + ':' + tg + '/' + m] || null;")
    sub("var lamrunning = msel === 'af3' && LAM[tg + '/' + m] && LAM[tg + '/' + m].running;",
        "var lamrunning = LAM[msel + ':' + tg + '/' + m] && LAM[msel + ':' + tg + '/' + m].running;")
    return s

#!/usr/bin/env python3
"""Remove text that was painted over from a figure PDF, so that it is no longer found by search or copy.

18 Nov 2026: labels changed inside finished figures ("rung" -> "replica" on 17 Nov, "-ln p" -> "F_theta" by
``relabel_landscape.py``) left the old words in the file under white paint. PyMuPDF's redaction removes text but
rewrites other drawing commands (marker outlines grew heavier in ``fig_chignolin_ring.pdf``), so this script edits the
content streams itself: matplotlib writes every glyph of a label as its own show command inside one ``BT ... ET``
block, and emptying the string of a show command leaves every position and every other command as it was.

A rule ``PATTERN`` empties every glyph of the blocks whose text matches the regular expression; ``PATTERN::PREFIX``
empties only the leading glyphs that spell PREFIX (ring figure: the block reads "¡lnp above state 2" and loses "¡lnp").
The result must render exactly as the input (zero differing pixels) and must no longer hold the removed words.

    PYTHONPATH=src:. python -P -m scripts.paper.strip_hidden_text IN.pdf OUT.pdf 'rung' '^¡lnp above::¡lnp'
"""
from __future__ import annotations

import re
import sys

import numpy as np
import pymupdf as pdf


def literals(block: bytes) -> list[tuple[int, int, bytes]]:
    """(start, end, decoded bytes) of every string literal ``( ... )`` in a text block; end is past the closing bracket."""
    out, i, n = [], 0, len(block)
    while i < n:
        c = block[i:i + 1]
        if c == b"(":
            j, depth, buf = i + 1, 1, bytearray()
            while j < n and depth:
                ch = block[j:j + 1]
                if ch == b"\\":
                    nxt = block[j + 1:j + 2]
                    if nxt in b"01234567" and nxt:
                        k = j + 1
                        while k < min(j + 4, n) and block[k:k + 1] in (b"0", b"1", b"2", b"3", b"4", b"5", b"6", b"7"):
                            k += 1
                        buf.append(int(block[j + 1:k], 8) & 255)
                        j = k
                        continue
                    buf += {b"n": b"\n", b"r": b"\r", b"t": b"\t", b"b": b"\b", b"f": b"\f"}.get(nxt, nxt)
                    j += 2
                    continue
                if ch == b"(":
                    depth += 1
                elif ch == b")":
                    depth -= 1
                    if not depth:
                        break
                buf += ch
                j += 1
            out.append((i, j + 1, bytes(buf)))
            i = j + 1
        else:
            i += 1
    return out


def glyphs(raw: bytes) -> str:
    """The characters a matplotlib show string spells: one or two bytes per glyph, the code in the last byte."""
    if len(raw) >= 2 and len(raw) % 2 == 0 and all(raw[k] == 0 for k in range(0, len(raw), 2)):
        raw = raw[1::2]
    return raw.decode("latin-1")


def strip(src: str, dst: str, rules: list[str]) -> list[str]:
    doc = pdf.open(src)
    done = []
    for x in range(1, doc.xref_length()):
        if not doc.xref_is_stream(x):
            continue
        try:
            s = doc.xref_stream(x)
        except Exception:
            continue
        if not s or (b" Tj" not in s and b" TJ" not in s):
            continue
        out, pos, changed = bytearray(), 0, False
        for m in re.finditer(rb"BT(.*?)ET", s, flags=re.S):
            block = m.group(1)
            lits = literals(block)
            text = "".join(glyphs(raw) for _a, _b, raw in lits)
            kill: list[int] = []
            for rule in rules:
                pat, _, prefix = rule.partition("::")
                if not re.search(pat, text):
                    continue
                if prefix:
                    got, k = "", 0
                    while k < len(lits) and len(got) < len(prefix):
                        got += glyphs(lits[k][2])
                        k += 1
                    assert got == prefix, (rule, got)
                    kill = list(range(k))
                else:
                    kill = list(range(len(lits)))
                done.append(f"xref {x}: {text!r}: {'all' if not prefix else repr(prefix)} ({len(kill)} show strings)")
            if kill:
                nb, q = bytearray(), 0
                for idx in kill:
                    a, b_, _raw = lits[idx]
                    nb += block[q:a] + b"()"
                    q = b_
                nb += block[q:]
                out += s[pos:m.start(1)] + nb
                pos = m.end(1)
                changed = True
        if changed:
            out += s[pos:]
            doc.update_stream(x, bytes(out))
    doc.save(dst, garbage=0, deflate=True)
    return done


def same_pixels(a: str, b: str, dpi: int = 300) -> int:
    n = 0
    for pa, pb in zip(pdf.open(a), pdf.open(b)):
        A, B = pa.get_pixmap(dpi=dpi), pb.get_pixmap(dpi=dpi)
        n += int((np.frombuffer(A.samples, dtype=np.uint8) != np.frombuffer(B.samples, dtype=np.uint8)).sum())
    return n


def main() -> None:
    src, dst, rules = sys.argv[1], sys.argv[2], sys.argv[3:]
    for line in strip(src, dst, rules):
        print("  " + line)
    text = " ".join(pg.get_text("text", flags=pdf.TEXT_PRESERVE_WHITESPACE) for pg in pdf.open(dst)).replace("\n", " ")
    print(f"{src.split('/')[-1]}: differing subpixels after the change: {same_pixels(src, dst)}; "
          f"'rung' left: {len(re.findall(r'rung', text))}; 'ln p' left: {len(re.findall(r'ln ?p(?![a-z])', text))}")


if __name__ == "__main__":
    main()

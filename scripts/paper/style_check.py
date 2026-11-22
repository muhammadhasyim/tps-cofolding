#!/usr/bin/env python
"""The paper's own style rules, checked on .tex sources (22 Nov 2026).

Rules, all the user's, documented across sessions:
  tail-verb      a sentence ends on a verb, particle or stranded auxiliary
  tail-pronoun   a sentence ends on a preposition plus it/them/this/that
  not-y          a ", not Y" / "but not" / "rather than" tail contrast, or a "does and does not" pair
  colon          a colon in prose, outside labels, references and display maths
  term           "rung" for replica, "free energy" or "-ln p" for the model's landscape, capital P for a probability
  long-sentence  over the main text's 90th percentile of 34 words
  long-paragraph over 150 words, which the user rejects on sight

Captions count as prose. Comment lines, display maths and tabular bodies do not.

    python -I style_check.py FILE [FILE ...] [--max-sentence 34] [--max-paragraph 150] [--quiet]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

VERB_END = re.compile(
    r"\b(?:is|are|was|were|be|been|being|has|have|had|does|do|did|can|cannot|could|may|might|must|should|would|will|"
    r"allows?|requires?|finds?|shows?|gives?|makes?|takes?|holds?|resolves?|learns?|leaves?|moves?|changes?|"
    r"follows?|remains?|stays?|reaches?|carries|carry|covers?|needs?|sets?|uses?|works?|runs?|fits?|"
    r"emerging|characterized|established|measured|observed|expected|computed|applied|reported|"
    r"on|off|up|out|in|through|apart|away|back)$", re.I)
PRONOUN_TAIL = re.compile(
    r"\b(?:near|between|beyond|along|inside|above|below|within|around|through|with|without|from|to|of|on|in|at|for|"
    r"against|beside|under|over|across)\s+(?:it|them|this|that|these|those|both|either)$", re.I)
NOT_Y = re.compile(r",\s*not\s+\w|\bbut not\b|\brather than\b|\bnot what\b|\b(?:has|have|does|do|is|are) and "
                   r"(?:has|have|does|do|is|are) not\b", re.I)
TERMS = [(re.compile(r"\brungs?\b", re.I), 'say "replica"'),
         (re.compile(r"\bfree energ(?:y|ies)\b", re.I), 'the model surface is the landscape $F_\\theta$'),
         (re.compile(r"-\s*\\ln\s*p\b|\$-\\ln p\$"), 'write $F_\\theta$, never $-\\ln p$'),
         (re.compile(r"(?<![A-Za-z\\])P(?:\(|_\{?b)"), 'probabilities are lowercase $p$')]


def strip(t: str) -> str:
    t = re.sub(r"(?m)^\s*%.*$", "", t)
    t = re.sub(r"(?<!\\)%.*", "", t)
    t = re.sub(r"\\begin\{(equation|align|gather|multline|aligned|tabular|algorithmic|algorithm)\*?\}.*?"
               r"\\end\{\1\*?\}", " EQ ", t, flags=re.S)
    t = re.sub(r"\$\$.*?\$\$", " EQ ", t, flags=re.S)
    return t


def sentences(t: str) -> list[str]:
    t = re.sub(r"\\(?:label)\s*\{[^}]*\}", " ", t)
    t = re.sub(r"\\(?:ref|cref|Cref|eqref|cite[tp]?|citep|citet)\s*\{[^}]*\}", " REF ", t)
    t = re.sub(r"\\caption\{", " ", t)
    t = re.sub(r"\\[A-Za-z@]+\*?", " ", t)
    t = re.sub(r"\$[^$]*\$", " QTY ", t)
    t = re.sub(r"[{}]", " ", t)
    t = re.sub(r"\s+", " ", t)
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z(])", t) if len(s.split()) >= 4]


def last_word(s: str) -> str:
    w = re.sub(r"[^A-Za-z]+$", "", s).split()
    return w[-1] if w else ""


def check(path: Path, max_s: int, max_p: int, quiet: bool) -> int:
    raw = path.read_text()
    t = strip(raw)
    bad = 0
    for s in sentences(t):
        n = len(s.split())
        tail = " ".join(s.split()[-5:])
        w = last_word(s)
        if VERB_END.search(w) and re.fullmatch(r"[A-Za-z]+", w):
            amb = re.fullmatch(r"(?:set|change|run|work|fit|use|cover|need|move|hold|show|"
                               r"give|make|take|find|leave|reach|carry|follow|remain|stay|"
                               r"allow|require|result|increase|decrease|rise|drop|state)s?", w, re.I)
            det = re.search(r"\b(?:the|a|an|its|their|this|that|these|those|each|every|both|neither|either|no|one|QTY)\s+"
                            r"(?:\w+\s+){0,2}" + re.escape(w) + r"$", s.rstrip(" .!?;,"), re.I)
            if not (amb and det):
                bad += 1
                print(f"{path.name}: tail-verb      …{tail}")
        if PRONOUN_TAIL.search(re.sub(r"[^A-Za-z ]+$", "", s)):
            bad += 1
            print(f"{path.name}: tail-pronoun   …{tail}")
        if NOT_Y.search(s):
            bad += 1
            print(f"{path.name}: not-y          {s[:90]}")
        if n > max_s and not quiet:
            bad += 1
            print(f"{path.name}: long-sentence  {n} words: {s[:70]}…")
    prose = re.sub(r"\\begin\{(figure|table)\*?\}.*?\\end\{\1\*?\}", "", t, flags=re.S)
    for line in prose.split("\n"):
        if re.search(r"(?<!\\):(?!=)", line) and not re.match(r"\s*\\", line.strip()[:1] or " "):
            seg = re.sub(r"\\[A-Za-z@]+\*?(\[[^\]]*\])?(\{[^{}]*\})?", " ", line)
            if ":" in seg and "http" not in seg:
                bad += 1
                print(f"{path.name}: colon          {seg.strip()[:80]}")
    for rx, msg in TERMS:
        for m in rx.finditer(t):
            bad += 1
            print(f"{path.name}: term           {m.group(0)!r} — {msg}")
    for p in re.split(r"\n\s*\n", prose):
        n = len(p.split())
        if n > max_p:
            bad += 1
            print(f"{path.name}: long-paragraph {n} words: {' '.join(p.split()[:9])}…")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--max-sentence", type=int, default=34)
    ap.add_argument("--max-paragraph", type=int, default=150)
    ap.add_argument("--quiet", action="store_true", help="skip the long-sentence rule")
    a = ap.parse_args()
    total = sum(check(f, a.max_sentence, a.max_paragraph, a.quiet) for f in a.files)
    print(f"\n{total} finding(s) over {len(a.files)} file(s)")
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()

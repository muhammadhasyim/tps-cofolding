#!/usr/bin/env python
"""Structure rules of the Supplementary Information's text (22 Nov 2026).

The user on a draft of the one-column SI: no run-in paragraph headings ("Either delete the paragraph subsections or
make them into proper subsections"), no short paragraphs ("I don't like paragraphs that are two sentences long";
titled ones of "three sentences long or shorter"), long equations on one line now that the page is wide, ``e^``
instead of ``\\exp``, and a joined dash in the distance subscripts. For each section file this reports

    headings      the heading tree with the prose words under each; \\paragraph headings and thin units are flagged
    paragraphs    prose paragraphs with fewer than four sentences (first words given)
    equations     \\exp, double hyphens in math text, displays broken over lines without an alignment mark

    python -I scripts/paper/si_structure_check.py anc/appendix_methods.tex [more files] [-v]
"""
import re
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[2] / "third_party/boltz-tps-paper"
verbose = "-v" in sys.argv
files = [a for a in sys.argv[1:] if a != "-v"]
ENVS = ("equation", "align", "gather", "multline")
total = 0


def strip_comments(s: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*", "", ln) for ln in s.splitlines())


def words(s: str) -> int:
    return len(re.findall(r"[A-Za-z]{2,}", re.sub(r"\\[A-Za-z]+", " ", s)))


for rel in files:
    s = strip_comments((PAPER / rel).read_text())
    print(f"== {rel}")
    # floats, algorithms and tables are not prose
    body = s
    for env in ("algorithm", "figure", "table", "tabular", "tabularx"):
        body = re.sub(r"\\begin\{%s\*?\}.*?\\end\{%s\*?\}" % (env, env), "\n\n", body, flags=re.S)
    n_par_head = len(re.findall(r"\\paragraph\*?\{", body))
    heads = list(re.finditer(r"\\(section|subsection|subsubsection|paragraph)\*?\{((?:[^{}]|\{[^{}]*\})*)\}", body))
    thin = 0
    for i, h in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(body)
        w = words(re.sub(r"\\begin\{(%s)\*?\}.*?\\end\{\1\*?\}" % "|".join(ENVS), " ", body[h.end():end], flags=re.S))
        level = {"section": 0, "subsection": 1, "subsubsection": 2, "paragraph": 3}[h.group(1)]
        # a heading followed at once by a deeper heading is a container; its own text may be short
        container = i + 1 < len(heads) and {"section": 0, "subsection": 1, "subsubsection": 2, "paragraph": 3}[heads[i + 1].group(1)] > level and w < 250
        flag = ""
        if h.group(1) == "paragraph":
            flag = "  <-- run-in heading"
        elif w < 250 and not container:
            flag = "  <-- thin"
            thin += 1
        if verbose or flag:
            print(f"   {'  ' * level}{h.group(1)}: {h.group(2)[:60]}  [{w} words]{flag}")
    # paragraphs: blocks between blank lines, displays kept inside their paragraph
    text = re.sub(r"\\(section|subsection|subsubsection|paragraph)\*?\{(?:[^{}]|\{[^{}]*\})*\}", "\n\n", body)
    text = re.sub(r"\\label\{[^}]*\}", "", text)
    short = []
    for block in re.split(r"\n\s*\n", text):
        b = block.strip()
        if not b or b.startswith("\\input") or b.startswith("\\begin{") and b.endswith("}") and words(b) < 8:
            continue
        flat = re.sub(r"\\begin\{(%s)\*?\}.*?\\end\{\1\*?\}" % "|".join(ENVS), " EQN ", b, flags=re.S)
        flat = re.sub(r"\$[^$]*\$", "X", flat)
        flat = re.sub(r"\b(e\.g|i\.e|i\.i\.d|et al|Fig|Eq|Eqs|Ref|Sec|vs|cf)\.", r"\1", flat)
        if words(flat) < 6:
            continue
        n = len(re.findall(r"[.!?](?:\\citep\{[^}]*\})?[\"')\]]*(?=\s+(?:[A-Z\\$(]|EQN)|\s*$)", flat))
        if n < 4:
            short.append((n, re.sub(r"\s+", " ", b)[:70]))
    print(f"   headings: {len(heads)} ({n_par_head} run-in \\paragraph, {thin} thin) | paragraphs under four sentences: {len(short)}")
    for n, t in short[: (200 if verbose else 6)]:
        print(f"      {n} sentence(s): {t}...")
    n_exp = len(re.findall(r"\\exp\b", s))
    n_dash = len(re.findall(r"\\mathrm\{[^}]*(?<!\{)--(?!\})[^}]*\}", re.sub(r"\\text\{--\}", "", s)))
    broken = 0
    for env in ("equation",):
        for b in re.findall(r"\\begin\{equation\*?\}(.*?)\\end\{equation\*?\}", s, flags=re.S):
            inner = re.sub(r"\\begin\{(cases|pmatrix|bmatrix|array)\}.*?\\end\{\1\}", "", b, flags=re.S)
            if "\\\\" in inner:
                broken += 1
    print(f"   equations: \\exp {n_exp} | double hyphen in math text {n_dash} | single equations broken over lines {broken}")
    total += n_par_head + len(short) + n_exp + n_dash
print(f"{total} item(s) against the rules (thin units and broken displays are for judgment)")

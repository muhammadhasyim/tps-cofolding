#!/usr/bin/env python
"""Numbers that a rewritten SI section file introduces and the committed paper states nowhere (22 Nov 2026).

An expansion of the SI text may restate numbers of the paper but must not bring in new results. For each file this
lists every number of the working copy's prose that the committed version of that file lacks, splits them into
numbers the committed paper (main text, SI files, tables) has somewhere and numbers it has nowhere, and prints the
sentence around each of the latter, to be checked by hand.

    python -I scripts/paper/si_new_numbers.py anc/star_operations.tex [more files] [--base REV]
"""
import re
import subprocess
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[2] / "third_party/boltz-tps-paper"
args = sys.argv[1:]
base = "HEAD"
if "--base" in args:
    i = args.index("--base")
    base = args[i + 1]
    del args[i:i + 2]


def show(rev: str, rel: str) -> str:
    return subprocess.run(["git", "-C", str(PAPER), "show", f"{rev}:{rel}"], capture_output=True, text=True).stdout


def clean(s: str) -> str:
    s = "\n".join(re.sub(r"(?<!\\)%.*", "", ln) for ln in s.splitlines())
    s = re.sub(r"\\(?:c|C)?ref\{[^}]*\}|\\label\{[^}]*\}|\\cite\w*\{[^}]*\}|\\includegraphics\[[^\]]*\]\{[^}]*\}", " ", s)
    return s.replace("{,}", ",")


NUM = r"(?<![A-Za-z\\])\d+(?:[.,]\d+)*"
files = subprocess.run(["git", "-C", str(PAPER), "ls-tree", "-r", "--name-only", base], capture_output=True, text=True).stdout.split()
corpus = set()
for f in files:
    if f.endswith(".tex") and not f.startswith("figures/algorithm"):
        corpus |= set(re.findall(NUM, clean(show(base, f))))
for rel in args:
    new = clean((PAPER / rel).read_text())
    old = set(re.findall(NUM, clean(show(base, rel))))
    fresh = sorted(set(re.findall(NUM, new)) - old)
    known = [k for k in fresh if k in corpus]
    unknown = [k for k in fresh if k not in corpus]
    print(f"== {rel}: {len(fresh)} numbers new to the file; {len(known)} stated elsewhere in the paper; {len(unknown)} stated nowhere")
    flat = re.sub(r"\s+", " ", new)
    for k in unknown:
        if len(k) == 1:
            continue                                   # single digits: counts and indices
        for m in list(re.finditer(r"(?<![\d.,])" + re.escape(k) + r"(?![\d])", flat))[:2]:
            print(f"   {k:>8s}: ...{flat[max(0, m.start() - 110):m.end() + 70]}...")

#!/usr/bin/env python
"""Safety check for a rewrite of the SI section files (22 Nov 2026).

The SI text is being expanded (the user: "do not be succinct. SI should be treated like pieces of independent
papers"). The main text cites the SI by label and the SI's numbers are settled, so a rewrite may add text but must
keep what the rest of the paper rests on. For each file (paths relative to the paper repo) this compares the working
copy with the committed version and reports:

    labels          every \\label of the committed file must still be there, once
    algorithms      every algorithm block must be unchanged
    figures/tables  the same \\includegraphics and \\input lines; table bodies unchanged
    equations       no display equation removed (more are fine)
    numbers         numbers of the committed prose that no longer appear (to be explained, not necessarily wrong)
    citations       every cited key exists in references.bib; no \\citet (the SI's reference style is numeric)
    placeholders    every [AUTHOR TO ...] kept
    words           prose words before and after

    python -I scripts/paper/si_rewrite_check.py anc/appendix_proofs.tex [more files] [--base REV]
"""
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

PAPER = Path(__file__).resolve().parents[2] / "third_party/boltz-tps-paper"
args = sys.argv[1:]
base = "HEAD"
if "--base" in args:
    i = args.index("--base")
    base = args[i + 1]
    del args[i:i + 2]
bib = set(re.findall(r"@\w+\{([^,\s]+),", (PAPER / "references.bib").read_text()))


def strip_comments(s: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*", "", ln) for ln in s.splitlines())


def blocks(s: str, env: str) -> list[str]:
    return re.findall(r"\\begin\{%s\*?\}.*?\\end\{%s\*?\}" % (env, env), s, flags=re.S)


def prose(s: str) -> str:
    s = strip_comments(s)
    for env in ("algorithm", "equation", "align", "gather", "multline", "tabular", "tabularx"):
        s = re.sub(r"\\begin\{%s\*?\}.*?\\end\{%s\*?\}" % (env, env), " ", s, flags=re.S)
    return s


def numbers(s: str) -> Counter:
    s = re.sub(r"\\(?:c|C)?ref\{[^}]*\}|\\label\{[^}]*\}|\\cite\w*\{[^}]*\}|\\includegraphics\[[^\]]*\]\{[^}]*\}", " ", prose(s))
    return Counter(re.findall(r"(?<![A-Za-z\\])\d+(?:[.,]\d+)*", s.replace("{,}", ",")))


bad = 0
for rel in args:
    new = (PAPER / rel).read_text()
    old = subprocess.run(["git", "-C", str(PAPER), "show", f"{base}:{rel}"], capture_output=True, text=True).stdout
    o, n = strip_comments(old), strip_comments(new)
    print(f"== {rel}")
    lo, ln = Counter(re.findall(r"\\label\{([^}]*)\}", o)), Counter(re.findall(r"\\label\{([^}]*)\}", n))
    lost = [k for k in lo if k not in ln]
    dup = [k for k, c in ln.items() if c > 1]
    print(f"  labels          {len(lo)} before, {len(ln)} after" + (f" | LOST {lost}" if lost else "") + (f" | DUPLICATE {dup}" if dup else ""))
    bad += len(lost) + len(dup)
    ao, an = blocks(o, "algorithm"), blocks(n, "algorithm")
    same = ao == an
    print(f"  algorithms      {len(ao)} before, {len(an)} after, {'unchanged' if same else 'CHANGED'}")
    bad += not same
    go = sorted(re.findall(r"\\includegraphics\[[^\]]*\]\{[^}]*\}|\\input\{[^}]*\}", o))
    gn = sorted(re.findall(r"\\includegraphics\[[^\]]*\]\{[^}]*\}|\\input\{[^}]*\}", n))
    print(f"  figures/inputs  {len(go)} before, {len(gn)} after" + ("" if go == gn else f" | CHANGED {sorted(set(go) ^ set(gn))}"))
    bad += go != gn
    to = [re.sub(r"\s+", " ", b) for e in ("tabular", "tabularx") for b in blocks(o, e)]
    tn = [re.sub(r"\s+", " ", b) for e in ("tabular", "tabularx") for b in blocks(n, e)]
    print(f"  table bodies    {len(to)} before, {len(tn)} after, {'unchanged' if sorted(to) == sorted(tn) else 'CHANGED'}")
    bad += sorted(to) != sorted(tn)
    eo = sum(len(blocks(o, e)) for e in ("equation", "align", "gather", "multline"))
    en = sum(len(blocks(n, e)) for e in ("equation", "align", "gather", "multline"))
    print(f"  equations       {eo} displays before, {en} after" + (" | FEWER" if en < eo else ""))
    bad += en < eo
    no, nn = numbers(o), numbers(n)
    gone = sorted(k for k in no if k not in nn)
    added = sorted(k for k in nn if k not in no)
    print(f"  numbers         gone from the prose: {gone[:40]}")
    print(f"                  new in the prose: {added[:40]}")
    keys = [k.strip() for grp in re.findall(r"\\cite[a-z]*\{([^}]*)\}", n) for k in grp.split(",")]
    unknown = sorted(set(k for k in keys if k not in bib))
    print(f"  citations       {len(set(keys))} keys" + (f" | NOT IN references.bib {unknown}" if unknown else "") + (" | \\citet used" if "\\citet" in n else ""))
    bad += len(unknown) + ("\\citet" in n)
    po, pn = re.findall(r"\[AUTHOR TO[^\]]*\]", o), re.findall(r"\[AUTHOR TO[^\]]*\]", n)
    if po or pn:
        print(f"  placeholders    {len(po)} before, {len(pn)} after" + ("" if sorted(po) == sorted(pn) else " | CHANGED"))
        bad += sorted(po) != sorted(pn)
    wo = len(re.findall(r"[A-Za-z]{2,}", re.sub(r"\\[A-Za-z]+", " ", prose(old))))
    wn = len(re.findall(r"[A-Za-z]{2,}", re.sub(r"\\[A-Za-z]+", " ", prose(new))))
    print(f"  words           {wo} before, {wn} after ({wn / max(wo, 1):.2f}x)")
print("FAIL" if bad else "ok", f"({bad} problem(s))")
sys.exit(1 if bad else 0)

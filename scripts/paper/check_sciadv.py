"""Check the paper against the Science Advances genre and limits.

The paper is ``third_party/boltz-tps-paper`` (``main.tex`` plus the files it
inputs). Everything before ``\\input{supplementary.tex}`` is the main text,
everything after it the Supplementary Materials. Checks:

* abstract of at most 150 words, and a teaser;
* main-text words (target 6,000--8,000; limit 15,000), figure legends counted
  separately;
* main display items (target 5--7 figures and at most one table; limit 10);
* references cited in the main text (about 80);
* title at most 135 characters, short title at most 50;
* no theorem-like environments anywhere;
* numbered displays in the main text (target about 10--15);
* the four headings and a limitations paragraph in the Discussion;
* no ``\\placeholder`` left.

Hard limits fail the check; genre targets are reported as warnings.

Usage::

    python scripts/paper/check_sciadv.py [--paper DIR] [--json OUT]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_PAPER = REPO / "third_party" / "boltz-tps-paper"

THEOREM_ENVS = ("theorem", "proposition", "lemma", "corollary", "definition",
                "assumption", "remark", "proof")
NUMBERED_MATH = ("equation", "align", "gather", "multline", "flalign", "alignat")
REQUIRED_HEADINGS = ("Introduction", "Results", "Discussion", "Materials and Methods")


@dataclass
class Report:
    abstract_words: int = 0
    teaser_present: bool = False
    main_words: int = 0
    legend_words: int = 0
    main_figures: int = 0
    main_tables: int = 0
    main_references: int = 0
    title_chars: int = 0
    short_title_chars: int = 0
    theorem_environments: int = 0
    main_numbered_displays: int = 0
    missing_headings: list[str] = field(default_factory=list)
    limitations_paragraph: bool = False
    placeholders: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def strip_comments(text: str) -> str:
    """Drop ``%`` comments, keeping escaped ``\\%``."""
    return re.sub(r"(?<!\\)%.*", "", text)


def expand_inputs(path: Path, seen: set[Path] | None = None) -> str:
    """Inline every ``\\input{...}`` (comments removed first)."""
    seen = seen or set()
    if path in seen:
        raise ValueError(f"recursive \\input of {path}")
    seen = seen | {path}
    text = strip_comments(path.read_text())

    def repl(m: re.Match[str]) -> str:
        name = m.group(1).strip()
        target = path.parent / name
        if target.suffix != ".tex":
            target = target.with_suffix(".tex")
        if not target.exists():
            return ""
        # Keep the supplementary boundary visible to split_main_supp.
        marker = "\n%%SUPPLEMENTARY%%\n" if target.name == "supplementary.tex" else ""
        return marker + expand_inputs(target, seen)

    return re.sub(r"\\input\{([^}]*)\}", repl, text)


def remove_placeholders(tex: str) -> str:
    """Drop every ``\\placeholder{...}`` (brace-matched), so to-do text is not
    mistaken for content."""
    out, i = [], 0
    key = "\\placeholder{"
    while True:
        j = tex.find(key, i)
        if j < 0:
            out.append(tex[i:])
            return "".join(out)
        out.append(tex[i:j])
        depth, k = 1, j + len(key)
        while k < len(tex) and depth:
            depth += {"{": 1, "}": -1}.get(tex[k], 0)
            k += 1
        i = k


def split_main_supp(full: str) -> tuple[str, str]:
    parts = full.split("%%SUPPLEMENTARY%%", 1)
    return (parts[0], parts[1]) if len(parts) == 2 else (parts[0], "")


def environments(text: str, names: tuple[str, ...]) -> list[str]:
    """Bodies of ``\\begin{name}...\\end{name}`` (starred variants included)."""
    out = []
    for name in names:
        pat = re.compile(r"\\begin\{" + name + r"\*?\}(.*?)\\end\{" + name + r"\*?\}", re.S)
        out.extend(m.group(1) for m in pat.finditer(text))
    return out


def count_words(tex: str) -> int:
    """Approximate word count of LaTeX prose (math, commands and environments of
    floats removed)."""
    t = re.sub(r"\\begin\{(figure|table|algorithm)\*?\}.*?\\end\{\1\*?\}", " ", tex, flags=re.S)
    for env in NUMBERED_MATH:
        t = re.sub(r"\\begin\{" + env + r"\*?\}.*?\\end\{" + env + r"\*?\}", " ", t, flags=re.S)
    t = re.sub(r"\\\[.*?\\\]", " ", t, flags=re.S)
    t = re.sub(r"\$[^$]*\$", " x ", t)
    t = re.sub(r"\\(?:cite[pt]?|[cC]ref|ref|eqref|label|path|url|input)\*?\{[^}]*\}", " ", t)
    t = re.sub(r"\\[a-zA-Z@]+\*?", " ", t)
    t = re.sub(r"[{}\[\]~\\&]", " ", t)
    return len([w for w in t.split() if re.search(r"[A-Za-z0-9]", w)])


def cited_keys(tex: str) -> set[str]:
    keys: set[str] = set()
    for m in re.finditer(r"\\cite[a-z]*\*?(?:\[[^]]*\])*\{([^}]*)\}", tex):
        keys.update(k.strip() for k in m.group(1).split(",") if k.strip())
    return keys


def section_body(tex: str, title: str) -> str:
    m = re.search(r"\\section\*?\{" + re.escape(title) + r"\}(.*?)(?=\\section\*?\{|\Z)", tex, re.S)
    return m.group(1) if m else ""


def check(paper: Path) -> Report:
    r = Report()
    full = expand_inputs(paper / "main.tex")
    main, supp = split_main_supp(full)
    body_start = main.find("\\begin{document}")
    preamble, main_body = main[:body_start], main[body_start:]

    abstract = environments(main_body, ("abstract",))
    r.abstract_words = count_words(abstract[0]) if abstract else 0
    r.teaser_present = bool(
        re.search(r"\\teaser\{|\\(?:paragraph|section)\*?\{Teaser", remove_placeholders(main_body))
    )

    title = re.search(r"\\(?:icmltitle|title)\{(.*?)\}\s*\n", main_body, re.S)
    if title:
        r.title_chars = len(re.sub(r"\\texorpdfstring\{[^}]*\}\{([^}]*)\}", r"\1", title.group(1)).replace("\\\\", " "))
    short = re.search(r"\\icmltitlerunning\{([^}]*)\}", preamble + main_body)
    r.short_title_chars = len(short.group(1)) if short else 0

    prose = remove_placeholders(main_body)
    for env in ("abstract",):
        prose = re.sub(r"\\begin\{" + env + r"\}.*?\\end\{" + env + r"\}", " ", prose, flags=re.S)
    ack = prose.find("\\section*{Acknowledgments}")
    if ack >= 0:
        prose = prose[:ack]
    r.main_words = count_words(prose)
    legends = [m.group(1) for m in re.finditer(r"\\caption\{(.*?)\}\s*\n?\s*\\label", main_body, re.S)]
    r.legend_words = sum(count_words(c) for c in legends)

    r.main_figures = len(re.findall(r"\\begin\{figure\*?\}", main_body))
    r.main_tables = len(re.findall(r"\\begin\{table\*?\}", main_body))
    r.main_references = len(cited_keys(main_body))
    r.theorem_environments = sum(
        len(re.findall(r"\\begin\{" + e + r"\*?\}", full)) for e in THEOREM_ENVS
    )
    r.main_numbered_displays = sum(
        len(re.findall(r"\\begin\{" + e + r"\}", main_body)) for e in NUMBERED_MATH
    )
    for heading in REQUIRED_HEADINGS:
        if not re.search(r"\\section\*?\{" + re.escape(heading) + r"\}", main_body):
            r.missing_headings.append(heading)
    discussion = section_body(main_body, "Discussion")
    r.limitations_paragraph = bool(re.search(r"limitation", discussion, re.I))
    r.placeholders = len(re.findall(r"\\placeholder\{", full.replace("\\newcommand{\\placeholder}", "")))

    # Hard limits.
    if r.abstract_words > 150:
        r.errors.append(f"abstract has {r.abstract_words} words (limit 150)")
    if r.main_words > 15000:
        r.errors.append(f"main text has {r.main_words} words (limit 15,000)")
    if r.main_figures + r.main_tables > 10:
        r.errors.append(f"{r.main_figures + r.main_tables} main display items (limit 10)")
    if r.title_chars > 135:
        r.errors.append(f"title has {r.title_chars} characters (limit 135)")
    if r.short_title_chars > 50:
        r.errors.append(f"short title has {r.short_title_chars} characters (limit 50)")
    if r.theorem_environments:
        r.errors.append(f"{r.theorem_environments} theorem-like environments (none allowed)")
    if r.missing_headings:
        r.errors.append("missing headings: " + ", ".join(r.missing_headings))
    if r.placeholders:
        r.errors.append(f"{r.placeholders} \\placeholder boxes remain")

    # Genre targets.
    if not r.teaser_present:
        r.warnings.append("no teaser")
    if not 6000 <= r.main_words <= 8000:
        r.warnings.append(f"main text {r.main_words} words (target 6,000-8,000)")
    if not 5 <= r.main_figures <= 7:
        r.warnings.append(f"{r.main_figures} main figures (target 5-7)")
    if r.main_tables > 1:
        r.warnings.append(f"{r.main_tables} main tables (target at most 1)")
    if r.main_references > 90:
        r.warnings.append(f"{r.main_references} main-text references (target about 80)")
    if r.main_numbered_displays > 15:
        r.warnings.append(f"{r.main_numbered_displays} numbered displays in the main text (target 10-15)")
    if not r.limitations_paragraph:
        r.warnings.append("no limitations paragraph in the Discussion")
    return r


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--paper", type=Path, default=DEFAULT_PAPER)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args(argv)
    report = check(args.paper)
    data = asdict(report)
    if args.json:
        args.json.write_text(json.dumps(data, indent=2) + "\n")
    for key, value in data.items():
        if key not in ("errors", "warnings"):
            print(f"{key:24s} {value}")
    for w in report.warnings:
        print(f"WARNING: {w}")
    for e in report.errors:
        print(f"ERROR: {e}")
    return 1 if report.errors else 0


if __name__ == "__main__":
    sys.exit(main())

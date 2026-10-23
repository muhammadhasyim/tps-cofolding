"""Tests for scripts/paper/check_sciadv.py on a miniature paper."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def checker():
    spec = importlib.util.spec_from_file_location(
        "check_sciadv", REPO / "scripts" / "paper" / "check_sciadv.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["check_sciadv"] = module  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    return module


def _paper(tmp_path: Path, *, theorem: bool = False, placeholder: bool = False,
           abstract_words: int = 100, teaser: bool = True) -> Path:
    body = " ".join(["word"] * abstract_words)
    results = "Results prose. % a comment that must not count\n"
    if theorem:
        results += "\\begin{theorem}x\\end{theorem}\n"
    if placeholder:
        results += "\\placeholder{Teaser to write}\n"
    (tmp_path / "sec_results.tex").write_text(
        "\\section{Results}\n" + results
        + "\\begin{figure}\\caption{A legend here.}\\label{fig:a}\\end{figure}\n"
        + "\\begin{equation}a=b\\end{equation}\n"
        + "Cited~\\citep{a,b} and~\\citet{c}.\n"
    )
    (tmp_path / "supplementary.tex").write_text(
        "\\section{More}\\begin{figure}\\end{figure}\\begin{equation}c\\end{equation}"
        "\\citep{d}\n"
    )
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\n\\newcommand{\\placeholder}[1]{#1}\n"
        "\\icmltitlerunning{Short}\n\\begin{document}\n"
        "\\icmltitle{A Title}\n\n"
        f"\\begin{{abstract}}\n{body}\n\\end{{abstract}}\n"
        + ("\\paragraph*{Teaser} One sentence.\n" if teaser else "")
        + "\\section{Introduction}\nIntro prose.\n"
        "\\input{sec_results.tex}\n"
        "\\section{Discussion}\nLimitations remain.\n"
        "\\section{Materials and Methods}\nMethods.\n"
        "\\section*{Acknowledgments}\nThanks to many people here.\n"
        "\\input{supplementary.tex}\n\\end{document}\n"
    )
    return tmp_path


def test_clean_paper_passes(checker, tmp_path):
    report = checker.check(_paper(tmp_path))
    assert report.errors == []
    assert report.abstract_words == 100
    assert report.teaser_present
    assert report.main_figures == 1 and report.main_tables == 0
    assert report.main_numbered_displays == 1
    assert report.main_references == 3  # a, b, c; d is supplementary only
    assert report.limitations_paragraph
    assert report.title_chars == len("A Title")


def test_theorem_and_placeholder_fail(checker, tmp_path):
    report = checker.check(_paper(tmp_path, theorem=True, placeholder=True))
    assert report.theorem_environments == 1
    assert report.placeholders == 1
    assert any("theorem" in e for e in report.errors)
    assert any("placeholder" in e for e in report.errors)


def test_placeholder_text_is_not_a_teaser(checker, tmp_path):
    report = checker.check(_paper(tmp_path, teaser=False, placeholder=True))
    assert not report.teaser_present


def test_long_abstract_fails(checker, tmp_path):
    report = checker.check(_paper(tmp_path, abstract_words=151))
    assert any("abstract" in e for e in report.errors)


def test_comments_do_not_count(checker):
    text = checker.strip_comments("one two % three four\nfive 50\\% six")
    assert checker.count_words(text) == 5

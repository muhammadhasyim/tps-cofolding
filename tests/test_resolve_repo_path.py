"""Compatibility tests for resolve_repo_path wrappers."""

from __future__ import annotations

from pathlib import Path

from tps_cofolding.evaluation import fes_reference, mdd_fes
from tps_cofolding.paths import coerce_repo_root, repo_root, resolve_repo_path


def test_paths_resolve_repo_path_root_kwarg(tmp_path: Path) -> None:
    rel = Path("foo/bar.txt")
    (tmp_path / "foo").mkdir()
    (tmp_path / rel).write_text("x", encoding="utf-8")
    assert resolve_repo_path(rel, root=tmp_path) == (tmp_path / rel).resolve()


def test_coerce_repo_root_precedence() -> None:
    a = Path("/a")
    b = Path("/b")
    c = Path("/c")
    assert coerce_repo_root(root=a, repo_root=b, repo_root_path=c) == a
    assert coerce_repo_root(repo_root=b, repo_root_path=c) == b
    assert coerce_repo_root(repo_root_path=c) == c
    assert coerce_repo_root() is None


def test_mdd_fes_wrapper_accepts_legacy_kwargs(tmp_path: Path) -> None:
    rel = Path("data/x.txt")
    (tmp_path / "data").mkdir()
    (tmp_path / rel).write_text("x", encoding="utf-8")
    expected = (tmp_path / rel).resolve()
    assert mdd_fes.resolve_repo_path(rel, root=tmp_path) == expected
    assert mdd_fes.resolve_repo_path(rel, repo_root=tmp_path) == expected
    assert mdd_fes.resolve_repo_path(rel, repo_root_path=tmp_path) == expected


def test_fes_reference_wrapper_accepts_legacy_kwargs(tmp_path: Path) -> None:
    rel = Path("data/y.txt")
    (tmp_path / "data").mkdir()
    (tmp_path / rel).write_text("y", encoding="utf-8")
    expected = (tmp_path / rel).resolve()
    assert fes_reference.resolve_repo_path(rel, root=tmp_path) == expected
    assert fes_reference.resolve_repo_path(rel, repo_root=tmp_path) == expected
    assert fes_reference.resolve_repo_path(rel, repo_root_path=tmp_path) == expected


def test_default_root_is_repo_root() -> None:
    # Relative resolution without an override should use the package root.
    assert resolve_repo_path("pyproject.toml").parent == repo_root()

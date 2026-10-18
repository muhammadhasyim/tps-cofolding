"""Run-set roots that reach one directory by two paths (a migrated tree and its alias) are read once."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))

from scripts.progress_report.common import distinct_roots, existing_roots, load_run_sets  # noqa: E402


def test_an_alias_and_its_target_count_once(tmp_path: Path) -> None:
    main = tmp_path / "main"
    (main / "outputs" / "eftu_switch_af3").mkdir(parents=True)
    wt = tmp_path / "wt" / "outputs"
    wt.mkdir(parents=True)
    os.symlink(main / "outputs" / "eftu_switch_af3", wt / "eftu_switch_af3")
    roots = [str(wt / "eftu_switch_af3"), "outputs/eftu_switch_af3", "outputs/not_started"]
    # the first spelling wins; a root that does not exist yet is kept
    assert distinct_roots(roots, main) == (str(wt / "eftu_switch_af3"), "outputs/not_started")
    assert existing_roots(main, roots) == [wt / "eftu_switch_af3"]


def test_distinct_roots_keep_separate_trees(tmp_path: Path) -> None:
    for name in ("a", "b"):
        (tmp_path / "outputs" / name).mkdir(parents=True)
    assert distinct_roots(["outputs/a", "outputs/b", "outputs/a"], tmp_path) == ("outputs/a", "outputs/b")


def test_load_run_sets_drops_a_duplicate_root(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "outputs" / "x").mkdir(parents=True)
    os.symlink(tmp_path / "outputs" / "x", tmp_path / "alias")
    path = tmp_path / "run_sets.json"
    path.write_text(json.dumps({"sets": [{"key": "s", "ablation_roots": [str(tmp_path / "alias"), "outputs/x"]}]}))
    monkeypatch.setattr("scripts.progress_report.common.DEFAULT_REPO_ROOT", tmp_path)
    (rs,) = load_run_sets(path)
    assert rs.ablation_roots == (str(tmp_path / "alias"),)

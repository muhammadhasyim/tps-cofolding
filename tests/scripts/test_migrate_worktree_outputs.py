"""Move a worktree's outputs and logs into the main checkout by rename, leaving alias symlinks."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_SCRIPTS = _REPO / "scripts"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mwo():
    _load(_SCRIPTS / "inventory_outputs.py", "inventory_outputs")
    _load(_SCRIPTS / "migrate_outputs.py", "migrate_outputs")
    return _load(_SCRIPTS / "migrate_worktree_outputs.py", "migrate_worktree_outputs")


def _write(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture()
def roots(tmp_path: Path) -> tuple[Path, Path]:
    """A worktree with a new tree, a tree the main checkout also has, a link, and logs."""
    src, dst = tmp_path / "wt", tmp_path / "main"
    _write(src / "outputs" / "eftu_switch_af3" / "eftu_gnp" / "iid" / "oneopes_summary.json")
    _write(src / "outputs" / "analysis" / "basin_fes" / "a.json")
    _write(src / "outputs" / "analysis" / "shared" / "wt.json")
    _write(dst / "outputs" / "analysis" / "shared" / "main.json")
    _write(dst / "outputs" / "campaigns" / "keep.txt")
    os.symlink(dst / "outputs" / "campaigns", src / "outputs" / "campaigns")
    _write(src / "logs" / "lambda" / "sync.log")
    _write(src / "logs" / "slurm" / "campaign_ab_x_1.out")
    _write(dst / "logs" / "slurm" / "campaign_old_2.out")
    return src, dst


def _args(src: Path, dst: Path, *extra: str) -> list[str]:
    return ["--src-root", str(src), "--dst-root", str(dst), *extra]


def test_plan_moves_new_trees_whole_and_merges_shared_ones(mwo, roots) -> None:
    src, dst = roots
    plan = mwo.plan_units(src, dst, check_activity=False)
    assert sorted(u.rel for u in plan.units) == [
        "logs/lambda", "logs/slurm/campaign_ab_x_1.out",
        "outputs/analysis/basin_fes", "outputs/eftu_switch_af3",
    ]
    assert plan.collisions == ["outputs/analysis/shared"]
    assert [s.split(" ->")[0] for s in plan.skipped] == ["outputs/campaigns"]
    merged = {u.rel: u.merged for u in plan.units}
    assert merged["outputs/eftu_switch_af3"] is False and merged["outputs/analysis/basin_fes"] is True


def test_move_is_a_rename_that_leaves_an_alias(mwo, roots) -> None:
    src, dst = roots
    tree = src / "outputs" / "eftu_switch_af3"
    inode = tree.lstat().st_ino
    lines = mwo.move_with_alias(tree, dst / "outputs" / "eftu_switch_af3", stamp="T")
    moved = dst / "outputs" / "eftu_switch_af3"
    assert moved.lstat().st_ino == inode and not moved.is_symlink()
    assert tree.is_symlink() and tree.resolve() == moved.resolve()
    # a job holding the old path still reaches its files
    assert (tree / "eftu_gnp" / "iid" / "oneopes_summary.json").read_text() == "x"
    assert [line.split()[0] for line in lines] == ["mv", "alias"]


def test_a_stray_recreated_in_the_gap_is_set_aside(mwo, roots, monkeypatch) -> None:
    src, dst = roots
    tree = src / "outputs" / "eftu_switch_af3"
    target = dst / "outputs" / "eftu_switch_af3"
    real_rename = os.rename

    def rename_then_job_mkdir(a, b):
        real_rename(a, b)
        if Path(b) == target:  # a job's mkdir lands between the move and the symlink
            _write(tree / "eftu_gnp" / "iid" / "late.txt")

    monkeypatch.setattr(mwo.os, "rename", rename_then_job_mkdir)
    lines = mwo.move_with_alias(tree, target, stamp="T")
    assert tree.is_symlink()
    assert (src / "outputs" / "eftu_switch_af3.stray-T" / "eftu_gnp" / "iid" / "late.txt").is_file()
    assert any(line.startswith("stray") for line in lines)


def test_refuses_to_overwrite_or_to_move_a_link(mwo, roots) -> None:
    src, dst = roots
    with pytest.raises(FileExistsError):
        mwo.move_with_alias(src / "outputs" / "analysis" / "shared", dst / "outputs" / "analysis" / "shared", stamp="T")
    with pytest.raises(ValueError):
        mwo.move_with_alias(src / "outputs" / "campaigns", dst / "outputs" / "campaigns2", stamp="T")


def test_apply_moves_selected_units_and_logs_them(mwo, roots, capsys) -> None:
    src, dst = roots
    assert mwo.main(_args(src, dst, "--apply", "--only", "outputs/eftu_switch_af3", "logs/lambda")) == 0
    assert (src / "outputs" / "eftu_switch_af3").is_symlink() and (src / "logs" / "lambda").is_symlink()
    assert not (src / "outputs" / "analysis" / "basin_fes").is_symlink()  # not selected
    log = (dst / "outputs" / "_migrations.log").read_text()
    assert log.count(" mv ") == 2 and log.count(" alias ") == 2
    # a second run finds the aliases and has nothing left to do for them
    plan = mwo.plan_units(src, dst, check_activity=False)
    assert "outputs/eftu_switch_af3" not in {u.rel for u in plan.units}


def test_sweep_takes_only_children_of_merged_dirs_and_is_idempotent(mwo, roots) -> None:
    src, dst = roots
    assert mwo.main(_args(src, dst, "--apply", "--sweep")) == 0
    assert (src / "outputs" / "analysis" / "basin_fes").is_symlink()
    assert (src / "logs" / "slurm" / "campaign_ab_x_1.out").is_symlink()
    assert not (src / "outputs" / "eftu_switch_af3").is_symlink()  # whole trees are not swept
    assert (src / "outputs" / "analysis" / "shared" / "wt.json").is_file()  # collision untouched
    _write(src / "logs" / "slurm" / "campaign_ab_y_3.out")  # a job started since
    assert mwo.main(_args(src, dst, "--apply", "--sweep")) == 0
    assert (dst / "logs" / "slurm" / "campaign_ab_y_3.out").is_file()
    assert mwo.main(_args(src, dst, "--apply", "--sweep")) == 0


def test_live_units_are_held_without_include_live(mwo, roots) -> None:
    src, dst = roots
    _write(src / "outputs" / "eftu_switch_af3" / ".outputs_active")
    assert mwo.main(_args(src, dst, "--apply", "--only", "outputs/eftu_switch_af3")) == 0
    assert not (src / "outputs" / "eftu_switch_af3").is_symlink()
    assert mwo.main(_args(src, dst, "--apply", "--include-live", "--only", "outputs/eftu_switch_af3")) == 0
    assert (src / "outputs" / "eftu_switch_af3").is_symlink()


def test_a_cell_checkpointed_recently_makes_its_tree_live(mwo, roots) -> None:
    """Campaign trees nest cells as <tree>/<target>/<method>/checkpoints, below activity_reasons' reach."""
    src, dst = roots
    latest = _write(src / "outputs" / "eftu_switch_af3" / "eftu_gnp" / "iid" / "checkpoints" / "LATEST")
    plan = mwo.plan_units(src, dst)
    live = {u.rel: u.live for u in plan.units}
    assert any("eftu_gnp/iid" in reason for reason in live["outputs/eftu_switch_af3"])
    old = latest.stat().st_mtime - 10 * 86400
    os.utime(latest, (old, old))
    os.utime(latest.parent, (old, old))
    assert not {u.rel: u.live for u in mwo.plan_units(src, dst).units}["outputs/eftu_switch_af3"]


def test_dry_run_changes_nothing_and_apply_needs_a_selection(mwo, roots) -> None:
    src, dst = roots
    assert mwo.main(_args(src, dst)) == 0
    assert not (src / "outputs" / "eftu_switch_af3").is_symlink()
    with pytest.raises(SystemExit):
        mwo.main(_args(src, dst, "--apply"))


def test_refuses_a_source_that_resolves_to_the_destination(mwo, tmp_path) -> None:
    dst = tmp_path / "main"
    (dst / "outputs").mkdir(parents=True)
    link = tmp_path / "wt"
    os.symlink(dst, link)  # the worktree path after cutover
    with pytest.raises(SystemExit, match="already cut over"):
        mwo.main(_args(link, dst))


def test_main_checkout_of_a_worktree(mwo, tmp_path) -> None:
    wt = tmp_path / "main" / ".claude" / "worktrees" / "x"
    wt.mkdir(parents=True)
    (wt / ".git").write_text(f"gitdir: {tmp_path / 'main' / '.git' / 'worktrees' / 'x'}\n", encoding="utf-8")
    assert mwo.main_checkout(wt) == tmp_path / "main"
    assert mwo.main_checkout(tmp_path / "main") == tmp_path / "main"


def test_the_module_never_copies_or_deletes() -> None:
    text = (_SCRIPTS / "migrate_worktree_outputs.py").read_text(encoding="utf-8")
    for forbidden in ("shutil", "copytree", "rmtree", "copyfile", '"cp"', '"rsync"', "unlink(", "os.remove"):
        assert forbidden not in text, forbidden

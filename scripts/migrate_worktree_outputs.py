#!/usr/bin/env python3
"""Move a worktree's ``outputs/`` and ``logs/`` into the main checkout, leaving alias symlinks.

Every unit moves with one ``rename`` on the same filesystem (nothing is copied) and its old
path becomes a symlink to the new one, so jobs and scripts holding the old absolute paths
keep working. Nothing is deleted. A top-level entry that the main checkout does not have
moves whole; one it already has (``outputs/analysis``, ``logs/slurm``) is merged child by
child, and a child present on both sides stays where it is and is reported.

Usage::

    pixi run python scripts/migrate_worktree_outputs.py                        # dry run: every unit
    pixi run python scripts/migrate_worktree_outputs.py --sizes                # ... with du sizes
    pixi run python scripts/migrate_worktree_outputs.py --apply --only outputs/eftu_switch_smoke
    pixi run python scripts/migrate_worktree_outputs.py --apply --include-live --only outputs/ablation_5x11_af3
    pixi run python scripts/migrate_worktree_outputs.py --apply --sweep        # new entries of merged dirs

``--src-root`` defaults to ``<main>/.claude/worktrees/score-tempering-v2`` and ``--dst-root``
to the main checkout; after the worktree path itself becomes a symlink to the main
checkout, pass the retired directory as ``--src-root``. Moves are logged to
``<dst-root>/outputs/_migrations.log``.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from inventory_outputs import activity_reasons  # noqa: E402
from migrate_outputs import _append_log  # noqa: E402

#: The directories of a checkout that hold run data and are migrated.
DATA_DIRS = ("outputs", "logs")
WORKTREE_NAME = "score-tempering-v2"
#: A cell that checkpointed within this many days marks its tree live.
LIVE_DAYS = 2.0


@dataclass(frozen=True)
class Unit:
    """One entry to move: ``rel`` is its path below the checkout (``outputs/eftu_switch_af3``)."""

    rel: str
    src: Path
    dst: Path
    live: tuple[str, ...] = ()

    @property
    def merged(self) -> bool:
        """Child of a directory both checkouts have (moved one by one, swept again before cutover)."""
        return self.rel.count("/") >= 2


@dataclass(frozen=True)
class Plan:
    units: list[Unit]
    skipped: list[str]  # already symlinks (aliases from an earlier run, or links that were always links)
    collisions: list[str]  # present on both sides: left in place


def main_checkout(repo: Path) -> Path:
    """The main checkout of ``repo``: the parent of the common ``.git`` when ``repo`` is a worktree."""
    git = repo / ".git"
    if git.is_file():
        line = git.read_text(encoding="utf-8").strip()
        if line.startswith("gitdir:"):
            # <main>/.git/worktrees/<name>
            return Path(line.split(":", 1)[1].strip()).parents[2]
    return repo


def recent_cells(tree: Path, *, days: float = LIVE_DAYS) -> list[str]:
    """Cells of a campaign tree (``<tree>/<target>/<method>/checkpoints``) that checkpointed lately.

    ``activity_reasons`` looks two levels down at most; campaign cells sit three down.
    """
    cutoff = time.time() - days * 86400
    hits: list[str] = []
    for ckpt in sorted(tree.glob("*/*/checkpoints")):
        stamps = [ckpt.stat().st_mtime]
        latest = ckpt / "LATEST"
        if latest.is_file():
            stamps.append(latest.stat().st_mtime)
        if max(stamps) >= cutoff:
            hits.append(f"checkpoint {ckpt.parent.relative_to(tree)} within {days:g} d")
    return hits


def plan_units(src_root: Path, dst_root: Path, *, check_activity: bool = True) -> Plan:
    """Every entry of ``src_root/{outputs,logs}`` that should move into ``dst_root``."""
    units: list[Unit] = []
    skipped: list[str] = []
    collisions: list[str] = []

    def visit(src_dir: Path, dst_dir: Path, rel_dir: str, *, merge_depth: int) -> None:
        for src in sorted(src_dir.iterdir(), key=lambda p: p.name):
            rel = f"{rel_dir}/{src.name}"
            dst = dst_dir / src.name
            if src.is_symlink():
                skipped.append(f"{rel} -> {os.readlink(src)}")
                continue
            if not os.path.lexists(dst):
                live = (tuple(activity_reasons(src)) + tuple(recent_cells(src))
                        if check_activity and src.is_dir() else ())
                units.append(Unit(rel, src, dst, live))
                continue
            if merge_depth > 0 and src.is_dir() and dst.is_dir() and not dst.is_symlink():
                visit(src, dst, rel, merge_depth=merge_depth - 1)
                continue
            collisions.append(rel)

    for name in DATA_DIRS:
        src_dir = src_root / name
        if not src_dir.is_dir() or src_dir.is_symlink():
            continue
        dst_dir = dst_root / name
        if not dst_dir.is_dir():
            raise SystemExit(f"{dst_dir} is missing; create it before migrating {src_dir}")
        visit(src_dir, dst_dir, name, merge_depth=1)
    return Plan(units, skipped, collisions)


def move_with_alias(src: Path, dst: Path, *, stamp: str) -> list[str]:
    """Rename ``src`` to ``dst`` and put a symlink to ``dst`` at ``src``. Returns the log lines.

    The rename keeps the inode, which is checked: a copy would get a new one. If something
    recreated ``src`` in the gap between the rename and the symlink (a job's ``mkdir``), that
    stray is renamed aside, the symlink made, and the stray reported for a manual merge.
    """
    if src.is_symlink():
        raise ValueError(f"refusing to move a symlink: {src}")
    if os.path.lexists(dst):
        raise FileExistsError(f"destination already exists: {dst}")
    inode = src.lstat().st_ino
    os.rename(src, dst)
    lines = [f"mv {src} -> {dst}"]
    try:
        os.symlink(dst, src)
    except FileExistsError:
        stray = src.with_name(f"{src.name}.stray-{stamp}")
        os.rename(src, stray)
        os.symlink(dst, src)
        lines.append(f"stray {src} -> {stray} (recreated during the move; merge by hand)")
    lines.append(f"alias {src} -> {dst}")
    if dst.lstat().st_ino != inode:
        raise RuntimeError(f"{dst} has a new inode after the move; it was not a rename")
    return lines


def select(units: list[Unit], only: list[str] | None, sweep: bool) -> list[Unit]:
    if sweep:
        units = [u for u in units if u.merged]
    if only:
        prefixes = [o.rstrip("/") for o in only]
        units = [u for u in units if any(u.rel == p or u.rel.startswith(p + "/") for p in prefixes)]
    return units


def du_mb(path: Path) -> str:
    try:
        out = subprocess.run(["du", "-s", "--block-size=1M", str(path)], capture_output=True, text=True,
                             timeout=1800, check=False).stdout.split()
        return f"{int(out[0]):,} MB" if out else "?"
    except (subprocess.TimeoutExpired, ValueError):
        return "?"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    here = Path(__file__).resolve().parents[1]
    main_root = main_checkout(here)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src-root", type=Path, default=main_root / ".claude" / "worktrees" / WORKTREE_NAME)
    parser.add_argument("--dst-root", type=Path, default=main_root)
    parser.add_argument("--only", nargs="*", default=None, help="units at or below these paths (outputs/<tree>)")
    parser.add_argument("--sweep", action="store_true", help="only children of directories both checkouts have")
    parser.add_argument("--include-live", action="store_true", help="also move units with activity")
    parser.add_argument("--sizes", action="store_true", help="du every whole-tree unit (slow on large trees)")
    parser.add_argument("--apply", action="store_true", help="move; without it nothing changes")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    src_root, dst_root = args.src_root, args.dst_root
    if not src_root.is_dir() or not dst_root.is_dir():
        raise SystemExit(f"need two directories: --src-root {src_root}, --dst-root {dst_root}")
    if src_root.resolve() == dst_root.resolve():
        raise SystemExit(f"{src_root} resolves to {dst_root}: already cut over; pass the retired directory")
    if os.stat(src_root).st_dev != os.stat(dst_root).st_dev:
        raise SystemExit("source and destination are on different filesystems: a move would copy")
    if args.apply and not (args.only or args.sweep):
        raise SystemExit("--apply needs --only <paths> or --sweep")

    plan = plan_units(src_root, dst_root)
    units = select(plan.units, args.only, args.sweep)
    for line in plan.skipped:
        print(f"SKIP    {line} (already a link)")
    for rel in plan.collisions:
        print(f"COLLIDE {rel} (exists in {dst_root}; left in place)")
    blocked = [u for u in units if u.live and not args.include_live]
    for unit in units:
        size = f"  {du_mb(unit.src)}" if args.sizes and not unit.merged else ""
        live = f"  LIVE: {'; '.join(unit.live)}" if unit.live else ""
        held = "  (held: --include-live)" if unit in blocked else ""
        print(f"MOVE    {unit.rel}{size}{live}{held}")
    print(f"{len(units)} unit(s), {len(blocked)} held as live, {len(plan.collisions)} collision(s), "
          f"{len(plan.skipped)} link(s) skipped")
    if not args.apply:
        return 0

    log_path = dst_root / "outputs" / "_migrations.log"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for unit in units:
        if unit in blocked:
            continue
        lines = move_with_alias(unit.src, unit.dst, stamp=stamp)
        _append_log(log_path, lines, dry_run=False)
        for line in lines:
            print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

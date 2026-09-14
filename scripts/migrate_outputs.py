#!/usr/bin/env python3
"""Move finished ``outputs/`` trees into bucket directories.

Usage::

    pixi run python scripts/inventory_outputs.py
    pixi run python scripts/migrate_outputs.py --dry-run
    pixi run python scripts/migrate_outputs.py --apply --wave archive
    pixi run python scripts/migrate_outputs.py --drop-aliases --dry-run
    pixi run python scripts/migrate_outputs.py --drop-aliases --apply
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from inventory_outputs import (  # noqa: E402
    ACTIVE_SENTINEL,
    DEFAULT_OUTPUTS,
    DEFAULT_OVERRIDES,
    DEFAULT_RECENT_DAYS,
    Classification,
    activity_reasons,
    classify_name,
    list_top_level,
    load_overrides,
)

WAVES = ("scratch", "archive", "prep", "smoke", "class_ladder", "mek1", "benchmarks", "misc", "all")


@dataclass(frozen=True)
class Migration:
    name: str
    src: Path
    dst: Path
    category: str


def _wave_matches(category: str, wave: str) -> bool:
    if wave == "all":
        return True
    if wave == "class_ladder":
        return category == "campaigns/class_ladder"
    if wave == "mek1":
        return category == "campaigns/mek1" or category == "archive/mek1"
    if wave == "benchmarks":
        return category.startswith("benchmarks")
    if wave == "misc":
        return category == "campaigns/misc"
    if wave == "archive":
        return category.startswith("archive")
    if wave == "scratch":
        return category == "scratch"
    if wave == "prep":
        return category == "prep"
    if wave == "smoke":
        return category == "smoke"
    return False


def plan_migrations(
    root: Path,
    *,
    overrides: dict[str, list[str]] | None = None,
    skip_activity: bool = False,
    recent_days: int = DEFAULT_RECENT_DAYS,
    wave: str = "all",
    only: set[str] | None = None,
) -> list[Migration]:
    """Return finished entries that may move under ``wave``."""
    overrides = overrides or {}
    actions: list[Migration] = []
    for path in list_top_level(root):
        if only is not None and path.name not in only:
            continue
        if path.is_symlink():
            continue
        kind = "file" if path.is_file() else "dir"
        rec: Classification = classify_name(path.name, kind=kind, overrides=overrides)
        if rec.status != "finished" or rec.proposed_path is None:
            continue
        if not _wave_matches(rec.category, wave):
            continue
        if (path / ACTIVE_SENTINEL).exists() if path.is_dir() else False:
            continue
        if not skip_activity:
            reasons = activity_reasons(path, recent_days=recent_days)
            if reasons:
                continue
        dst = root / rec.proposed_path
        if dst.resolve() == path.resolve():
            continue
        actions.append(Migration(path.name, path, dst, rec.category))
    return actions


def apply_migrations(
    actions: list[Migration],
    *,
    dry_run: bool,
    log_path: Path | None = None,
) -> list[str]:
    """Move each source to its destination. Do not leave an old-path alias."""
    lines: list[str] = []
    for action in actions:
        msg = f"mv {action.src} -> {action.dst}"
        lines.append(msg)
        if dry_run:
            print(f"DRY-RUN {msg}")
            continue
        action.dst.parent.mkdir(parents=True, exist_ok=True)
        if action.dst.exists():
            raise FileExistsError(f"destination already exists: {action.dst}")
        action.src.rename(action.dst)
        print(msg)
    _append_log(log_path, lines, dry_run)
    return lines


def plan_alias_drops(root: Path) -> list[Path]:
    """Top-level symlinks left behind as old-path aliases."""
    drops: list[Path] = []
    for path in sorted(root.iterdir(), key=lambda item: item.name):
        if path.is_symlink():
            drops.append(path)
    return drops


def drop_aliases(
    paths: list[Path],
    *,
    dry_run: bool,
    log_path: Path | None = None,
) -> list[str]:
    """Unlink alias symlinks. Never deletes a real directory or file."""
    lines: list[str] = []
    for path in paths:
        if not path.is_symlink():
            raise ValueError(f"refusing to drop non-symlink {path}")
        msg = f"rm alias {path} -> {path.readlink()}"
        lines.append(msg)
        if dry_run:
            print(f"DRY-RUN {msg}")
            continue
        path.unlink()
        print(msg)
    _append_log(log_path, lines, dry_run)
    return lines


def _append_log(log_path: Path | None, lines: list[str], dry_run: bool) -> None:
    if log_path is None or dry_run or not lines:
        return
    stamp = datetime.now(timezone.utc).isoformat()
    with log_path.open("a", encoding="utf-8") as handle:
        for line in lines:
            handle.write(f"{stamp} {line}\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_OUTPUTS)
    parser.add_argument("--overrides", type=Path, default=DEFAULT_OVERRIDES)
    parser.add_argument("--wave", choices=WAVES, default="all")
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--recent-days", type=int, default=DEFAULT_RECENT_DAYS)
    parser.add_argument("--skip-activity", action="store_true")
    parser.add_argument(
        "--drop-aliases",
        action="store_true",
        help="remove top-level old-path symlinks instead of moving trees",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--apply", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = args.root
    if not root.is_dir():
        raise SystemExit(f"outputs root not found: {root}")
    log_path = root / "_migrations.log"
    if args.drop_aliases:
        drops = plan_alias_drops(root)
        print(f"{len(drops)} alias(es)")
        drop_aliases(drops, dry_run=not args.apply, log_path=log_path)
        return 0
    overrides = load_overrides(args.overrides if args.overrides.is_file() else None)
    actions = plan_migrations(
        root,
        overrides=overrides,
        skip_activity=args.skip_activity,
        recent_days=args.recent_days,
        wave=args.wave,
        only=set(args.only) if args.only else None,
    )
    print(f"{len(actions)} migration(s) in wave={args.wave}")
    apply_migrations(
        actions,
        dry_run=not args.apply,
        log_path=log_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

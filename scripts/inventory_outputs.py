#!/usr/bin/env python3
"""Classify top-level ``outputs/`` entries into a small human-readable taxonomy.

Usage::

    pixi run python scripts/inventory_outputs.py
    pixi run python scripts/inventory_outputs.py --skip-size --skip-activity
    pixi run python scripts/inventory_outputs.py --overrides data/outputs_inventory_overrides.yaml
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUTS = REPO_ROOT / "outputs"
DEFAULT_OVERRIDES = REPO_ROOT / "data" / "outputs_inventory_overrides.yaml"
DEFAULT_RECENT_DAYS = 7
ACTIVE_SENTINEL = ".outputs_active"
RECENT_MARKERS = ("oneopes_summary.json",)

SKIP_NAMES = frozenset(
    {
        "README.md",
        "_inventory.json",
        "_inventory.md",
        "_migrations.log",
        "_inventory_overrides.yaml",
    }
)
BUCKET_ROOTS = frozenset(
    {"campaigns", "benchmarks", "smoke", "prep", "archive", "scratch"}
)

HARD_BLOCKLIST: dict[str, str] = {
    "gates": "active SDE gate chain",
    "ablation_smoke": "gate-chain ablation smoke",
    "ablation_5x11": "planned 55-cell matrix",
    "profile": "repeatable OF3p benches",
    "analysis": "derived QC stays at root",
}

# Only the gate / 55-cell matrix surface stays protected by default.
# Historical campaign roots are finished unless an override pins them.
SCRIPT_PROTECTED: dict[str, str] = {}

ARCHIVE_TOKENS = ("_archive", "_poisoned_", "_crash_")
SCRATCH_PREFIXES = ("_tmp", "_phi_check")
DEFAULT_FINISHED_PREFIXES = (
    "shoot_edm_",
    "class_ladder_",
    "tube_regrow_",
    "tube_mw_",
    "smoke_",
    "focused_paper",
    "showcase_",
    "oneopes",
    "membrane_",
    "tm0287",
    "perturbation",
    "mek1_",
    "opes_",
    "fes_survey_",
)
DEFAULT_FINISHED_NAMES = frozenset(
    {
        "init_fix_validate",
        "of3p_confornet_smoke",
        "smoke_restart_gate",
        "smoke_prod_prescreen",
        "logs",
    }
)


@dataclass
class Classification:
    name: str
    kind: str
    category: str
    proposed_path: str | None
    status: str
    protected_reason: str | None = None


@dataclass
class InventoryEntry:
    name: str
    kind: str
    category: str
    proposed_path: str | None
    status: str
    protected_reason: str | None = None
    size_bytes: int | None = None
    mtime: float | None = None
    activity: list[str] = field(default_factory=list)


def load_overrides(path: Path | None) -> dict[str, list[str]]:
    """Load optional finished/protected name lists from YAML."""
    empty: dict[str, list[str]] = {"finished": [], "protected": []}
    if path is None or not path.is_file():
        return empty
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    finished = [str(x) for x in payload.get("finished", [])]
    protected = [str(x) for x in payload.get("protected", [])]
    return {"finished": finished, "protected": protected}


def _is_archive_name(name: str) -> bool:
    return any(token in name for token in ARCHIVE_TOKENS)


def _is_scratch_name(name: str) -> bool:
    return name.startswith(SCRATCH_PREFIXES) or name.startswith("_tmp")


def _destination_for(name: str, kind: str) -> tuple[str, str | None]:
    """Return ``(category, proposed_path)`` for a top-level name."""
    if name in HARD_BLOCKLIST:
        return "operational", None
    if name in SKIP_NAMES or name in BUCKET_ROOTS:
        return "skip", None
    if kind == "file":
        if name.startswith("smoke_") and name.endswith(".log"):
            return "smoke", f"smoke/{name}"
        if name.endswith((".json", ".log")):
            return "analysis", f"analysis/{name}"
    if _is_archive_name(name):
        if name.startswith("showcase_"):
            return "archive/showcase", f"archive/showcase/{name}"
        if name.startswith("mek1_") or name.startswith("opes_"):
            return "archive/mek1", f"archive/mek1/{name}"
        return "archive", f"archive/{name}"
    if _is_scratch_name(name):
        return "scratch", f"scratch/{name}"
    if name.endswith("_prep"):
        return "prep", f"prep/{name}"
    if name.startswith("smoke_") or name in {
        "init_fix_validate",
        "of3p_confornet_smoke",
        "smoke_restart_gate",
        "smoke_prod_prescreen",
    }:
        return "smoke", f"smoke/{name}"
    if name.startswith("focused_paper_smoke"):
        return "smoke", f"smoke/{name}"
    if name.startswith(("shoot_edm_", "class_ladder_", "tube_regrow_")):
        return "campaigns/class_ladder", f"campaigns/class_ladder/{name}"
    if name.startswith(("mek1_", "opes_", "fes_survey_", "tube_mw_", "shmw_", "ab_mek1_", "local_mek1_")):
        return "campaigns/mek1", f"campaigns/mek1/{name}"
    if name.startswith("showcase_"):
        return "campaigns/showcase", f"campaigns/showcase/{name}"
    if name.startswith("focused_paper"):
        return "campaigns/focused_paper", f"campaigns/focused_paper/{name}"
    if name.startswith("oneopes"):
        return "campaigns/oneopes", f"campaigns/oneopes/{name}"
    if name.startswith(("membrane_", "tm0287")):
        return "campaigns/membrane", f"campaigns/membrane/{name}"
    if name.startswith("perturbation"):
        return "campaigns/perturbation", f"campaigns/perturbation/{name}"
    if name in {
        "paper",
        "hero",
        "ref_fes",
        "tps_fes",
        "mdd_fes",
        "torchmd_fes",
        "boltz_iid",
        "chignolin_hill_fes",
    }:
        return f"benchmarks/{name}" if name not in {"paper", "hero"} else "benchmarks", f"benchmarks/{name}"
    if name in {"cryptic_pt24_local", "openmm_style_tps", "multimodel", "amaro_md", "calibration", "calibration_validation", "diagnostics"}:
        return "campaigns/misc", f"campaigns/misc/{name}"
    return "campaigns/misc", f"campaigns/misc/{name}"


def classify_name(
    name: str,
    *,
    kind: str = "dir",
    overrides: Mapping[str, Iterable[str]] | None = None,
) -> Classification:
    """Assign a bucket, destination, and move status to one top-level name."""
    overrides = overrides or {}
    finished = set(overrides.get("finished", []))
    protected = set(overrides.get("protected", []))
    category, proposed = _destination_for(name, kind)

    if name in SKIP_NAMES or name in BUCKET_ROOTS:
        return Classification(name, kind, "skip", None, "skip")
    if name in protected:
        return Classification(name, kind, category, None, "protected", "override")
    if name in finished:
        return Classification(name, kind, category, proposed, "finished")
    if name in HARD_BLOCKLIST:
        return Classification(
            name, kind, "operational", None, "protected", HARD_BLOCKLIST[name]
        )
    if _is_archive_name(name) or _is_scratch_name(name):
        return Classification(name, kind, category, proposed, "finished")
    if name in SCRIPT_PROTECTED:
        return Classification(
            name, kind, category, None, "protected", SCRIPT_PROTECTED[name]
        )
    if name.endswith("_prep") or name.startswith(DEFAULT_FINISHED_PREFIXES) or name in DEFAULT_FINISHED_NAMES:
        return Classification(name, kind, category, proposed, "finished")
    return Classification(name, kind, category, proposed, "unknown")


def dir_size_bytes(path: Path) -> int:
    """Apparent size of a file or directory via ``du -sb``."""
    if path.is_file() or path.is_symlink():
        return path.stat(follow_symlinks=False).st_size
    result = subprocess.run(
        ["du", "-sb", str(path)],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0 or not result.stdout.strip():
        return 0
    return int(result.stdout.split()[0])


def _marker_mtimes(path: Path) -> list[float]:
    times: list[float] = []
    if not path.is_dir() or path.is_symlink():
        return times
    for marker in RECENT_MARKERS:
        candidate = path / marker
        if candidate.is_file():
            times.append(candidate.stat().st_mtime)
    try:
        for child in path.iterdir():
            if child.name == "checkpoints" and child.is_dir():
                times.append(child.stat().st_mtime)
            if child.name == RECENT_MARKERS[0] and child.is_file():
                times.append(child.stat().st_mtime)
            if child.is_dir() and not child.is_symlink():
                nested = child / RECENT_MARKERS[0]
                if nested.is_file():
                    times.append(nested.stat().st_mtime)
    except OSError:
        return times
    return times


def process_uses_path(path: Path) -> list[str]:
    """Return pid:cwd strings for processes whose cwd sits under ``path``."""
    hits: list[str] = []
    path_r = path.resolve()
    proc = Path("/proc")
    if not proc.is_dir():
        return hits
    for pid_dir in proc.iterdir():
        if not pid_dir.name.isdigit():
            continue
        cwd_link = pid_dir / "cwd"
        try:
            cwd = cwd_link.resolve()
        except OSError:
            continue
        try:
            cwd.relative_to(path_r)
        except ValueError:
            continue
        hits.append(f"pid={pid_dir.name} cwd={cwd}")
    return hits


def activity_reasons(
    path: Path,
    *,
    recent_days: int = DEFAULT_RECENT_DAYS,
    now: float | None = None,
) -> list[str]:
    """Sentinel, live cwd, or recent checkpoint that must block a move."""
    reasons: list[str] = []
    sentinel = path / ACTIVE_SENTINEL if path.is_dir() else None
    if sentinel is not None and sentinel.exists():
        reasons.append(f"sentinel {ACTIVE_SENTINEL}")
    if path.exists():
        reasons.extend(process_uses_path(path))
    cutoff = (now if now is not None else time.time()) - recent_days * 86400
    for stamp in _marker_mtimes(path):
        if stamp >= cutoff:
            reasons.append(f"recent checkpoint mtime={stamp:.0f}")
            break
    return reasons


def list_top_level(root: Path) -> list[Path]:
    entries: list[Path] = []
    for child in sorted(root.iterdir(), key=lambda p: p.name):
        if child.name in SKIP_NAMES or child.name in BUCKET_ROOTS:
            continue
        entries.append(child)
    return entries


def build_inventory(
    root: Path,
    *,
    overrides: Mapping[str, Iterable[str]] | None = None,
    skip_size: bool = False,
    skip_activity: bool = False,
    recent_days: int = DEFAULT_RECENT_DAYS,
) -> dict[str, Any]:
    """Walk one ``outputs/`` root and classify every top-level entry."""
    overrides = overrides or load_overrides(DEFAULT_OVERRIDES if DEFAULT_OVERRIDES.is_file() else None)
    entries: list[InventoryEntry] = []
    for path in list_top_level(root):
        kind = "file" if path.is_file() and not path.is_dir() else "dir"
        if path.is_symlink() and path.is_dir():
            kind = "dir"
        rec = classify_name(path.name, kind=kind, overrides=overrides)
        activity: list[str] = []
        if rec.status != "skip" and not skip_activity:
            activity = activity_reasons(path, recent_days=recent_days)
            if activity and rec.status == "finished":
                rec = Classification(
                    rec.name,
                    rec.kind,
                    rec.category,
                    None,
                    "protected",
                    "; ".join(activity),
                )
        size = None if skip_size else dir_size_bytes(path)
        try:
            mtime = path.stat(follow_symlinks=False).st_mtime
        except OSError:
            mtime = None
        entries.append(
            InventoryEntry(
                name=rec.name,
                kind=kind,
                category=rec.category,
                proposed_path=rec.proposed_path,
                status=rec.status,
                protected_reason=rec.protected_reason,
                size_bytes=size,
                mtime=mtime,
                activity=activity,
            )
        )
    entries.sort(key=lambda e: (-(e.size_bytes or 0), e.name))
    return {
        "root": str(root),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "entries": [asdict(e) for e in entries],
    }


def format_size(n: int | None) -> str:
    if n is None:
        return "?"
    units = ("B", "K", "M", "G", "T")
    value = float(n)
    for unit in units:
        if value < 1024.0 or unit == units[-1]:
            if unit == "B":
                return f"{int(value)}{unit}"
            return f"{value:.1f}{unit}"
        value /= 1024.0
    return f"{n}B"


def write_inventory(report: dict[str, Any], json_path: Path, md_path: Path) -> None:
    """Write machine JSON plus a size-sorted Markdown table."""
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# outputs inventory",
        "",
        f"Generated: {report['generated_at']}",
        f"Root: `{report['root']}`",
        "",
        "| size | status | name | category | proposed path | reason |",
        "|------|--------|------|----------|---------------|--------|",
    ]
    for row in report["entries"]:
        reason = row.get("protected_reason") or "; ".join(row.get("activity") or [])
        lines.append(
            "| {size} | {status} | `{name}` | {category} | {proposed} | {reason} |".format(
                size=format_size(row.get("size_bytes")),
                status=row["status"],
                name=row["name"],
                category=row["category"],
                proposed=row.get("proposed_path") or "",
                reason=reason.replace("|", "/"),
            )
        )
    counts: dict[str, int] = {}
    for row in report["entries"]:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    lines.extend(["", f"Counts: {counts}", ""])
    md_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_OUTPUTS)
    parser.add_argument("--overrides", type=Path, default=DEFAULT_OVERRIDES)
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--md", type=Path, default=None)
    parser.add_argument("--skip-size", action="store_true")
    parser.add_argument("--skip-activity", action="store_true")
    parser.add_argument("--recent-days", type=int, default=DEFAULT_RECENT_DAYS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = args.root
    if not root.is_dir():
        raise SystemExit(f"outputs root not found: {root}")
    overrides = load_overrides(args.overrides if args.overrides.is_file() else None)
    report = build_inventory(
        root,
        overrides=overrides,
        skip_size=args.skip_size,
        skip_activity=args.skip_activity,
        recent_days=args.recent_days,
    )
    json_path = args.json or (root / "_inventory.json")
    md_path = args.md or (root / "_inventory.md")
    write_inventory(report, json_path, md_path)
    print(f"wrote {json_path}")
    print(f"wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Campaign settings of every cell, for the page's configuration tables.

Each cell is read from the campaign YAML its newest Slurm job was launched with (the ``YAML=`` and
``OUTPUT=`` lines of the job log, or the ``--yaml``/``--output`` of the launch command). A cell with
no job log falls back to the YAML the naming rule gives (``fes2d.campaign_yaml_for``, the tilt
composites for the composite arms) and is marked as such.

The YAML is flattened to dotted keys. Lists of numbers longer than ``SHORT_LIST`` become a count and
a range; a list of mappings (the replica ladder, the FES profiles) becomes one key per field, with
the field's single value or its range, plus a count. Launch settings from the job log (rounds,
walkers, model, partition) are added under ``launch.``. Values are interned so the page carries an
index per key and cell; the page groups keys into shared / by method / by target / per cell itself.
"""
from __future__ import annotations

import json
import re
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from scripts.progress_report.common import (
    CODE_ROOT,
    METHODS,
    RNP_CELLS,
    RNP_YAML_DIR,
    TARGETS,
    RunSet,
)

SHORT_LIST = 8
HEAD_LINES = 80
#: Output roots read besides the run sets' own: alternative runs kept apart from the matrix.
EXTRA_ROOTS = {"af3_nofreeze": "outputs/ablation_5x11_af3_nofreeze", "af3_cn1": "outputs/confornet_pair1_af3"}
EXTRA_LABELS = {"af3_nofreeze": "1a9u, occupancy freeze off", "af3_cn1": "ConforNet network 1"}
TOKEN = re.compile(r"\b([A-Z][A-Z0-9_]*)=(\S+)")
FLAG = re.compile(r"--([a-z][a-z0-9-]*)\s+(\S+)")
HEADER_DATE = re.compile(r"job=\S+\s+host=\S+\s+(.+)$")
LAUNCH_KEYS = {"N_ROUNDS": "n_rounds", "SHOOT_BATCH": "shoot_batch", "MODEL_ID": "model_id", "partition": "partition",
               "n-rounds": "n_rounds", "model-id": "model_id", "seed": "seed", "n-walkers": "n_walkers_cli"}


def _fmt(v: Any) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def _num(v: Any) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _summarise(vals: list[Any]) -> str:
    """One string for a list of scalars: the value if all equal, a range if numeric, else a count."""
    if not vals:
        return "[]"
    strs = [_fmt(v) for v in vals]
    if len(set(strs)) == 1:
        return strs[0] if len(vals) == 1 else f"{strs[0]} (all {len(vals)})"
    nums = [_num(v) for v in vals]
    if all(n is not None for n in nums):
        return f"{_fmt(min(nums))} … {_fmt(max(nums))}"
    return f"{len(set(strs))} distinct"


def flatten(node: Any, prefix: str = "") -> dict[str, str]:
    out: dict[str, str] = {}
    if isinstance(node, dict):
        for k, v in node.items():
            out.update(flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(node, list):
        if node and all(isinstance(x, dict) for x in node):
            out[f"{prefix}[].count"] = str(len(node))
            fields: dict[str, list[Any]] = {}
            for item in node:
                for k, v in item.items():
                    fields.setdefault(k, []).append(json.dumps(v) if isinstance(v, (list, dict)) else v)
            for k, vals in fields.items():
                missing = len(node) - len(vals)
                out[f"{prefix}[].{k}"] = _summarise(vals) + (f" ({missing} unset)" if missing else "")
        elif len(node) <= SHORT_LIST:
            out[prefix] = "[" + ", ".join(_fmt(x) for x in node) + "]"
        else:
            out[prefix] = f"[{len(node)}: {_summarise(node)}]"
    else:
        out[prefix] = _fmt(node)
    return out


def derived(cfg: dict[str, Any]) -> dict[str, str]:
    """Quantities the YAML implies but does not spell out: walker totals and the ladder's span."""
    reps = (cfg.get("replicas") or {}).get("configs") or []
    out: dict[str, str] = {}
    if reps:
        walkers = [int(r.get("n_walkers", 1)) for r in reps]
        out["derived.rungs"] = str(len(reps))
        out["derived.walkers_total"] = str(sum(walkers))
        out["derived.walkers_rung0"] = str(walkers[0])
        ss = [_num(r.get("score_scale", 1.0)) for r in reps]
        if all(s is not None for s in ss):
            out["derived.score_scale_span"] = f"{_fmt(ss[0])} → {_fmt(ss[-1])}"
    return out


def _header_notes(path: Path) -> list[str]:
    notes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("#"):
            break
        notes.append(line.lstrip("# ").rstrip())
    return notes


def _head(path: Path, n: int = HEAD_LINES) -> list[str]:
    try:
        with path.open(encoding="utf-8", errors="replace") as fh:
            return [next(fh) for _ in range(n)]
    except StopIteration:
        return path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []


def scan_logs(log_dirs: list[Path]) -> dict[str, dict[str, Any]]:
    """Newest launch per output directory (resolved path) found in the job logs."""
    found: dict[str, dict[str, Any]] = {}
    for d in log_dirs:
        if not d.is_dir():
            continue
        for out in d.glob("*.out"):
            lines = _head(out)
            text = "".join(lines)
            if "YAML=" not in text and "--yaml" not in text:
                err = out.with_suffix(".err")
                text += "".join(_head(err, 200)) if err.exists() else ""
            else:
                err = out.with_suffix(".err")
                if err.exists():
                    text += "".join(l for l in _head(err, 200) if "--yaml" in l)
            toks = dict(TOKEN.findall(text))
            flags = dict(FLAG.findall(text))
            yaml = toks.get("YAML") or flags.get("yaml")
            output = toks.get("OUTPUT") or flags.get("output")
            if not yaml or not output or yaml.startswith("<"):
                continue
            root = Path(toks.get("ROOT") or toks.get("RUN_ROOT") or CODE_ROOT)
            yp = Path(yaml) if Path(yaml).is_absolute() else root / yaml
            op = Path(output) if Path(output).is_absolute() else root / output
            m = HEADER_DATE.search(text.splitlines()[1]) if len(text.splitlines()) > 1 else None
            start = None
            if m:
                try:
                    start = datetime.strptime(" ".join(m.group(1).split()), "%a %b %d %I:%M:%S %p %Z %Y").timestamp()
                except ValueError:
                    start = None
            launch = {k2: v for k, v in {**toks, **flags}.items() if (k2 := LAUNCH_KEYS.get(k))}
            jm = re.search(r"_(\d+(?:_\d+)?)\.out$", out.name)
            rec = {"yaml": yp, "log": out.name, "job": jm.group(1) if jm else None, "start": start,
                   "mtime": out.stat().st_mtime, "launch": launch}
            key = str(op.resolve()) if op.exists() else str(op)
            prev = found.get(key)
            if prev is None or (rec["start"] or rec["mtime"]) > (prev["start"] or prev["mtime"]):
                found[key] = rec
    return found


def _sacct_starts(jobs: list[str]) -> dict[str, float]:
    """Start time of each job (``123`` or ``123_4``) from sacct; empty when sacct is unavailable."""
    out: dict[str, float] = {}
    for i in range(0, len(jobs), 200):
        try:
            res = subprocess.run(["sacct", "-X", "-n", "-P", "-o", "JobID,Start", "-j", ",".join(jobs[i:i + 200])],
                                 capture_output=True, text=True, timeout=120)
        except (OSError, subprocess.TimeoutExpired):
            return out
        for line in res.stdout.splitlines():
            jid, _, start = line.partition("|")
            try:
                out[jid] = datetime.strptime(start, "%Y-%m-%dT%H:%M:%S").timestamp()
            except ValueError:
                pass
    return out


def _yaml_changed(paths: list[Path]) -> dict[Path, float]:
    """When each YAML's content last changed: its uncommitted edit (mtime) or its last commit."""
    try:
        dirty = {CODE_ROOT / line[3:].strip() for line in subprocess.run(
            ["git", "-C", str(CODE_ROOT), "status", "--porcelain", "--", "data/campaigns"],
            capture_output=True, text=True, timeout=60).stdout.splitlines()}
    except (OSError, subprocess.TimeoutExpired):
        dirty = set()
    out: dict[Path, float] = {}
    for p in paths:
        if p in dirty or not str(p).startswith(str(CODE_ROOT)):
            out[p] = p.stat().st_mtime
            continue
        try:
            ct = subprocess.run(["git", "-C", str(CODE_ROOT), "log", "-1", "--format=%ct", "--", str(p)],
                                capture_output=True, text=True, timeout=30).stdout.strip()
            out[p] = float(ct) if ct else p.stat().st_mtime
        except (OSError, subprocess.TimeoutExpired, ValueError):
            out[p] = p.stat().st_mtime
    return out


def _rel(p: Path) -> str:
    for base in (CODE_ROOT,):
        try:
            return str(p.resolve().relative_to(base))
        except ValueError:
            pass
    return str(p)


def _rule_yaml(target: str, method: str) -> Path | None:
    from scripts.ablation_matrix import METHOD_YAML_SUFFIX, TARGET_SLUGS
    from scripts.progress_report.fes2d import campaign_yaml_for

    if method.startswith("composite") and target in TARGET_SLUGS:
        tilt = CODE_ROOT / "data/campaigns/studies/ablation_5x11_tilt" / f"oneopes_{TARGET_SLUGS[target]}_{METHOD_YAML_SUFFIX[method]}_tilt.yaml"
        if tilt.exists():
            return tilt
    try:
        p = campaign_yaml_for(target, method)
    except KeyError:
        return None
    p = p if p.is_absolute() else CODE_ROOT / p
    return p if p.exists() else None


def build(repo_root: Path, run_sets: list[RunSet], log: Callable[[str], None] = print) -> dict[str, Any]:
    import yaml as pyyaml

    log_dirs = {repo_root / "logs/slurm"}
    for rs in run_sets:
        log_dirs.update(Path(d) if Path(d).is_absolute() else repo_root / d for d in rs.log_dirs)
    launches = scan_logs(sorted(log_dirs))
    starts = _sacct_starts(sorted({r["job"] for r in launches.values() if r["job"] and not r["start"]}))
    for r in launches.values():
        if not r["start"] and r["job"] in starts:
            r["start"] = starts[r["job"]]
    log(f"campaign config: {len(launches)} launches in {len(log_dirs)} log dirs")

    # (set key, set label, target, method, candidate output dirs)
    plan: list[tuple[str, str, str, str, list[Path]]] = []
    for rs in run_sets:
        roots = [Path(r) if Path(r).is_absolute() else repo_root / r for r in rs.ablation_roots]
        for t in (rs.targets or TARGETS):
            for m in METHODS:
                plan.append((rs.key, rs.label, t, m, [r / t / m for r in roots]))
        if rs.rnp_root:
            rr = Path(rs.rnp_root)
            for name in RNP_CELLS:
                methods = sorted(p.name for p in (rr / name).iterdir() if p.is_dir()) if (rr / name).is_dir() else ["composite_metad"]
                for m in methods:
                    plan.append((rs.key, rs.label, name, m, [rr / name / m]))
    for key, rel in EXTRA_ROOTS.items():
        root = CODE_ROOT / rel
        if root.is_dir():
            for tdir in sorted(p for p in root.iterdir() if p.is_dir()):
                for mdir in sorted(p for p in tdir.iterdir() if p.is_dir()):
                    plan.append((key, EXTRA_LABELS.get(key, key), tdir.name, mdir.name, [mdir]))

    resolved: list[tuple[str, str, str, str, list[Path], dict[str, Any] | None, Path, str]] = []
    for set_key, set_label, target, method, outs in plan:
        rec = None
        for o in outs:
            rec = launches.get(str(o.resolve()) if o.exists() else str(o))
            if rec:
                break
        if rec and rec["yaml"].exists():
            ypath, source = rec["yaml"], "log"
        else:
            if target.startswith("rnp_"):
                p = CODE_ROOT / RNP_YAML_DIR / f"oneopes_{target}_{method}.yaml"
                ypath = p if p.exists() else None
            else:
                ypath = _rule_yaml(target, method)
            source = "rule"
        if ypath is not None:
            resolved.append((set_key, set_label, target, method, outs, rec, ypath, source))
    changed = _yaml_changed(sorted({r[6] for r in resolved}))

    keys: dict[str, int] = {}
    vals: dict[str, int] = {}
    cells: list[dict[str, Any]] = []
    notes: dict[str, list[str]] = {}
    cache: dict[Path, dict[str, str]] = {}
    for set_key, set_label, target, method, outs, rec, ypath, source in resolved:
        if ypath not in cache:
            cfg = pyyaml.safe_load(ypath.read_text(encoding="utf-8")) or {}
            cache[ypath] = {**flatten(cfg), **derived(cfg)}
            notes[_rel(ypath)] = _header_notes(ypath)
        flat = dict(cache[ypath])
        for k, v in ((rec or {}).get("launch") or {}).items():
            flat[f"launch.{k}"] = v
        started = any(o.exists() for o in outs)
        ymtime = changed[ypath]
        cstart = (rec or {}).get("start")
        row = {
            "set": set_key, "set_label": set_label, "target": target, "method": method,
            "yaml": _rel(ypath), "source": source, "started": started,
            "job": (rec or {}).get("job"), "log": (rec or {}).get("log"),
            "launched": datetime.fromtimestamp(cstart).strftime("%d %b %H:%M") if cstart else None,
            "yaml_changed": datetime.fromtimestamp(ymtime).strftime("%d %b %H:%M"),
            "edited_after_launch": bool(cstart and ymtime > cstart + 60),
            "v": {},
        }
        for k, v in flat.items():
            ki = keys.setdefault(k, len(keys))
            row["v"][ki] = vals.setdefault(v, len(vals))
        cells.append(row)
    key_list = sorted(keys, key=keys.get)
    order = sorted(range(len(key_list)), key=lambda i: key_list[i])
    for c in cells:
        c["v"] = [c["v"].get(old, -1) for old in order]
    log(f"campaign config: {len(cells)} cells, {len(key_list)} keys, {len(vals)} distinct values")
    return {
        "keys": [key_list[i] for i in order],
        "vals": sorted(vals, key=vals.get),
        "cells": cells,
        "notes": notes,
        "sets": {**{rs.key: rs.label for rs in run_sets}, **EXTRA_LABELS},
    }


if __name__ == "__main__":
    from scripts.progress_report.common import DEFAULT_REPO_ROOT, load_run_sets

    out = build(DEFAULT_REPO_ROOT, load_run_sets())
    print(json.dumps({k: (len(v) if isinstance(v, (list, dict)) else v) for k, v in out.items()}))

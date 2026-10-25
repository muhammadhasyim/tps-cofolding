#!/usr/bin/env python3
"""Build the study progress page from the run roots listed in ``run_sets.json`` (read-only on them).

    pixi run python -m scripts.progress_report.build_progress_report \\
        --repo-root /scratch/mh7373/tps-cofolding --out-dir <scratch dir>

Stages, per run set: cell state and sampler (occupancy files, checkpoint manifests), convergence
(``convergence_from_dump.py`` into ``<out-dir>/convergence_<key>``), 2-D FES with round-block
bootstrap error and the Runs N' Poses surfaces, walker histograms parsed from Slurm logs; then the
HTML page ``<out-dir>/cofolding-sampling-progress.html``. A run set whose output roots do not exist
is recorded as "not started" and shown as such; it never stops the build.

The FES pass reloads every CV dump and takes about ten minutes per pass (two passes); its JSON
is cached in the out-dir and ``--skip-fes`` reuses it. ``--skip-composite`` reuses the composite estimators by rung cut
(``composite_fes.py``; its per-checkpoint replays are cached in ``<out-dir>/composite_cache``
and redone only when a cell writes a new checkpoint). ``--skip-convergence`` does the same for
the convergence summaries. ``--sets a,b`` builds only the listed sets (the page shows only those).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

if __package__ in (None, ""):  # run as a script: make ``scripts.*`` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.progress_report import assemble, cell_state  # noqa: E402
from scripts.progress_report.common import (  # noqa: E402
    DEFAULT_OUT_DIR,
    DEFAULT_REPO_ROOT,
    BOLTZ_TARGETS,
    DEFAULT_RUN_SETS,
    CODE_ROOT,
    RunSet,
    ensure_paths,
    existing_roots,
    load_run_sets,
    set_started,
)

PAGE_NAME = "cofolding-sampling-progress.html"
_CONV_SCRIPT = Path(__file__).resolve().with_name("convergence_from_dump.py")


def log(msg: str) -> None:
    print(msg, flush=True)


def _load_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


# ----------------------------------------------------------------------------- convergence
def _merge_convergence(parts: list[Path], out: Path, forced: dict[tuple[str, str], Path] | None = None) -> None:
    """Merge per-root convergence outputs into ``out``: per (target, method) the record that got furthest wins.

    ``forced`` names, per cell, the part that must win regardless of round: an overridden cell
    (``RunSet.cell_overrides``) is read from its replacement run even when the set's own cell got further.
    """
    best: dict[tuple[str, str], tuple[int, Path, dict[str, Any]]] = {}
    forced = forced or {}
    for part in parts:
        for row in _load_json(part / "summary.json", []):
            key = (row["target"], row["method"])
            if key in forced:
                if part == forced[key]:
                    best[key] = (row["round_now"], part, row)
                continue
            if key not in best or row["round_now"] > best[key][0]:  # a tie keeps the earlier root
                best[key] = (row["round_now"], part, row)
    rows = []
    for (target, method), (_, part, row) in best.items():
        src = part / target / f"{method}.json"
        if src.is_file():
            dst = out / target / f"{method}.json"
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(src.read_text())
        rows.append(row)
    (out / "summary.json").write_text(json.dumps(rows, indent=1))


def _splits_of(part: Path) -> dict[str, float]:
    """Basin split the tool derived per target in one output directory."""
    out: dict[str, float] = {}
    for f in sorted(part.glob("*/*.json")):
        d = _load_json(f, {})
        if isinstance(d, dict) and d.get("split") is not None:
            out.setdefault(f.parent.name, float(d["split"]))
    return out


def run_convergence(repo_root: Path, rs: RunSet, out: Path) -> str:
    """Run the convergence tool on every existing ablation root of a set and merge; returns a status string.

    Each root goes to ``<out>/roots/<root name>``; ``<out>/summary.json`` and ``<out>/<target>/<method>.json``
    then hold, per cell, the run that reached the highest round. The tool picks one basin split per target
    from the reference method of the root it is given; a later root of the same set (say, a directory that
    holds only the composite cells) is run per target with the split found in the earlier roots, so that dF
    of all cells of a target is measured across the same boundary. ``--log-root`` is the set's ``log_root``
    (for an archived root: the live tree the jobs were launched with).
    """
    roots = existing_roots(repo_root, rs.ablation_roots)
    if not roots:
        return "not started"
    ensure_paths()
    spec = importlib.util.spec_from_file_location("progress_report_convergence_from_dump", _CONV_SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    path_before = list(sys.path)
    spec.loader.exec_module(mod)
    sys.path[:] = path_before  # the tool prepends its own directory
    # The copy lives in scripts/progress_report/, so its own ``parents[1]`` is wrong for data lookups.
    mod._REPO = repo_root
    mod.LOG_DIR = repo_root / "logs/slurm"
    mod.LOG_DIRS = [repo_root / "logs/slurm"] + [repo_root / d for d in rs.log_dirs]
    log_root = repo_root / (rs.log_root or rs.ablation_roots[0])
    parts: list[Path] = []
    splits: dict[str, float] = {}
    status = "ok"

    def call(argv: list[str], part: Path) -> None:
        nonlocal status
        part.mkdir(parents=True, exist_ok=True)
        try:
            rc = mod.main(argv + ["--log-root", str(log_root), "--out", str(part)])
        except SystemExit as exc:  # argparse error: report, keep the other roots
            rc = exc.code or 1
        if rc != 0:
            status = f"failed ({rc})"
        parts.append(part)
        for t, v in _splits_of(part).items():
            splits.setdefault(t, v)

    for i, root in enumerate(roots):
        log(f"[{rs.key}] convergence of {root.name} (log root {log_root.name})")
        if i == 0:
            call(["--all-boltz", "--run-root", str(root)], out / "roots" / root.name)
            continue
        for t in BOLTZ_TARGETS:
            if not (root / t).is_dir():
                continue
            argv = ["--target", t, "--run-root", str(root)] + (["--split", repr(splits[t])] if t in splits else [])
            call(argv, out / "roots" / f"{root.name}__{t}")
    # Overridden cells: the replacement run, measured across the split of the set's own reference cell.
    forced: dict[tuple[str, str], Path] = {}
    for key, over in rs.cell_overrides.items():
        t, m = key.split("/", 1)
        cell = repo_root / over["dir"]
        if not cell.is_dir():
            log(f"[{rs.key}] override {key}: {cell} does not exist")
            continue
        part = out / "roots" / f"override__{t}__{m}"
        argv = ["--target", t, "--method", m, "--run-root", str(cell.parent.parent)] + (["--split", repr(splits[t])] if t in splits else [])
        log(f"[{rs.key}] convergence of override {key} from {cell.parent.parent.name}")
        call(argv, part)
        forced[(t, m)] = part
    out.mkdir(parents=True, exist_ok=True)
    _merge_convergence(parts, out, forced)
    return status


# ----------------------------------------------------------------------------- build
def build(
    repo_root: Path,
    run_sets: list[RunSet],
    out_dir: Path,
    skip_convergence: bool = False,
    skip_fes: bool = False,
    skip_composite: bool = False,
    page_kind: str = "full",
    estimator: str = "snis",
    normalization: str = "pooled",
    bias_timing: str | None = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    started = {rs.key: set_started(repo_root, rs) for rs in run_sets}
    for rs in run_sets:
        if not started[rs.key]:
            log(f"[{rs.key}] not started: none of {list(rs.ablation_roots) + ([rs.rnp_root] if rs.rnp_root else [])} exists")

    log("== cell state")
    state = cell_state.collect(repo_root, run_sets)
    (out_dir / "cell_state.json").write_text(json.dumps(state, indent=1))

    log("== convergence")
    conv_dirs: dict[str, Path] = {}
    conv_status: dict[str, str] = {}
    for rs in run_sets:
        d = out_dir / f"convergence_{rs.key}"
        if not started[rs.key]:
            conv_status[rs.key] = "not started"
            continue
        if skip_convergence:
            conv_status[rs.key] = "ok" if (d / "summary.json").is_file() else "skipped"
        else:
            try:
                conv_status[rs.key] = run_convergence(repo_root, rs, d)
            except Exception as exc:  # noqa: BLE001  one set must not stop the page
                conv_status[rs.key] = f"failed ({type(exc).__name__}: {exc})"
                log(f"[{rs.key}] convergence failed: {exc}")
        if (d / "summary.json").is_file():
            conv_dirs[rs.key] = d

    fes_path, unc_path, rnp_fes_path = out_dir / "fes2d.json", out_dir / "fes2d_unc.json", out_dir / "rnp_fes.json"
    pairs_path = out_dir / assemble.PAIRS_PAGE_FILE  # every pair of stored CVs, loaded by the page on demand
    rungs_path = out_dir / assemble.RUNGS_PAGE_FILE  # each composite rung's own surface and temperature (rung_fes)
    any_cells = any(
        c.get("exists") for s in state["sets"].values() for c in list(s["cells"].values()) + list(s["rnp"].values())
    )
    if skip_fes:
        log("== FES (cached)")
        fes_raw, unc, rnp_fes = _load_json(fes_path, {}), _load_json(unc_path, {}), _load_json(rnp_fes_path, {})
        for p in (fes_path, unc_path, rnp_fes_path):
            if not p.is_file():
                log(f"warning: --skip-fes but {p.name} is not in {out_dir}; that part of the page will be empty")
    elif not any_cells:
        fes_raw, unc, rnp_fes = {}, {}, {}
    else:
        from scripts.progress_report import fes2d, fes2d_unc, rnp_fes as rnp_fes_mod

        log("== FES 2-D")
        pairs: dict[str, Any] = {}
        from scripts.progress_report.mbar_weights import is_default

        est_kw = {} if is_default(estimator, normalization) else {"estimator": estimator, "normalization": normalization}
        if bias_timing is not None:
            est_kw["bias_timing"] = bias_timing
        fes_raw = fes2d.compute(repo_root, run_sets, log, pairs_out=pairs, **est_kw)
        fes_path.write_text(json.dumps(fes_raw, separators=(",", ":")))
        pairs_path.write_text(json.dumps(pairs, separators=(",", ":"), allow_nan=False))
        log(f"wrote {pairs_path} ({pairs_path.stat().st_size} bytes)")
        log("== tempered rungs: thermometer and per-rung surfaces")
        from scripts.progress_report import rung_fes

        rung_fes.refresh_thermometers(repo_root, log=log)
        rungs = rung_fes.compute(repo_root, log=log, fes_json=fes_path,
                                 amaro_dir=CODE_ROOT / "outputs/analysis/rungs/amaro")
        rungs_path.write_text(json.dumps(rungs, separators=(",", ":"), allow_nan=False))
        log(f"wrote {rungs_path} ({rungs_path.stat().st_size} bytes)")
        log("== FES bootstrap error")
        unc = fes2d_unc.compute(repo_root, fes_raw, log)
        unc_path.write_text(json.dumps(unc, separators=(",", ":")))
        log("== Runs N' Poses surfaces")
        rnp_fes = rnp_fes_mod.compute(repo_root, run_sets, log)
        rnp_fes_path.write_text(json.dumps(rnp_fes, separators=(",", ":")))

    log("== composite estimators by rung cut")
    comp_path = out_dir / "composite_fes.json"
    if skip_composite:
        comp = _load_json(comp_path, {})
    else:
        from scripts.progress_report import composite_fes

        # The page's composite explorer holds one run set. Take the first (the main matrix) that has surfaces, and keep the
        # last result when none does: a started set without composite output yet (the EF-Tu switch study) must not replace
        # the matrix's estimators with an empty set, as the last-set rule did on 20 Oct 2026.
        comp = _load_json(comp_path, {})
        focus = [rs for rs in run_sets if rs.composite and set_started(repo_root, rs)]
        if focus and fes_raw:
            for rs in focus:
                cells = composite_fes.compute(repo_root, rs, fes_raw, out_dir / "composite_cache", log=log)
                if cells:
                    comp = {"set": rs.key, "cells": cells}
                    comp_path.write_text(json.dumps(comp, separators=(",", ":")))
                    break

    log("== Runs N' Poses walker histograms")
    from scripts.progress_report import rnp_live

    rnp_live_res = rnp_live.collect(repo_root, run_sets)
    (out_dir / "rnp_live.json").write_text(json.dumps(rnp_live_res, separators=(",", ":")))

    log("== assemble")
    data = assemble.build_data(run_sets, state, fes_raw, unc, rnp_fes, rnp_live_res, conv_dirs, conv_status)
    data["fes_comp"] = comp or {"set": None, "cells": {}}
    # Recorded CVs per target, for the page's axis menus (the surfaces themselves are in fes_pairs.json).
    pairs_meta = _load_json(pairs_path, {})
    data["fes_cvs"] = {t: {"cvs": v["cvs"], "default": v["default"]} for t, v in pairs_meta.items()}
    # Tempered rungs: temperatures go into the page; the per-rung surfaces stay in fes_rungs.json.
    rungs_all = _load_json(rungs_path, {"cells": {}})
    data["rungs"] = {"set": rungs_all.get("set"), "cells": {
        t: {m: {k: v for k, v in r.items() if k != "surf"} | {"stops": sorted(int(k) for k in r.get("surf", {}))}
            for m, r in ms.items()} for t, ms in (rungs_all.get("cells") or {}).items()}}
    # Structures behind the basins: built separately (basin_structures.py), included when present.
    basins_path = CODE_ROOT / "outputs/analysis/basin_structures/basins.json"
    data["basins"] = _load_json(basins_path, {"targets": {}})
    # Two-site test (p38α with 4-FPP): built separately (twosite_page.py), included when present.
    data["twosite"] = _load_json(CODE_ROOT / "outputs/analysis/twosite/page.json", {"rows": []})
    # Results parts 1 and 3: pooled coverage and accuracy of the Boltz-2 cells, and ConforNet transfer against sequence
    # distance. Both read analysis outputs; a failure here leaves the part out of the page, it does not stop the build.
    try:
        from scripts.progress_report import result_blocks

        # pinned: paper_results.AGN now names frontier_absolute (absolute axes, key "error"), which this block does not read
        data["agnostic"] = result_blocks.agnostic(CODE_ROOT / "outputs/analysis/convergence_agnostic")
        data["cn_transfer"] = result_blocks.cn_transfer()
    except Exception as exc:  # noqa: BLE001
        log(f"results blocks skipped: {exc!r}")
    # Why each target is in the study (shown above the basin notes).
    data["stories"] = _load_json(Path(__file__).with_name("target_stories.json"), {})
    # Campaign settings of every cell, from the YAML its newest job was launched with.
    log("== campaign configuration")
    from scripts.progress_report import campaign_config

    data["config"] = campaign_config.build(repo_root, run_sets, log=log)
    # Full-extent surfaces go to a file of their own, loaded by the page on demand (artifact size limit).
    # One build directory per page: a page of kind boltz or confornet keeps only its own targets and run sets in the page
    # data and in the files published with it (fes_pairs.json, fes_rungs.json), so it must run on a copy of the caches.
    from scripts.progress_report import page_scope

    page_scope.scope(data, page_kind)
    if page_kind != "full":
        page_scope.scope_file(pairs_path, page_kind)
        page_scope.scope_file(rungs_path, page_kind, nested="cells")
    full = assemble.split_full(data)
    (out_dir / assemble.FULL_PAGE_FILE).write_text(json.dumps(full, separators=(",", ":"), allow_nan=False))
    log(f"wrote {out_dir / assemble.FULL_PAGE_FILE} ({(out_dir / assemble.FULL_PAGE_FILE).stat().st_size} bytes)")
    (out_dir / "data.json").write_text(json.dumps(data, separators=(",", ":"), allow_nan=False))
    # The per-cell surface grids leave the page (artifact size limit); the page fetches them at load.
    cells = {"fes": data.pop("fes", {}), "fes_comp": data.pop("fes_comp", {})}
    (out_dir / assemble.CELLS_PAGE_FILE).write_text(json.dumps(cells, separators=(",", ":"), allow_nan=False))
    log(f"wrote {out_dir / assemble.CELLS_PAGE_FILE} ({(out_dir / assemble.CELLS_PAGE_FILE).stat().st_size} bytes)")
    data["fes_external"] = assemble.CELLS_PAGE_FILE
    page = out_dir / PAGE_NAME
    page.write_text(assemble.render_html(data), encoding="utf-8")
    log(f"wrote {page} ({page.stat().st_size} bytes)")

    from scripts.progress_report.check_page import check

    problems = check(page)
    for p in problems:
        log(f"CHECK: {p}")
    if not problems:
        log("page checks passed")
    return page


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT, help="checkout whose outputs/ and logs/ are read")
    ap.add_argument("--run-sets", type=Path, default=DEFAULT_RUN_SETS)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--skip-convergence", action="store_true", help="reuse <out-dir>/convergence_<key>/summary.json where present")
    ap.add_argument("--skip-fes", action="store_true", help="reuse fes2d.json, fes2d_unc.json and rnp_fes.json from the out-dir")
    ap.add_argument("--skip-composite", action="store_true",
                    help="reuse composite_fes.json (all-rung composite estimators by rung cut) from the out-dir")
    ap.add_argument("--sets", default=None, help="comma-separated run-set keys to build (default: all configured)")
    ap.add_argument("--page", choices=["full", "boltz", "confornet"], default="full",
                    help="page to build: everything (default), the Boltz-2 / Runs N' Poses page, or the ConforNet page. A scoped page "
                         "filters the cache files of --out-dir in place, so --out-dir must be a copy that holds a .page_copy marker file")
    from scripts.progress_report.mbar_weights import add_estimator_args

    add_estimator_args(ap)  # the 2-D FES pass (fes2d.json)
    args = ap.parse_args(argv)
    only = [k for k in (args.sets or "").split(",") if k] or None
    run_sets = load_run_sets(args.run_sets, only)
    if args.page != "full" and not (args.out_dir / ".page_copy").exists():
        log(f"--page {args.page} filters the caches of --out-dir in place; copy them to a fresh directory, touch {args.out_dir}/.page_copy, and use that")
        return 2
    t0 = time.time()
    build(args.repo_root.resolve(), run_sets, args.out_dir, args.skip_convergence, args.skip_fes, args.skip_composite,
          args.page, estimator=args.estimator, normalization=args.normalization, bias_timing=args.bias_timing)
    log(f"done in {time.time() - t0:.0f} s; code from {CODE_ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

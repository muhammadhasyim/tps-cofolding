#!/usr/bin/env python3
"""Local preflight for ablation matrix cells (no Slurm).

Runs fast checks (paths, model registry, MDD native sanity, pixi doctor) for
cells that are not already RUNNING in Slurm. Optional GPU smoke is handled by
``validate_ablation_pending_local.sh``.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import ablation_matrix as ablation_matrix  # noqa: E402

DEFAULT_N_ROUNDS = ablation_matrix.DEFAULT_N_ROUNDS
OUTPUT_ROOT = ablation_matrix.OUTPUT_ROOT
all_cells = ablation_matrix.all_cells
decode_cell = ablation_matrix.decode_cell


def _running_ablation_indices(user: str | None = None) -> set[int]:
    user = user or subprocess.check_output(["whoami"], text=True).strip()
    out = subprocess.check_output(
        ["squeue", "-u", user, "-h", "-o", "%i|%j|%T"],
        text=True,
        cwd=ROOT,
    )
    running: set[int] = set()
    for line in out.splitlines():
        parts = line.split("|", 2)
        if len(parts) < 3:
            continue
        jid, name, state = parts[0], parts[1], parts[2]
        if not name.startswith("ablation") or state != "RUNNING":
            continue
        m = re.match(r"(\d+)_(\d+)$", jid)
        if m:
            running.add(int(m.group(2)))
    return running


def _cell_done(index: int, n_rounds: int = DEFAULT_N_ROUNDS) -> bool:
    cell = decode_cell(index)
    out = ROOT / cell.output_dir
    meta = out / "cell_meta.json"
    if meta.is_file():
        data = json.loads(meta.read_text())
        if data.get("status") == "done":
            return True
    latest = out / "checkpoints" / "LATEST"
    if latest.is_file():
        step = latest.read_text().strip()
        m = re.search(r"step_0*(\d+)", step)
        if m and int(m.group(1)) >= n_rounds:
            return True
    return False


def _mdd_native_ok(target: str) -> tuple[bool, str]:
    if target != "1a9u":
        return True, "skip (not mdd 1a9u)"
    from tps_cofolding.backends.boltz.cache_topology import load_cache_topology_bundle
    from tps_cofolding.evaluation.tps.cv_setup import native_geometry_sanity_check
    from tps_cofolding.paths import repo_root

    root = repo_root()
    try:
        ctb = load_cache_topology_bundle(
            target_name="1a9u",
            yaml_path=root / "data/boltz_yamls/mdd/tps_panel/1a9u.yaml",
            boltz_prep_dir=root / "cache/boltz_prep/mdd",
        )
    except Exception as exc:
        return False, f"cache topology: {exc}"
    npz = root / "cache/bm_targets/mdd/1a9u_native_x1.npz"
    if not npz.is_file():
        return False, "missing 1a9u_native_x1.npz"
    import numpy as np

    native = np.load(npz)["x1"][0].astype(float)
    ok, reason = native_geometry_sanity_check(native, ctb.all_atom_topology)
    return ok, reason or "ok"


def _doctor(pixi_env: str) -> tuple[bool, str]:
    proc = subprocess.run(
        [
            "pixi",
            "run",
            "--frozen",
            "-e",
            pixi_env,
            "python",
            "scripts/doctor.py",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    combined = (proc.stdout or "") + (proc.stderr or "")
    if proc.returncode == 0:
        return True, "ok"
    tail = combined[-2000:]
    return False, tail


def preflight_index(index: int) -> dict[str, object]:
    cell = decode_cell(index)
    yaml_path = ROOT / cell.yaml_path
    row: dict[str, object] = {
        "index": index,
        "label": cell.label,
        "target": cell.target,
        "method": cell.method,
        "pixi_env": cell.pixi_env,
        "model_id": cell.model_id,
        "ok": True,
        "errors": [],
    }
    if not yaml_path.is_file():
        row["ok"] = False
        row["errors"].append(f"missing YAML {cell.yaml_path}")
    if cell.query_json:
        qp = ROOT / cell.query_json
        if not qp.is_file():
            row["ok"] = False
            row["errors"].append(f"missing query JSON {cell.query_json}")

    from tps_cofolding.config.model_registry import get_model

    try:
        get_model(cell.model_id)
    except KeyError as exc:
        row["ok"] = False
        row["errors"].append(f"model registry: {exc}")

    ok_native, native_msg = _mdd_native_ok(cell.target)
    row["mdd_native"] = native_msg
    if not ok_native:
        row["ok"] = False
        row["errors"].append(f"mdd native: {native_msg}")

    ok_doc, doc_msg = _doctor(cell.pixi_env)
    row["doctor"] = "ok" if ok_doc else "fail"
    if not ok_doc:
        row["ok"] = False
        row["errors"].append(f"doctor: {doc_msg}")

    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--indices",
        type=int,
        nargs="*",
        help="Cell indices (default: all not RUNNING and not done)",
    )
    parser.add_argument(
        "--include-running",
        action="store_true",
        help="Also check cells that are RUNNING in Slurm",
    )
    parser.add_argument(
        "--include-done",
        action="store_true",
        help="Also check cells already at n_rounds",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=ROOT / "logs/local/ablation_validate/preflight.json",
    )
    args = parser.parse_args()

    running = _running_ablation_indices()
    if args.indices:
        indices = list(args.indices)
    else:
        indices = []
        for cell in all_cells():
            if not args.include_done and _cell_done(cell.index):
                continue
            if not args.include_running and cell.index in running:
                continue
            indices.append(cell.index)

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, object]] = []
    failed = 0
    for idx in indices:
        print(f"[preflight] index={idx} ...", flush=True)
        row = preflight_index(idx)
        results.append(row)
        status = "OK" if row["ok"] else "FAIL"
        print(f"  {status} {row['label']}", flush=True)
        if not row["ok"]:
            failed += 1
            for err in row["errors"]:
                print(f"    - {err}", file=sys.stderr)

    summary = {
        "n_checked": len(results),
        "n_failed": failed,
        "running_skipped": sorted(running),
        "results": results,
    }
    args.json_out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {args.json_out} ({failed}/{len(results)} failed)")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Merge the current Lambda state onto the LATEST published progress page (never onto an older copy).

    merge_page.sh <latest_saved_page.html> [out.html]

Input is the file that `Artifact read` saved for the live version. Only `data["lambda"]` is replaced,
the Lambda-patches are (re)applied if missing, and a cell that runs on Lambda loses a stale "queued"
state. Every other field of the page data is asserted unchanged. The output is the page body without
the serving wrapper, ready for `Artifact publish`.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "scripts" / "lambda")]

from page_patches import apply_all  # noqa: E402
from scripts.progress_report.assemble import lambda_plan  # noqa: E402
from scripts.progress_report.check_page import check  # noqa: E402


def main() -> int:
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "logs" / "lambda" / "page_out.html"
    page = src.read_text(encoding="utf-8")
    m = re.search(r'(<script id="data" type="application/json">)(.*?)(</script>)', page, re.S)
    if not m:
        print("ERROR: no data block in the input page"); return 2
    data = json.loads(m.group(2).replace("<\\/", "</"))
    keep = {k: json.dumps(v, sort_keys=True) for k, v in data.items() if k not in ("lambda", "cells")}
    data["lambda"] = lambda_plan()
    # A cell on Lambda is not queued on Slurm. Match on the cell's own run set plus target/method, never on the
    # suffix alone: ablation_5x11_af3_nofreeze/1a9u/opes_explore must not touch the frozen af3 cell 1a9u/opes_explore.
    running = {(c["set"], c["id"].split("/", 1)[1]) for c in data["lambda"]["cells"] if c.get("running") and c.get("set")}
    fixed = []
    for set_key, key in sorted(running):
        cell = data["cells"].get(set_key, {}).get(key)
        if cell and cell.get("state") != "running":
            cell["state"] = "running"; cell["exists"] = True; fixed.append(f"{set_key}:{key}")
    assert all(keep[k] == json.dumps(data[k], sort_keys=True) for k in keep), "merge changed a field it must not touch"
    blob = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    out = apply_all(page[: m.start(2)] + blob + page[m.end(2):])
    tmp = dst.with_suffix(".check.html"); tmp.write_text(out, encoding="utf-8")
    problems = check(tmp); tmp.unlink()
    if problems:
        print("ERROR: page checks failed:", problems); return 3
    core = out[out.index("<title>"):] if "<title>" in out else out
    core = core.rstrip()
    if core.endswith("</body></html>"):
        core = core[: -len("</body></html>")]
    dst.parent.mkdir(parents=True, exist_ok=True); dst.write_text(core, encoding="utf-8")
    hosts = data["lambda"].get("hosts", [])
    n_running = sum(1 for c in data["lambda"]["cells"] if c.get("running"))
    print(f"OK file={dst} running_on_lambda={n_running} hosts={len(hosts)} stale_queued_fixed={fixed} bytes={len(core)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

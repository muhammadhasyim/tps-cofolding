"""Static checks of a built page: the data parses, the script parses, every id the script uses exists."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


def check(html_path: Path) -> list[str]:
    """Problems found in the built page (empty list when it looks sound)."""
    problems: list[str] = []
    html = Path(html_path).read_text(encoding="utf-8")
    m = re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S)
    if not m:
        return ["no data script"]
    try:
        json.loads(m.group(1).replace("<\\/", "</"))
    except ValueError as exc:
        problems.append(f"data JSON does not parse: {exc}")
    scripts = re.findall(r"<script>(.*?)</script>", html, re.S)
    if not scripts:
        return problems + ["no page script"]
    js = scripts[-1]
    ids = set(re.findall(r'id="([^"]+)"', html))
    # ids of blocks the template drops on this page (the other page's sections) are looked up by `$()` and tolerated
    from scripts.progress_report.assemble import TEMPLATE

    ids |= set(re.findall(r'id="([^"]+)"', Path(TEMPLATE).read_text(encoding="utf-8")))
    used = set(re.findall(r"\$\('([^']+)'\)", js))
    missing = sorted(used - ids)
    if missing:
        problems.append(f"ids used by the script but missing from the page: {missing}")
    node = shutil.which("node") or (str(Path.home() / ".pixi/bin/node") if (Path.home() / ".pixi/bin/node").is_file() else None)
    if node:
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "page.js"
            f.write_text(js, encoding="utf-8")
            r = subprocess.run([node, "--check", str(f)], capture_output=True, text=True)
            if r.returncode != 0:
                problems.append(f"node --check failed: {r.stderr[:500]}")
    return problems

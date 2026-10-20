#!/usr/bin/env python
"""Split the progress page into two artifacts: the Boltz-2 / Runs N' Poses study and the ConforNet transfer study.

``kind`` is ``full`` (everything, as before), ``boltz`` (the page without ConforNet) or ``confornet`` (only the six
ConforNet targets and their run sets). ``scope(data, kind)`` filters the page data in place by target and run set;
``scope_file`` filters a per-target JSON file of the build directory (fes_pairs.json, fes_rungs.json) so a page's
published files hold only its own targets. The template drops the blocks that belong to the other page
(``assemble.render_html``).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

KINDS = ("full", "boltz", "confornet")
CONFORNET_TARGETS = ("PF0708", "OCC_13226", "TSIB_1728", "TM_1701", "mdfA", "ptsG")
#: Run sets that belong to the ConforNet page; everything else belongs to the Boltz-2 page.
CONFORNET_SETS = ("af3", "af3_cn1", "of3_vanilla")
BOLTZ_ONLY_SETS = ("af3_nofreeze", "eftu_switch", "antibody")
#: Keys of the page data that belong to one page only: (key, empty value on the other page).
BOLTZ_ONLY_KEYS = (("findings", []), ("s3text", []), ("agnostic", {}), ("twosite", {"rows": []}))
CONFORNET_ONLY_KEYS = (("s2text", []), ("cn_transfer", {}))


def keep_target(t: str, kind: str) -> bool:
    if kind == "full":
        return True
    return (t in CONFORNET_TARGETS) if kind == "confornet" else (t not in CONFORNET_TARGETS)


def keep_set(key: str, kind: str) -> bool:
    if kind == "full":
        return True
    if kind == "confornet":
        return key in CONFORNET_SETS
    return key not in ("af3_cn1", "of3_vanilla")


def _by_target(d: dict, kind: str) -> dict:
    return {t: v for t, v in d.items() if keep_target(t, kind)}


def _cell_key_target(k: str) -> str:
    return k.split("/")[0]


def scope(data: dict[str, Any], kind: str) -> dict[str, Any]:
    if kind not in KINDS:
        raise ValueError(f"unknown page kind {kind!r}")
    data["page"] = {"kind": kind}
    if kind == "full":
        return data
    data["sets"] = [s for s in data.get("sets", []) if keep_set(s["key"], kind)]
    for key in ("cells", "rnp_state", "conv_status", "df_series", "summary", "rnp"):
        if isinstance(data.get(key), dict):
            data[key] = {k: v for k, v in data[key].items() if keep_set(k, kind)}
    for sk, cells in list(data.get("cells", {}).items()):
        data["cells"][sk] = {k: v for k, v in cells.items() if keep_target(_cell_key_target(k), kind)}
    for sk, rows in list(data.get("summary", {}).items()):
        data["summary"][sk] = [r for r in rows if keep_target(r.get("target", ""), kind)]
    for key in ("fes", "fes_cvs", "stories"):
        if isinstance(data.get(key), dict):
            data[key] = _by_target(data[key], kind)
    for key in ("fes_comp", "rungs"):
        if isinstance(data.get(key), dict) and isinstance(data[key].get("cells"), dict):
            data[key] = dict(data[key], cells=_by_target(data[key]["cells"], kind))
    if isinstance(data.get("basins"), dict) and isinstance(data["basins"].get("targets"), dict):
        data["basins"] = dict(data["basins"], targets=_by_target(data["basins"]["targets"], kind))
    if isinstance(data.get("config"), dict) and isinstance(data["config"].get("cells"), list):
        data["config"] = dict(data["config"], cells=[c for c in data["config"]["cells"] if keep_target(c.get("target", ""), kind)])
    if isinstance(data.get("lambda"), dict) and isinstance(data["lambda"].get("cells"), list):
        data["lambda"] = dict(data["lambda"], cells=[c for c in data["lambda"]["cells"] if keep_target(c.get("target", ""), kind)])
    if kind == "confornet":
        for key, empty in BOLTZ_ONLY_KEYS:
            data[key] = json.loads(json.dumps(empty))
        data["rnp_running"] = 0
        data["days_to_figures"] = 0
    else:
        for key, empty in CONFORNET_ONLY_KEYS:
            data[key] = json.loads(json.dumps(empty))
        data["of3p_round_range"] = "–"
    return data


def scope_file(path: Path, kind: str, nested: str | None = None) -> bool:
    """Filter a JSON file keyed by target in place (``nested``: the key whose value is the target dict, e.g. 'cells')."""
    if kind == "full" or not path.is_file():
        return False
    doc = json.loads(path.read_text())
    if nested:
        if isinstance(doc.get(nested), dict):
            doc[nested] = _by_target(doc[nested], kind)
    else:
        doc = _by_target(doc, kind)
    path.write_text(json.dumps(doc, separators=(",", ":"), allow_nan=False))
    return True


def scope_page_file(path: Path, kind: str) -> None:
    """Filter the Lambda cells in the data block of a finished page file (``merge_page.py`` puts the whole plan back)."""
    import re

    if kind == "full":
        return
    page = path.read_text(encoding="utf-8")
    m = re.search(r'(<script id="data" type="application/json">)(.*?)(</script>)', page, re.S)
    if not m:
        raise ValueError(f"no data block in {path}")
    data = json.loads(m.group(2).replace("<\\/", "</"))
    lam = data.get("lambda")
    if isinstance(lam, dict) and isinstance(lam.get("cells"), list):
        lam["cells"] = [c for c in lam["cells"] if keep_target(c.get("target", ""), kind)]
    blob = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    path.write_text(page[: m.start(2)] + blob + page[m.end(2):], encoding="utf-8")

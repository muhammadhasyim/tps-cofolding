"""Generate unified-shooting campaign definitions under ``reproduce/campaigns_unified``.

Clones the active Boltz-2 cells of ``reproduce/index.yaml`` (the 53 analysed TPS/OPES/composite cells, the 2
previously unanalysed ``p38a_apo`` OPES cells completing the 40-cell 8x5 comparison matrix, and the 13 shooting-
invariant ``iid`` baselines), leaving ``reproduce/campaigns`` untouched. On every non-``iid`` cell, updates only the
three unified-shooting parameters under ``study``:

* ``study.shoot_p_zero: 0.02``
* ``study.independent_shoot_index: true``
* ``study.pcn.augmentation: pcn``
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Any

import yaml

from .common import CAMPAIGNS, ROOT, read_yaml, write_plain_yaml

UNIFIED_OUT = ROOT / "reproduce" / "campaigns_unified"
SKIPPED_CASES = frozenset({"activation"})
SKIPPED_TARGETS = frozenset({"eftu_swing"})


def _upgrade_to_unified(doc: dict[str, Any], *, method: str) -> dict[str, Any]:
    out = copy.deepcopy(doc)
    if method == "iid":
        return out
    study = dict(out.get("study") or {})
    study["shoot_p_zero"] = 0.02
    study["independent_shoot_index"] = True
    pcn = dict(study.get("pcn") or {})
    pcn["augmentation"] = "pcn"
    study["pcn"] = pcn
    out["study"] = study
    return out


def _assert_only_unified_diff(orig: dict[str, Any], upgraded: dict[str, Any], *, method: str, rel: str) -> None:
    if method == "iid":
        if orig != upgraded:
            raise AssertionError(f"iid campaign {rel} unexpectedly changed")
        return
    check_orig = copy.deepcopy(orig)
    check_upg = copy.deepcopy(upgraded)
    for d in (check_orig, check_upg):
        st = d.get("study") or {}
        st.pop("shoot_p_zero", None)
        st.pop("independent_shoot_index", None)
        pcn = st.get("pcn") or {}
        pcn.pop("augmentation", None)
    if check_orig != check_upg:
        raise AssertionError(f"Non-shooting keys changed in {rel}")
    st_u = upgraded["study"]
    if st_u["shoot_p_zero"] != 0.02 or st_u["independent_shoot_index"] is not True:
        raise AssertionError(f"Unified shoot_index settings missing in {rel}")
    if st_u["pcn"]["augmentation"] != "pcn":
        raise AssertionError(f"Unified pcn.augmentation!='pcn' in {rel}")


def run(out_root: Path = UNIFIED_OUT, *, campaigns: Path = CAMPAIGNS) -> list[Path]:
    index_path = ROOT / "reproduce" / "index.yaml"
    cells = yaml.safe_load(index_path.read_text(encoding="utf-8"))["cells"]
    written: list[Path] = []
    n_tps = 0
    n_iid = 0
    for cell in cells:
        case = str(cell["case"])
        target = str(cell["target"])
        method = str(cell["method"])
        if case in SKIPPED_CASES or target in SKIPPED_TARGETS:
            continue
        rel = Path(str(cell["campaign"])).relative_to("reproduce/campaigns")
        src_path = Path(campaigns) / rel
        orig_text = src_path.read_text(encoding="utf-8")
        header_lines = [line for line in orig_text.splitlines(keepends=True) if line.startswith("#")]
        header = "".join(header_lines)
        if method != "iid":
            header += "# Unified shooting protocol: shoot_p_zero=0.02, independent_shoot_index=true, pcn.augmentation=pcn\n"
            n_tps += 1
        else:
            n_iid += 1
        orig_doc = read_yaml(src_path)
        upgraded = _upgrade_to_unified(orig_doc, method=method)
        _assert_only_unified_diff(orig_doc, upgraded, method=method, rel=str(rel))
        dst_path = Path(out_root) / rel
        write_plain_yaml(dst_path, header, upgraded)
        written.append(dst_path)
    if n_tps != 55 or n_iid != 13:
        raise AssertionError(f"Expected 55 TPS cells and 13 iid cells, got n_tps={n_tps}, n_iid={n_iid}")
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=UNIFIED_OUT, help="Destination directory for unified campaigns")
    args = ap.parse_args(argv)
    paths = run(args.out)
    print(f"Wrote {len(paths)} unified campaign files (55 TPS + 13 iid) under {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

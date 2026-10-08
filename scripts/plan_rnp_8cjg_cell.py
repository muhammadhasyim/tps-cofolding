#!/usr/bin/env python3
"""Stamp the tilt composite cell for Runs N' Poses 8CJG-UV3 (7-bromotryptophan in a flavoprotein).

8CJG has 5,462 live atoms, so the standard ladder (hot end s = -0.2, 1 nat per rung, ``plan_tilt_ladders.py``)
needs 157 rungs; the cell has 148 walkers and the base group would be negative. The ladder here keeps the hot
end and spaces the rungs 1.3 nat apart: 137 rungs, a 12-walker base group. It lives in its own script so the
two existing Runs N' Poses cells and the ablation composites are not regenerated.

    pixi run python scripts/plan_rnp_8cjg_cell.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src")]

NAME = "rnp_8cjg_uv3"
REAL_ATOMS = 5462  # cache/xtal_refs/rnp_8cjg_uv3/summary.json: n_live
SHIFT_MAX, TARGET_KL, TOTAL_WALKERS = -0.2, 1.3, 148


def _module(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ptl, ctc, rnp = _module("plan_tilt_ladders"), _module("compose_tilt_composites"), _module("generate_rnp_duality_campaigns")
    plan = json.loads(ptl.PLAN_PATH.read_text())
    q = ptl.fit_q_per_dof(plan, ptl.PILOT_DOF)
    shifts = ptl.ladder_shifts(q_per_dof=q, dof=3.0 * REAL_ATOMS, shift_max=SHIFT_MAX, target_kl=TARGET_KL)
    mek1_src = yaml.safe_load(ptl.composite_source("mek1", "metad").read_text())
    mek1_shifts = [float(v) - 1.0 for v in plan["targets"]["mek1_fzc"]["score_scale"]]
    template = ctc.compose(mek1_src, mek1_shifts, kernel="metad", total_walkers=TOTAL_WALKERS)
    doc = ptl._rnp_cell(rnp, ctc, NAME, template, shifts)
    problems = ctc.check(doc, TOTAL_WALKERS)
    if problems:
        raise SystemExit("; ".join(problems))
    path = ptl.RNP_OUT_DIR / f"{doc['name']}.yaml"
    header = rnp.HEADER.format(role=rnp.SYSTEMS[NAME]["role"], method="OPES composite MetaD") + (
        f"# Tilt ladder prefix_velocity, {len(shifts)} rungs to shift {shifts[-1]:.3f} from Q = {q:.1f} x {3 * REAL_ATOMS} dof at "
        f"{TARGET_KL:g} nat/rung (1 nat/rung would need 157 rungs, more than the {TOTAL_WALKERS} walkers); base group "
        f"{doc['replicas']['configs'][0]['n_walkers']} walkers (plan_rnp_8cjg_cell.py).\n"
    )
    path.write_text(header + yaml.safe_dump(doc, sort_keys=False))
    print(f"wrote {path.relative_to(REPO)}: {len(shifts)} rungs, base group {doc['replicas']['configs'][0]['n_walkers']}, hot end {shifts[-1]:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

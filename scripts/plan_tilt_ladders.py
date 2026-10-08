#!/usr/bin/env python3
"""Tilt ladders for the targets the pilot did not run, from ``Q ~ q_per_dof x dof``.

The af3 pilot measured the path quadratic ``Q`` of the ``prefix_velocity``
direction on chignolin (1.66e4, 228 dof) and mek1 (6.12e5, 8277 dof): the
same 73 per degree of freedom on both. A tilt ladder to shift ``s`` at
``target_kl`` nats per rung needs ``rungs_for_shift(Q, s, kl)`` rungs, so
every other target's ladder follows from its real-atom count. This stamps
those ladders into the Algorithm 18 composite cells of the ablation (Boltz-2
and ConforNet targets) and into the Runs N' Poses cells, the way
``scripts/compose_tilt_composites.py`` does for the two pilot targets.

Writes ``ladder_plan_by_dof.json`` beside the pilot's ``ladder_plan.json``,
the composites to ``data/campaigns/studies/ablation_5x11_tilt/`` and the
Runs N' Poses cells to ``data/campaigns/studies/rnp_duality_tilt/``. It
submits nothing. The ConforNet and Runs N' Poses ladders rest on the
chignolin/mek1 rule and are provisional until their first rounds report the
swap acceptance.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from ablation_5x11_campaigns import write_campaign_yaml  # noqa: E402
from ablation_matrix import TARGET_SLUGS  # noqa: E402
from tps_cofolding.evaluation.tps.thermometry import rungs_for_shift  # noqa: E402

STUDIES = REPO / "data" / "campaigns" / "studies"
PLAN_PATH = STUDIES / "thermal_ladder_tilt" / "ladder_plan.json"
OUT_DIR = STUDIES / "ablation_5x11_tilt"
RNP_OUT_DIR = STUDIES / "rnp_duality_tilt"
PLAN_OUT = STUDIES / "thermal_ladder_tilt" / "ladder_plan_by_dof.json"
TOTAL_WALKERS = 148

#: Real (non-padding) atoms of each sampled system, from its processed structure.
REAL_ATOMS: dict[str, int] = {
    "chignolin": 76,
    "mek1_fzc": 2759,
    "1a9u": 2860,
    "kinase": 3629,
    "cryptic": 3127,
    "PF0708": 3460,
    "OCC_13226": 3453,
    "TSIB_1728": 3451,
    "TM_1701": 3520,
    "mdfA": 2947,
    "ptsG": 3402,
    "rnp_8a3a_kyr": 1303,
    "rnp_8c3u_t9c": 1253,
}
#: Pilot targets (ladders planned from their own measured Q by the ladder generator).
PILOT_DOF = {"chignolin": 3.0 * REAL_ATOMS["chignolin"], "mek1_fzc": 3.0 * REAL_ATOMS["mek1_fzc"]}
#: Ablation targets whose composites are stamped here (slug as in ablation_matrix).
PLANNED_TARGETS = ("1a9u", "kinase", "cryptic", "PF0708", "OCC_13226", "TSIB_1728", "TM_1701", "mdfA", "ptsG")
RNP_SYSTEMS = ("rnp_8a3a_kyr", "rnp_8c3u_t9c")
KERNELS = ("metad", "explore")


def _module(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def fit_q_per_dof(plan: dict[str, Any], dof_by_target: dict[str, float]) -> float:
    """Mean of ``Q / dof`` over the pilot targets of ``ladder_plan.json``."""
    ratios = [
        float(rec["quadratic"]) / float(dof_by_target[target])
        for target, rec in plan["targets"].items()
        if target in dof_by_target and rec.get("quadratic")
    ]
    if not ratios:
        raise ValueError("the ladder plan holds no pilot target with a path quadratic")
    return sum(ratios) / len(ratios)


def ladder_shifts(*, q_per_dof: float, dof: float, shift_max: float, target_kl: float) -> list[float]:
    """Rung shifts from 0 to ``shift_max``, ``rungs_for_shift`` of them."""
    n = rungs_for_shift(q_per_dof * dof, shift=shift_max, target_kl=target_kl)
    return [float(shift_max) * i / max(n - 1, 1) for i in range(n)]


def composite_source(target: str, kernel: str) -> Path:
    return STUDIES / "ablation_5x11" / f"oneopes_{TARGET_SLUGS[target]}_opes_composite_pt_{kernel}.yaml"


def composite_name(target: str, kernel: str) -> str:
    return f"oneopes_{TARGET_SLUGS[target]}_opes_composite_pt_{kernel}_tilt.yaml"


def _rnp_cell(rnp, ctc, name: str, template: dict[str, Any], shifts: list[float]) -> dict[str, Any]:
    """A Runs N' Poses cell on the mek1 tilt composite template, with its own ladder."""
    doc = rnp.build(name, rnp.SYSTEMS[name]["seed"], template)
    kbt = float(doc["replicas"]["configs"][0]["kbt"])
    configs = [{"kbt": kbt, "score_scale": round(1.0 + s, 8), "bias_scale": 1.0} for s in shifts]
    configs[0]["n_walkers"] = TOTAL_WALKERS - (len(shifts) - 1)
    doc["replicas"]["configs"] = configs
    doc["adjoint_sde"]["tempering_direction"] = "prefix_velocity"
    # The same stamp as the ablation composites: without it the hot rungs carry
    # no multithermal_temp_max and opes_composite refuses the campaign at launch.
    return ctc.stamp_composite_ladder(doc, kernel_method="opes_metad")


def run(
    *,
    plan_path: Path = PLAN_PATH,
    out_dir: Path = OUT_DIR,
    rnp_out_dir: Path = RNP_OUT_DIR,
    plan_out: Path = PLAN_OUT,
    total_walkers: int = TOTAL_WALKERS,
) -> list[Path]:
    plan = json.loads(Path(plan_path).read_text())
    shift_max = float(plan.get("shift_max", -0.2))
    target_kl = float(plan.get("target_kl", 1.0))
    q_per_dof = fit_q_per_dof(plan, PILOT_DOF)
    ctc = _module("compose_tilt_composites")
    rnp = _module("generate_rnp_duality_campaigns")

    by_dof: dict[str, Any] = {}
    written: list[Path] = []
    for target in PLANNED_TARGETS + RNP_SYSTEMS:
        dof = 3.0 * REAL_ATOMS[target]
        shifts = ladder_shifts(q_per_dof=q_per_dof, dof=dof, shift_max=shift_max, target_kl=target_kl)
        by_dof[target] = {
            "real_atoms": REAL_ATOMS[target],
            "dof": dof,
            "quadratic": q_per_dof * dof,
            "shift_max": shift_max,
            "n_rungs": len(shifts),
            "score_scale": [round(1.0 + s, 8) for s in shifts],
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    for target in PLANNED_TARGETS:
        shifts = [v - 1.0 for v in by_dof[target]["score_scale"]]
        for kernel in KERNELS:
            src = yaml.safe_load(composite_source(target, kernel).read_text())
            doc = ctc.compose(src, shifts, kernel=kernel, total_walkers=total_walkers)
            problems = ctc.check(doc, total_walkers)
            if problems:
                raise SystemExit(f"{target}/{kernel}: " + "; ".join(problems))
            path = out_dir / composite_name(target, kernel)
            header = (
                "# Auto-generated by scripts/plan_tilt_ladders.py\n"
                f"# {target} composite_{kernel}: tilt ladder prefix_velocity, {len(shifts)} rungs to shift "
                f"{shifts[-1]:.3f} from Q = {q_per_dof:.1f} x {by_dof[target]['dof']:.0f} dof at {target_kl:g} nat/rung; "
                f"base group {doc['replicas']['configs'][0]['n_walkers']} walkers. Provisional until the\n"
                "# first rounds report the swap acceptance (the rule is fitted on chignolin and mek1).\n"
            )
            write_campaign_yaml(path, header, doc)
            written.append(path)

    # Runs N' Poses from the mek1 tilt composite (metad) as its template.
    mek1_src = yaml.safe_load(composite_source("mek1", "metad").read_text()) if "mek1" in TARGET_SLUGS else None
    if mek1_src is None:
        raise SystemExit("no mek1 composite source for the Runs N' Poses template")
    mek1_shifts = [float(v) - 1.0 for v in plan["targets"]["mek1_fzc"]["score_scale"]]
    template = ctc.compose(mek1_src, mek1_shifts, kernel="metad", total_walkers=total_walkers)
    rnp_out_dir.mkdir(parents=True, exist_ok=True)
    for name in RNP_SYSTEMS:
        shifts = [v - 1.0 for v in by_dof[name]["score_scale"]]
        doc = _rnp_cell(rnp, ctc, name, template, shifts)
        path = rnp_out_dir / f"{doc['name']}.yaml"
        header = rnp.HEADER.format(role=rnp.SYSTEMS[name]["role"], method="OPES composite MetaD") + (
            f"# Tilt ladder prefix_velocity, {len(shifts)} rungs to shift {shifts[-1]:.3f} from "
            f"Q = {q_per_dof:.1f} x {by_dof[name]['dof']:.0f} dof at {target_kl:g} nat/rung (plan_tilt_ladders.py).\n"
        )
        path.write_text(header + yaml.safe_dump(doc, sort_keys=False))
        written.append(path)

    plan_out.parent.mkdir(parents=True, exist_ok=True)
    plan_out.write_text(
        json.dumps(
            {
                "source_plan": str(plan_path),
                "q_per_dof": q_per_dof,
                "pilot_dof": PILOT_DOF,
                "shift_max": shift_max,
                "target_kl": target_kl,
                "total_walkers": total_walkers,
                "targets": by_dof,
            },
            indent=1,
        )
        + "\n",
    )
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", type=Path, default=PLAN_PATH)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--rnp-out", type=Path, default=RNP_OUT_DIR)
    ap.add_argument("--plan-out", type=Path, default=PLAN_OUT)
    args = ap.parse_args(argv)
    written = run(plan_path=args.plan, out_dir=args.out, rnp_out_dir=args.rnp_out, plan_out=args.plan_out)
    plan = json.loads(args.plan_out.read_text())
    print(f"q_per_dof = {plan['q_per_dof']:.2f}")
    for target, rec in plan["targets"].items():
        print(f"  {target:14s} {rec['real_atoms']:5d} atoms  {rec['n_rungs']:4d} rungs to shift {rec['shift_max']:+.2f}")
    for path in written:
        print("wrote", path.relative_to(REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

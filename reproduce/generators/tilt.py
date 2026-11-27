"""The composite cells of the matrix: composite MetaD and composite Explore on tilt ladders.

Writes, into ``<out>/matrix/``, ``oneopes_<slug>_opes_composite_pt_{metad,explore}_tilt.yaml`` for the five Boltz-2
targets. Each cell is the target's 139-replica composite cell (``matrix.composite_cell``) with its ladder replaced
by a tilt ladder in the ``prefix_velocity`` direction: replica ``i`` has ``score_scale = 1 + s_i``, from ``s = 0`` to
the hottest shift ``-0.2``, one walker on each tempered replica and the other walkers of the 148 on replica 0.

* chignolin and MAP2K1, the two targets of the pilot, take the ladders the pilot measured (``score_scale`` of
  ``ladder_plan.json``);
* p38alpha, Src and EF-Tu take ``n`` evenly spaced shifts, with ``n`` the number of replicas that keeps
  neighbours 1 nat apart for a path quadratic ``Q = q x dof``, ``q`` the mean ``Q / dof`` of the two pilot
  targets and ``dof`` three times the target's real atoms.

The composite MetaD cell of EF-Tu also records the domain-swing CVs (``rmsd_to_gtp_form``, ``rmsd_to_gdp_form``),
which were added to the released file by hand on 5 Oct 2026; :func:`add_swing_dump_cvs` repeats that edit.
With ``--plan-out`` the ladder of every target planned from ``Q / dof`` is also written as JSON (the released
``reproduce/inputs/tables/ladder_plan_by_dof.json``).

This is ``scripts/compose_tilt_composites.py`` and ``scripts/plan_tilt_ladders.py`` of the working repository
(commit 2250fa4). The header comments keep the names those scripts wrote, so the regenerated files equal the
released ones.

    python -m reproduce.generators.tilt --out reproduce/campaigns
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from reproduce.generators import common as c
from reproduce.generators import matrix

#: Real (unpadded) atoms of each sampled system, from its processed structure.
REAL_ATOMS: dict[str, int] = {
    "chignolin": 76, "mek1_fzc": 2759, "1a9u": 2860, "kinase": 3629, "cryptic": 3127,
    "rnp_8a3a_kyr": 1303, "rnp_8c3u_t9c": 1253,
}
#: Degrees of freedom of the two pilot targets, whose measured ``Q`` fixes ``Q / dof``.
PILOT_DOF = {"chignolin": 3.0 * REAL_ATOMS["chignolin"], "mek1_fzc": 3.0 * REAL_ATOMS["mek1_fzc"]}
PILOT_TARGETS = {"chignolin": "chignolin", "mek1_fzc": "mek1"}
PLANNED_TARGETS = ("1a9u", "kinase", "cryptic")
#: Targets of ``ladder_plan_by_dof.json``, in its order.
PLAN_TARGETS = PLANNED_TARGETS + ("rnp_8a3a_kyr", "rnp_8c3u_t9c")
KERNELS = ("metad", "explore")
VALIDATION = "data/campaigns/studies/thermal_ladder_tilt/oneopes_{target}_thermal_validation.yaml"
#: The EF-Tu domain-swing frame (``cryptic_domain_swing.json`` of the reference build): domains II+III superposed,
#: domain I read, live numbering.
DOMAIN_SWING = {"align": [[211, 403]], "measure": [[1, 210]]}
SWING_HEADER = (
    "# EF-Tu domain swing (5 Oct 2026): rmsd_to_gtp_form (1EXM) / rmsd_to_gdp_form (1TUI) superpose on domains\n"
    "# II+III and read domain I. Dump only, and only on the MetaD-kernel cells, which restart from round 0;\n"
    "# the other cryptic cells resume and get these values from their saved structures instead.\n"
)


def load_plan(tables: Path) -> dict[str, Any]:
    return json.loads((Path(tables) / "ladder_plan.json").read_text())


def plan_by_dof(plan: dict[str, Any], targets=PLAN_TARGETS) -> dict[str, Any]:
    """Ladder of each target from ``Q = q x dof`` (the ``targets`` of ``ladder_plan_by_dof.json``)."""
    shift_max = float(plan.get("shift_max", -0.2))
    target_kl = float(plan.get("target_kl", 1.0))
    q = c.fit_q_per_dof(plan, PILOT_DOF)
    out: dict[str, Any] = {}
    for target in targets:
        dof = 3.0 * REAL_ATOMS[target]
        shifts = c.ladder_shifts(q_per_dof=q, dof=dof, shift_max=shift_max, target_kl=target_kl)
        out[target] = {
            "real_atoms": REAL_ATOMS[target], "dof": dof, "quadratic": q * dof, "shift_max": shift_max,
            "n_rungs": len(shifts), "score_scale": [round(1.0 + s, 8) for s in shifts],
        }
    return out


def add_swing_dump_cvs(doc: dict[str, Any]) -> dict[str, Any]:
    """Record ``rmsd_to_gtp_form`` and ``rmsd_to_gdp_form`` (dump only) on an EF-Tu cell."""
    align = [list(r) for r in DOMAIN_SWING["align"]]
    measure = [list(r) for r in DOMAIN_SWING["measure"]]
    st = doc["study"]
    for state, npz in (("gtp_form", "cryptic_apo"), ("gdp_form", "cryptic_gdp_form")):
        st["reference_states"][state] = {"native_x1_npz": f"{c.BM_TARGETS}/pilot/{npz}_native_x1.npz",
                                         "align_residues": align, "measure_residues": measure, "atoms": "CA"}
    fes = st["fes"]
    for key, value in (("dump_cvs", None), ("dump_grid_min", 0.0), ("dump_grid_max", 4.0), ("dump_n_bins", 32),
                       ("dump_sigma", 0.1)):
        fes[key] += ["rmsd_to_gtp_form", "rmsd_to_gdp_form"] if value is None else [value, value]
    return doc


def cells(*, tables: Path = c.TABLES, templates: Path = c.TEMPLATES) -> list[tuple[str, str, dict]]:
    """``(file name, header, campaign)`` of the ten tilt cells."""
    plan = load_plan(tables)
    out: list[tuple[str, str, dict]] = []
    for target, system in PILOT_TARGETS.items():
        shifts = [float(v) - 1.0 for v in plan["targets"][target]["score_scale"]]
        for kernel in KERNELS:
            src = matrix.composite_cell(system, kernel, tables=tables, templates=templates)
            doc = c.compose_tilt(src, shifts, kernel=kernel)
            problems = c.check_tilt(doc)
            if problems:
                raise SystemExit(f"{target}/{kernel}: " + "; ".join(problems))
            header = (
                "# Auto-generated by scripts/compose_tilt_composites.py\n"
                f"# {target} composite_{kernel}: tilt ladder prefix_velocity, {len(shifts)} rungs to "
                f"shift {shifts[-1]:.3f}, base group {doc['replicas']['configs'][0]['n_walkers']} walkers.\n"
                f"# Ladder source: {VALIDATION.format(target=target)}\n"
            )
            out.append((f"oneopes_{target}_opes_composite_pt_{kernel}_tilt.yaml", header, doc))
    q = c.fit_q_per_dof(plan, PILOT_DOF)
    target_kl = float(plan.get("target_kl", 1.0))
    by_dof = plan_by_dof(plan, PLANNED_TARGETS)
    for target in PLANNED_TARGETS:
        shifts = [v - 1.0 for v in by_dof[target]["score_scale"]]
        for kernel in KERNELS:
            src = matrix.composite_cell(target, kernel, tables=tables, templates=templates)
            doc = c.compose_tilt(src, shifts, kernel=kernel)
            problems = c.check_tilt(doc)
            if problems:
                raise SystemExit(f"{target}/{kernel}: " + "; ".join(problems))
            header = (
                "# Auto-generated by scripts/plan_tilt_ladders.py\n"
                f"# {target} composite_{kernel}: tilt ladder prefix_velocity, {len(shifts)} rungs to shift "
                f"{shifts[-1]:.3f} from Q = {q:.1f} x {by_dof[target]['dof']:.0f} dof at {target_kl:g} nat/rung; "
                f"base group {doc['replicas']['configs'][0]['n_walkers']} walkers. Provisional until the\n"
                "# first rounds report the swap acceptance (the rule is fitted on chignolin and mek1).\n"
            )
            if target == "cryptic" and kernel == "metad":
                doc = add_swing_dump_cvs(doc)
                header += SWING_HEADER
            out.append((f"oneopes_{c.TARGET_SLUGS[target]}_opes_composite_pt_{kernel}_tilt.yaml", header, doc))
    return out


def write_plan(path: Path, *, tables: Path = c.TABLES, source_plan: str = "reproduce/inputs/tables/ladder_plan.json") -> Path:
    """``ladder_plan_by_dof.json``: ``Q / dof`` and the ladder of every target planned from it."""
    plan = load_plan(tables)
    record = {
        "source_plan": source_plan,
        "q_per_dof": c.fit_q_per_dof(plan, PILOT_DOF),
        "pilot_dof": PILOT_DOF,
        "shift_max": float(plan.get("shift_max", -0.2)),
        "target_kl": float(plan.get("target_kl", 1.0)),
        "total_walkers": c.TILT_TOTAL_WALKERS,
        "targets": plan_by_dof(plan),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n")
    return path


def run(out: Path, *, tables: Path = c.TABLES, templates: Path = c.TEMPLATES) -> list[Path]:
    return [c.write_campaign_yaml(Path(out) / "matrix" / name, header, doc)
            for name, header, doc in cells(tables=tables, templates=templates)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="campaign root; files go to <out>/matrix/")
    ap.add_argument("--tables", type=Path, default=c.TABLES, help="folder with ladder_plan.json and derived_sigma0.json")
    ap.add_argument("--templates", type=Path, default=c.TEMPLATES, help="folder with the survey campaigns")
    ap.add_argument("--plan-out", type=Path, default=None, help="also write ladder_plan_by_dof.json here")
    args = ap.parse_args(argv)
    for path in run(args.out, tables=args.tables, templates=args.templates):
        print("wrote", path)
    if args.plan_out is not None:
        print("wrote", write_plan(args.plan_out, tables=args.tables))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Stamp a validated tilt ladder into the composite explore / metad cells of one target.

The ladder comes from ``scripts/generate_thermal_ladder_campaigns.py`` (the
validation cell's ``replicas.configs``: rung shifts as ``score_scale = 1 + s``).
The composite cell keeps everything else of the Algorithm 18 ablation YAML
(system, sampler, moves, CVs, OPES settings) and gets

* the planned rungs (shifts only; ``kbt`` and ``bias_scale`` as in the source),
* ``adjoint_sde.tempering_direction: prefix_velocity``,
* the base group on rung 0 with every slot the ladder does not need
  (``total_walkers - (n_rungs - 1)``) and one walker on each hot rung, the
  layout the 139-rung composite cells use,
* the local-kernel composite bias via ``stamp_composite_ladder``.

    python scripts/compose_tilt_composites.py --target chignolin \\
        --validation-yaml data/campaigns/studies/thermal_ladder_tilt/oneopes_chignolin_thermal_validation.yaml
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Any, Mapping

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from ablation_5x11_campaigns import stamp_composite_ladder, write_campaign_yaml  # noqa: E402

STUDIES = REPO / "data" / "campaigns" / "studies"
SOURCE_DIR = STUDIES / "ablation_5x11"
DEFAULT_OUT = STUDIES / "ablation_5x11_tilt"
SLUG = {"chignolin": "chignolin", "mek1_fzc": "mek1_fzc"}
KERNELS = ("metad", "explore")
TOTAL_WALKERS = 148


def source_path(target: str, kernel: str) -> Path:
    return SOURCE_DIR / f"oneopes_{SLUG[target]}_opes_composite_pt_{kernel}.yaml"


def ladder_from_validation(validation: Mapping[str, Any]) -> list[float]:
    """Rung shifts ``s_i = score_scale_i - 1`` in ladder order (rung 0 is the base, s = 0)."""
    configs = (validation.get("replicas") or {}).get("configs") or []
    shifts = [float(row["score_scale"]) - 1.0 for row in configs]
    if len(shifts) < 2:
        raise ValueError("a ladder needs at least two rungs")
    if abs(shifts[0]) > 1e-9:
        raise ValueError(f"rung 0 must be the base rung (shift 0), got {shifts[0]}")
    if any(b > a + 1e-12 for a, b in zip(shifts, shifts[1:])):
        raise ValueError("shifts must be non-increasing from the base rung to the hot end")
    return shifts


def compose(
    source: Mapping[str, Any],
    shifts: list[float],
    *,
    kernel: str,
    total_walkers: int = TOTAL_WALKERS,
    name_suffix: str = "tilt",
) -> dict[str, Any]:
    """Return the composite campaign with the tilt ladder stamped in (``source`` is untouched)."""
    n_rungs = len(shifts)
    base_walkers = total_walkers - (n_rungs - 1)
    if base_walkers < 1:
        raise ValueError(f"{n_rungs} rungs leave no walkers for the base group of {total_walkers}")
    doc = copy.deepcopy(dict(source))
    src_configs = (doc.get("replicas") or {}).get("configs") or []
    kbt = float(src_configs[0].get("kbt")) if src_configs else float(doc["bias"]["kbt"])
    configs: list[dict[str, Any]] = []
    for i, s in enumerate(shifts):
        row: dict[str, Any] = {"kbt": kbt, "score_scale": round(1.0 + s, 8), "bias_scale": 1.0}
        if i == 0:
            row["n_walkers"] = int(base_walkers)
        configs.append(row)
    doc.setdefault("replicas", {})["configs"] = configs
    doc.setdefault("adjoint_sde", {})["tempering_direction"] = "prefix_velocity"
    doc["name"] = f"{doc.get('name', 'composite')}_{name_suffix}"
    return stamp_composite_ladder(doc, kernel_method=f"opes_{kernel}")


def check(doc: Mapping[str, Any], total_walkers: int = TOTAL_WALKERS) -> list[str]:
    """Structural problems of a composed cell (empty when it is as intended)."""
    problems: list[str] = []
    configs = doc["replicas"]["configs"]
    walkers = sum(int(c.get("n_walkers", 1)) for c in configs)
    if walkers != total_walkers:
        problems.append(f"{walkers} walkers, expected {total_walkers}")
    if doc["bias"]["method"] != "opes_composite":
        problems.append(f"bias.method is {doc['bias']['method']}")
    if doc["replicas"].get("bias_sharing") != "per_group":
        problems.append("bias_sharing is not per_group")
    if doc["adjoint_sde"].get("tempering_direction") != "prefix_velocity":
        problems.append("tempering_direction is not prefix_velocity")
    if doc["rollout"].get("integrator") != "af3":
        problems.append("integrator is not af3")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", choices=sorted(SLUG), required=True)
    ap.add_argument("--validation-yaml", type=Path, required=True)
    ap.add_argument("--kernels", nargs="+", choices=KERNELS, default=list(KERNELS))
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--total-walkers", type=int, default=TOTAL_WALKERS)
    args = ap.parse_args()

    shifts = ladder_from_validation(yaml.safe_load(args.validation_yaml.read_text()))
    for kernel in args.kernels:
        src = yaml.safe_load(source_path(args.target, kernel).read_text())
        doc = compose(src, shifts, kernel=kernel, total_walkers=args.total_walkers)
        problems = check(doc, args.total_walkers)
        if problems:
            raise SystemExit(f"{args.target}/{kernel}: " + "; ".join(problems))
        path = args.out / f"oneopes_{args.target}_opes_composite_pt_{kernel}_tilt.yaml"
        header = (
            f"# Auto-generated by scripts/compose_tilt_composites.py\n"
            f"# {args.target} composite_{kernel}: tilt ladder prefix_velocity, {len(shifts)} rungs to "
            f"shift {shifts[-1]:.3f}, base group {doc['replicas']['configs'][0]['n_walkers']} walkers.\n"
            f"# Ladder source: {args.validation_yaml}\n"
        )
        write_campaign_yaml(path, header, doc)
        print(f"wrote {path} ({len(shifts)} rungs, base {doc['replicas']['configs'][0]['n_walkers']} walkers)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

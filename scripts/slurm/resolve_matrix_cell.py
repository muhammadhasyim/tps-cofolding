#!/usr/bin/env python3
"""Resolve TARGET+MODEL registry entries for SLURM matrix cells.

Prints shell-friendly KEY=value lines for:
  YAML, PREP_MARK, NATIVE_MARK, MANIFEST, MODEL_ID, CONDITIONING_ID,
  CONFORNET_CKPT (optional), OUTPUT_STEM
"""

from __future__ import annotations

import argparse
import shlex
import sys

from tps_cofolding.config.model_registry import require_ready_model
from tps_cofolding.config.target_registry import require_target


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", required=True)
    p.add_argument("--model", required=True)
    p.add_argument(
        "--check",
        action="store_true",
        help="Exit non-zero if campaign/prep/native markers are missing",
    )
    args = p.parse_args(argv)

    target = require_target(args.target)
    model = require_ready_model(args.model)

    from tps_cofolding.paths import repo_root

    root = repo_root()
    of3p_query = root / "data" / "of3p_queries" / target.group / f"{target.target_id}.json"
    protenix_json = (
        root / "data" / "protenix_inputs" / target.group / f"{target.target_id}.json"
    )

    if args.check:
        missing = []
        if not target.campaign_yaml.is_file():
            missing.append(f"campaign_yaml={target.campaign_yaml}")
        if not target.prep_marker.exists():
            missing.append(f"prep_marker={target.prep_marker}")
        if not target.native_marker.is_file():
            missing.append(f"native_marker={target.native_marker}")
        if not target.manifest.is_file():
            missing.append(f"manifest={target.manifest}")
        if model.backend == "of3p" and not of3p_query.is_file():
            missing.append(f"of3p_query_json={of3p_query}")
        if model.backend == "protenix" and not protenix_json.is_file():
            missing.append(f"protenix_json={protenix_json}")
        if missing:
            print("ERROR: missing prerequisites:", file=sys.stderr)
            for m in missing:
                print(f"  - {m}", file=sys.stderr)
            return 2

    pairs = {
        "YAML": str(target.campaign_yaml),
        "PREP_MARK": str(target.prep_marker),
        "NATIVE_MARK": str(target.native_marker),
        "MANIFEST": str(target.manifest),
        "MODEL_ID": model.model_id,
        "CONDITIONING_ID": model.conditioning_id,
        "BACKEND": model.backend,
        "PIXI_ENV": model.pixi_env,
        "TARGET_ID": target.target_id,
        "TARGET_GROUP": target.group,
        "OUTPUT_STEM": f"{model.model_id}_{target.target_id}_score_tempering",
    }
    if model.confornet_ckpt is not None:
        pairs["CONFORNET_CKPT"] = str(model.confornet_ckpt)
    if of3p_query.is_file():
        pairs["OF3P_QUERY_JSON"] = str(of3p_query)
    if protenix_json.is_file():
        pairs["PROTENIX_JSON"] = str(protenix_json)

    for key, val in pairs.items():
        print(f"{key}={shlex.quote(val)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

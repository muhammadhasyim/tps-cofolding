#!/usr/bin/env python3
"""Resolve TARGET+MODEL+SAMPLER for the focused paper campaign."""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

from tps_cofolding.config.model_registry import require_ready_model
from tps_cofolding.config.target_registry import require_target
from tps_cofolding.paths import repo_root

FOCUSED_EVAL_YAMLS: dict[str, str] = {
    "chignolin": "data/campaigns/eval/chignolin_hill_boltz_amaro.yaml",
    "cryptic": "data/campaigns/eval/pilot_eftu_cryptic_prep.yaml",
    "1qy1": "data/campaigns/eval/mdd_tps_boltz_eval.yaml",
    "1a9u": "data/campaigns/eval/mdd_tps_boltz_eval.yaml",
    "slc39": "data/campaigns/eval/confornets_slc39_prep.yaml",
}

FOCUSED_STAGE_B_SCORE_YAMLS: dict[str, str] = {
    "chignolin": "data/campaigns/studies/oneopes_chignolin_score_tempering_stage_b.yaml",
    "cryptic": "data/campaigns/studies/oneopes_cryptic_score_tempering_stage_b.yaml",
    "1qy1": "data/campaigns/studies/oneopes_mdd_1qy1_score_tempering_stage_b.yaml",
    "1a9u": "data/campaigns/studies/oneopes_mdd_1a9u_score_tempering_stage_b.yaml",
    "slc39": "data/campaigns/studies/oneopes_slc39_score_tempering_stage_b.yaml",
}

FOCUSED_PROD_SCORE_YAMLS: dict[str, str] = {
    "chignolin": "data/campaigns/studies/oneopes_chignolin_score_tempering_prod.yaml",
    "cryptic": "data/campaigns/studies/oneopes_cryptic_score_tempering_prod.yaml",
    "1a9u": "data/campaigns/studies/oneopes_mdd_1a9u_score_tempering_prod.yaml",
    "kinase": "data/campaigns/studies/oneopes_kinase_dfg_score_tempering_prod.yaml",
    "mek1": "data/campaigns/studies/oneopes_mek1_fzc_score_tempering_prod.yaml",
}


def _opes_yaml(score_yaml: Path) -> Path:
    name = score_yaml.name
    if "_score_tempering_aggressive" in name:
        return score_yaml.with_name(
            name.replace("_score_tempering_aggressive", "_opes_aggressive")
        )
    if name.endswith("_score_tempering_stage_b.yaml"):
        return score_yaml.with_name(
            name.replace("_score_tempering_stage_b.yaml", "_opes_stage_b.yaml")
        )
    if name.endswith("_score_tempering_prod.yaml"):
        return score_yaml  # prod track is score-tempering only
    return score_yaml.with_name(name.replace("_score_tempering", "_opes"))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", required=True)
    p.add_argument("--model", required=True)
    p.add_argument(
        "--sampler",
        required=True,
        choices=("iid", "opes", "opes_pt"),
    )
    p.add_argument(
        "--stage",
        default="a",
        choices=("a", "b", "prod"),
        help=(
            "Campaign stage: a=Stage-A aggressive YAMLs, "
            "b=Stage-B freeze/gentler, prod=aggressive no-freeze pace=10"
        ),
    )
    p.add_argument("--check", action="store_true")
    args = p.parse_args(argv)

    root = repo_root()
    target = require_target(args.target, root=root)
    model = require_ready_model(args.model)

    if args.stage == "prod":
        rel = FOCUSED_PROD_SCORE_YAMLS.get(target.target_id)
        if rel is None:
            print(
                f"ERROR: no prod score YAML for target={target.target_id}",
                file=sys.stderr,
            )
            return 2
        if args.sampler != "opes_pt":
            print(
                "ERROR: prod stage only supports sampler=opes_pt "
                f"(got {args.sampler})",
                file=sys.stderr,
            )
            return 2
        campaign_yaml = root / rel
    elif args.stage == "b":
        rel = FOCUSED_STAGE_B_SCORE_YAMLS.get(target.target_id)
        if rel is None:
            print(
                f"ERROR: no Stage-B score YAML for target={target.target_id}",
                file=sys.stderr,
            )
            return 2
        stage_b_score = root / rel
        if args.sampler == "opes_pt":
            campaign_yaml = stage_b_score
        elif args.sampler == "opes":
            campaign_yaml = _opes_yaml(stage_b_score)
        else:
            print(
                "ERROR: Stage-B does not apply to iid baselines "
                f"(sampler={args.sampler})",
                file=sys.stderr,
            )
            return 2
    elif args.sampler == "opes_pt":
        campaign_yaml = target.campaign_yaml
    elif args.sampler == "opes":
        campaign_yaml = _opes_yaml(target.campaign_yaml)
    else:
        rel = FOCUSED_EVAL_YAMLS.get(target.target_id)
        if rel is None:
            print(f"ERROR: no iid eval yaml for target={target.target_id}", file=sys.stderr)
            return 2
        campaign_yaml = root / rel

    of3p_query = root / "data" / "of3p_queries" / target.group / f"{target.target_id}.json"
    protenix_json = root / "data" / "protenix_inputs" / target.group / f"{target.target_id}.json"

    if args.check:
        missing = []
        if not campaign_yaml.is_file():
            missing.append(f"campaign_yaml={campaign_yaml}")
        if args.sampler != "iid":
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
            for item in missing:
                print(f"  - {item}", file=sys.stderr)
            return 2

    output_stem = f"{model.model_id}_{target.target_id}_{args.sampler}"
    pairs = {
        "YAML": str(campaign_yaml),
        "PREP_MARK": str(target.prep_marker),
        "NATIVE_MARK": str(target.native_marker),
        "MANIFEST": str(target.manifest),
        "MODEL_ID": model.model_id,
        "CONDITIONING_ID": model.conditioning_id,
        "BACKEND": model.backend,
        "PIXI_ENV": model.pixi_env,
        "TARGET_ID": target.target_id,
        "TARGET_GROUP": target.group,
        "SAMPLER": args.sampler,
        "OUTPUT_STEM": output_stem,
    }
    if model.confornet_ckpt is not None:
        pairs["CONFORNET_CKPT"] = str(model.confornet_ckpt)
    if of3p_query.is_file():
        pairs["OF3P_QUERY_JSON"] = str(of3p_query)
    if protenix_json.is_file():
        pairs["PROTENIX_JSON"] = str(protenix_json)

    for key, value in pairs.items():
        print(f"{key}={shlex.quote(str(value))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

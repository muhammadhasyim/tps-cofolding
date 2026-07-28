#!/usr/bin/env python3
"""Pre-flight OPES calibration from unbiased i.i.d. CV samples.

Implements the OneOPES / PLUMED recipe:
- ``bias.params.sigma`` = raw T=1 basin std (explore mode applies sqrt(gamma) internally)
- ``dump_grid_*`` from hottest-replica (broad) sample percentiles

Example::

    pixi run python scripts/calibrate_oneopes_from_iid.py \\
        --yaml data/campaigns/studies/oneopes_chignolin_score_tempering_aggressive.yaml \\
        --output-dir outputs/calibration/chignolin \\
        --n-narrow 256 --n-broad 256 --apply
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from tps_cofolding.evaluation.tps.studies.oneopes import load_campaign_yaml
from tps_cofolding.paths import repo_root
from tps_cofolding.physics.bias.calibration import (
    apply_calibration_to_campaign,
    derive_opes_calibration,
    hottest_score_scale_from_campaign,
)

logger = logging.getLogger(__name__)


def _run_iid_draw(
    *,
    yaml_path: Path,
    out_dir: Path,
    n_samples: int,
    score_scale: float,
    device: str,
    seed: int,
    batch_size: int,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(repo_root() / "scripts" / "sample_boltz_iid_cvs.py"),
        "--yaml",
        str(yaml_path),
        "--output",
        str(out_dir),
        "--n-samples",
        str(int(n_samples)),
        "--score-scale",
        str(float(score_scale)),
        "--device",
        str(device),
        "--seed",
        str(int(seed)),
        "--batch-size",
        str(int(batch_size)),
    ]
    logger.info("Running i.i.d. draw: %s", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=str(repo_root()))
    summary_path = out_dir / "iid_cv_summary.json"
    return json.loads(summary_path.read_text(encoding="utf-8"))


def _biasfactor_from_campaign(campaign: dict[str, Any]) -> float:
    bias = campaign.get("bias") or {}
    params = bias.get("params") or {}
    kbt = float(bias.get("kbt", 2.4943398))
    barrier = float(params.get("barrier", 40.0))
    bf = params.get("biasfactor")
    if bf is not None:
        return float(bf)
    return barrier / kbt


def _dump_n_bins_from_campaign(campaign: dict[str, Any]) -> list[int]:
    fes = (campaign.get("study") or {}).get("fes") or {}
    raw = fes.get("dump_n_bins", [80, 80])
    if isinstance(raw, (int, float)):
        return [int(raw), int(raw)]
    return [int(x) for x in raw]


def calibrate_from_summaries(
    *,
    campaign: dict[str, Any],
    narrow_summary: dict[str, Any],
    broad_summary: dict[str, Any],
    pad: float,
) -> dict[str, Any]:
    cv_names = list(narrow_summary.get("cv_names") or [])
    narrow_std = list(narrow_summary["cv_std"])
    broad_pct = broad_summary.get("cv_percentiles")
    if broad_pct is None:
        raise ValueError("broad summary missing cv_percentiles; re-run sample_boltz_iid_cvs")
    calib = derive_opes_calibration(
        cv_names=cv_names,
        narrow_std=narrow_std,
        broad_percentiles={
            "p1": broad_pct["p1"],
            "p50": broad_pct["p50"],
            "p99": broad_pct["p99"],
        },
        biasfactor=_biasfactor_from_campaign(campaign),
        pad=float(pad),
        dump_n_bins=_dump_n_bins_from_campaign(campaign),
    )
    calib["sources"] = {
        "narrow": {
            "score_scale": narrow_summary.get("score_scale", 1.0),
            "n_samples": narrow_summary.get("n_samples"),
            "yaml": narrow_summary.get("yaml"),
        },
        "broad": {
            "score_scale": broad_summary.get("score_scale"),
            "n_samples": broad_summary.get("n_samples"),
            "yaml": broad_summary.get("yaml"),
        },
    }
    return calib


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yaml", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-narrow", type=int, default=256)
    parser.add_argument("--n-broad", type=int, default=256)
    parser.add_argument("--pad", type=float, default=0.2)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=20260726)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument(
        "--skip-draw",
        action="store_true",
        help="Use existing narrow/ and broad/ subdirs under output-dir",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Patch the campaign YAML with calibrated parameters",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")

    yaml_path = args.yaml if args.yaml.is_absolute() else repo_root() / args.yaml
    campaign = load_campaign_yaml(yaml_path)
    out_root = args.output_dir.expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    hottest = hottest_score_scale_from_campaign(campaign)
    narrow_dir = out_root / "narrow"
    broad_dir = out_root / "broad"

    if not args.skip_draw:
        narrow_summary = _run_iid_draw(
            yaml_path=yaml_path,
            out_dir=narrow_dir,
            n_samples=int(args.n_narrow),
            score_scale=1.0,
            device=str(args.device),
            seed=int(args.seed),
            batch_size=int(args.batch_size),
        )
        broad_summary = _run_iid_draw(
            yaml_path=yaml_path,
            out_dir=broad_dir,
            n_samples=int(args.n_broad),
            score_scale=hottest,
            device=str(args.device),
            seed=int(args.seed) + 1,
            batch_size=int(args.batch_size),
        )
    else:
        narrow_summary = json.loads(
            (narrow_dir / "iid_cv_summary.json").read_text(encoding="utf-8"),
        )
        broad_summary = json.loads(
            (broad_dir / "iid_cv_summary.json").read_text(encoding="utf-8"),
        )

    calib = calibrate_from_summaries(
        campaign=campaign,
        narrow_summary=narrow_summary,
        broad_summary=broad_summary,
        pad=float(args.pad),
    )
    calib_path = out_root / "calibration.json"
    calib_path.write_text(json.dumps(calib, indent=2), encoding="utf-8")
    logger.info("Wrote %s", calib_path)
    logger.info(
        "sigma=%s dump_grid=[%s, %s]",
        calib["bias"]["sigma"],
        calib["fes"]["dump_grid_min"],
        calib["fes"]["dump_grid_max"],
    )

    if args.apply:
        patched = apply_calibration_to_campaign(campaign, calib)
        yaml_path.write_text(
            yaml.safe_dump(patched, sort_keys=False),
            encoding="utf-8",
        )
        logger.info("Patched %s", yaml_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

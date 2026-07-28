#!/usr/bin/env python3
"""Generate Q1–Q3 confidence / PLI / pose-ranking report for a matrix cell."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tps_cofolding.evaluation.confidence_pli_report import analyze_cell
from tps_cofolding.evaluation.tps.model_cv_fes import load_campaign_dict
from tps_cofolding.evaluation.tps.studies._kernel_build import _resolve_topo_npz


def _load_reference_coords(topo_npz: Path) -> np.ndarray:
    topo = np.load(topo_npz)
    if "reference_coords" in topo:
        return np.asarray(topo["reference_coords"], dtype=np.float64)
    if "coords" in topo:
        return np.asarray(topo["coords"], dtype=np.float64)
    raise KeyError(f"no reference coordinates in {topo_npz}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell-dir", type=Path, required=True, help="Matrix cell output directory")
    parser.add_argument(
        "--campaign-yaml",
        type=Path,
        default=None,
        help="Campaign YAML (for topo/reference metadata)",
    )
    parser.add_argument("--confidence-npz", type=Path, default=None)
    parser.add_argument("--report-dir", type=Path, default=None)
    parser.add_argument("--model-tag", type=str, default=None)
    parser.add_argument("--target-tag", type=str, default=None)
    parser.add_argument(
        "--pli",
        action="store_true",
        help="Run Q2/Q3 pocket and pose analyses (requires ligand system)",
    )
    args = parser.parse_args(argv)

    campaign = None
    topo_npz = None
    reference_coords = None
    if args.campaign_yaml is not None:
        campaign = load_campaign_dict(args.campaign_yaml)
        topo_npz = _resolve_topo_npz(campaign)
        reference_coords = _load_reference_coords(topo_npz)

    system = (campaign or {}).get("system") or {}
    study = (campaign or {}).get("study") or {}
    model_tag = args.model_tag or str(study.get("model_id") or system.get("model_id") or "model")
    target_tag = args.target_tag or Path(str(system.get("boltz_yaml", "target"))).stem

    report = analyze_cell(
        args.cell_dir,
        confidence_npz=args.confidence_npz,
        topo_npz=topo_npz,
        reference_coords=reference_coords,
        target_tag=target_tag,
        model_tag=model_tag,
        report_dir=args.report_dir,
        is_pli=bool(args.pli),
    )
    print(json.dumps({"markdown": str(report.markdown_path), "figures": list(map(str, report.figure_paths))}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

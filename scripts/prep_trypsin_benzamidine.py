#!/usr/bin/env python3
"""Prepare trypsin-benzamidine Boltz caches and native X1 for Figure 4."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
BOLTZ_YAML = REPO_ROOT / "data/boltz_yamls/trypsin/benzamidine.yaml"
EVAL_CAMPAIGN = REPO_ROOT / "data/campaigns/eval/trypsin_tps_boltz_eval.yaml"
NATIVE_DIR = REPO_ROOT / "cache/bm_targets/trypsin"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--skip-boltz-prep",
        action="store_true",
        help="Only write native X1 from existing Boltz structure NPZ",
    )
    return parser.parse_args()


def _ensure_stub_msa() -> None:
    with BOLTZ_YAML.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    protein = data["sequences"][0]["protein"]
    msa_path = REPO_ROOT / protein["msa"]
    if msa_path.is_file():
        return
    msa_path.parent.mkdir(parents=True, exist_ok=True)
    seq = protein["sequence"]
    msa_path.write_text(f">query\n{seq}\n", encoding="utf-8")
    print(f"Wrote query-only stub MSA -> {msa_path}")


def _run_boltz_prep(device: str) -> int:
    from tps_cofolding.config.yaml_config import load_yaml
    from tps_cofolding.core.inference.boltz_eval_session import build_boltz_eval_session

    out_dir = REPO_ROOT / "outputs/trypsin_prep/benzamidine"
    out_dir.mkdir(parents=True, exist_ok=True)
    session = build_boltz_eval_session(
        EVAL_CAMPAIGN,
        out_dir=out_dir,
        device=device,
        boltz_yaml_override=BOLTZ_YAML,
        cfg=load_yaml(EVAL_CAMPAIGN),
    )
    _ = session.bundle
    return 0


def _write_native_x1() -> Path:
    from tps_cofolding.io.boltz_npz_export import coords_frame_from_npz, load_topo
    from tps_cofolding.training.bm_target_pdb import save_x1_cache

    candidates = [
        REPO_ROOT
        / "cache/boltz_prep/trypsin/boltz_prep_benzamidine/processed/structures/benzamidine.npz",
        REPO_ROOT / "cache/boltz_prep/trypsin/benzamidine/processed/structures/benzamidine.npz",
    ]
    struct_path = next((p for p in candidates if p.is_file()), None)
    if struct_path is None:
        raise FileNotFoundError(
            "Boltz structure NPZ not found; run without --skip-boltz-prep first.",
        )
    _, n_struct = load_topo(struct_path)
    data = np.load(struct_path)
    coords = np.asarray(
        coords_frame_from_npz(data, frame_idx=0, n_struct=n_struct),
        dtype=np.float64,
    )
    import torch

    x1 = torch.from_numpy(coords).float().unsqueeze(0)
    atom_mask = torch.ones(1, coords.shape[0], dtype=torch.float32)
    native_path = NATIVE_DIR / "benzamidine_native_x1.npz"
    NATIVE_DIR.mkdir(parents=True, exist_ok=True)
    save_x1_cache(
        x1,
        atom_mask,
        native_path,
        x1_source="boltz_structure_npz",
        target_name="benzamidine",
    )
    return native_path


def main() -> int:
    args = _parse_args()
    if not BOLTZ_YAML.is_file():
        print(f"ERROR: missing {BOLTZ_YAML}", file=sys.stderr)
        return 1
    _ensure_stub_msa()
    if not args.skip_boltz_prep:
        code = _run_boltz_prep(args.device)
        if code != 0:
            return code
    try:
        native = _write_native_x1()
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"Trypsin prep complete: native X1 -> {native}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Prepare EF-Tu cryptic apo/holo (1EXM / 1HA3) Boltz caches and dual-state natives."""

from __future__ import annotations

import argparse
import shutil

from tps_cofolding.data.pilot_prep import (
    REPO_ROOT,
    download_pdb,
    observed_protein_sequence,
    run_boltz_prep,
    write_boltz_yaml,
    write_heavy_native_from_pdb,
)

BOLTZ_YAML = REPO_ROOT / "data/boltz_yamls/pilot/eftu_cryptic.yaml"
CAMPAIGN_YAML = REPO_ROOT / "data/campaigns/eval/pilot_eftu_cryptic_prep.yaml"
NATIVE_DIR = REPO_ROOT / "cache/bm_targets/pilot"
PDB_DIR = REPO_ROOT / "data/external/pilot"
PREP_DIR = REPO_ROOT / "cache/boltz_prep/pilot/boltz_prep_eftu_cryptic"
APO_PDB = "1EXM"
HOLO_PDB = "1HA3"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--skip-boltz-prep",
        action="store_true",
        help="Reuse existing Boltz prep; only (re)build natives",
    )
    parser.add_argument("--force-natives", action="store_true")
    parser.add_argument(
        "--force-prep",
        action="store_true",
        help="Delete existing Boltz prep cache before rebuilding",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    pdb_apo = download_pdb(APO_PDB, PDB_DIR)
    pdb_holo = download_pdb(HOLO_PDB, PDB_DIR)
    # Prefer the longer observed apo construct as the Boltz query.
    seq = observed_protein_sequence(pdb_apo, chain_id="A")
    write_boltz_yaml(
        BOLTZ_YAML,
        sequence=seq,
        msa_relpath="cache/msa/pilot/eftu_cryptic/A.a3m",
    )
    print(f"Boltz query sequence length={len(seq)} from {APO_PDB}")

    if args.force_prep and PREP_DIR.exists():
        shutil.rmtree(PREP_DIR)
        print(f"Removed stale prep cache {PREP_DIR}")

    out_dir = REPO_ROOT / "outputs/pilot_prep/eftu_cryptic"
    if args.skip_boltz_prep:
        from tps_cofolding.config.yaml_config import load_yaml
        from tps_cofolding.core.inference.boltz_eval_session import build_boltz_eval_session

        cfg = load_yaml(CAMPAIGN_YAML)
        cfg = dict(cfg)
        cfg["system"] = dict(cfg.get("system") or {})
        cfg["system"]["boltz_all_atom"] = False
        cfg["amber"] = {"all_atom_mode": False}
        session = build_boltz_eval_session(
            CAMPAIGN_YAML,
            out_dir=out_dir,
            device=args.device,
            boltz_yaml_override=BOLTZ_YAML,
            cfg=cfg,
        )
    else:
        session = run_boltz_prep(
            campaign_yaml=CAMPAIGN_YAML,
            boltz_yaml=BOLTZ_YAML,
            out_dir=out_dir,
            device=args.device,
        )

    write_heavy_native_from_pdb(
        session=session,
        pdb_path=pdb_apo,
        cache_dir=NATIVE_DIR,
        stem="cryptic_apo",
        force_rebuild=bool(args.force_natives or args.force_prep),
    )
    write_heavy_native_from_pdb(
        session=session,
        pdb_path=pdb_holo,
        cache_dir=NATIVE_DIR,
        stem="cryptic_holo",
        force_rebuild=bool(args.force_natives or args.force_prep),
    )
    print("Cryptic apo/holo pilot prep complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

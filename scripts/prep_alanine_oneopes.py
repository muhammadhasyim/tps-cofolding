#!/usr/bin/env python3
"""Build Boltz prep and native X1 cache for OneOPES alanine dipeptide."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
BOLTZ_YAML = REPO_ROOT / "data/boltz_yamls/alanine/ala2.yaml"
CAMPAIGN_YAML = REPO_ROOT / "data/campaigns/studies/oneopes_alanine.yaml"
NATIVE_PDB = (
    REPO_ROOT
    / "third_party/plumed_studies/oneopes/Alanine/OneOPES/0/input.ala2.pdb"
)
PREP_DIR = REPO_ROOT / "cache/boltz_prep/alanine"
NATIVE_DIR = REPO_ROOT / "cache/bm_targets/alanine"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--force", action="store_true", help="Rebuild existing caches")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    from tps_cofolding.backends.boltz.cache_paths import default_boltz_cache_dir
    from tps_cofolding.backends.boltz.inference import run_boltz_prep_for_yaml
    from tps_cofolding.config.yaml_config import load_yaml
    from tps_cofolding.training.bm_target_pool import ensure_native_x1_cache
    from tps_cofolding.utils.runtime_env import configure_runtime_defaults

    configure_runtime_defaults()

    if not BOLTZ_YAML.is_file():
        raise FileNotFoundError(BOLTZ_YAML)
    if not NATIVE_PDB.is_file():
        raise FileNotFoundError(NATIVE_PDB)

    PREP_DIR.mkdir(parents=True, exist_ok=True)
    NATIVE_DIR.mkdir(parents=True, exist_ok=True)

    boltz_cache = default_boltz_cache_dir()
    run_dir = run_boltz_prep_for_yaml(
        BOLTZ_YAML,
        cache=boltz_cache,
        boltz_prep_dir=PREP_DIR,
        force=args.force,
    )
    print(f"Boltz prep -> {run_dir}")

    # _resolve_topo_npz expects cache/boltz_prep/alanine/ala2/... not boltz_prep_ala2/
    legacy_link = PREP_DIR / "ala2"
    if not legacy_link.exists():
        legacy_link.symlink_to(run_dir.name)
        print(f"Symlinked {legacy_link} -> {run_dir.name}")

    cfg = load_yaml(CAMPAIGN_YAML)
    sys_cfg = dict(cfg.get("system") or {})
    from tps_cofolding.backends.boltz.inference import build_boltz_inference_session

    bundle = build_boltz_inference_session(
        yaml_path=BOLTZ_YAML,
        cache=boltz_cache,
        boltz_prep_dir=PREP_DIR,
        device=torch.device(args.device),
        diffusion_steps=int(sys_cfg.get("diffusion_steps", 32)),
        recycling_steps=int(sys_cfg.get("recycling_steps", 1)),
    )
    cache_path = NATIVE_DIR / "ala2_native_x1.npz"
    if getattr(bundle, "all_atom_topology", None) is None:
        print(
            "Skipping native X1 cache (no all_atom_topology on bundle); "
            "alanine OneOPES uses default φ/ψ atom indices.",
        )
    else:
        ensure_native_x1_cache(
            pdb_path=NATIVE_PDB,
            bundle=bundle,
            cache_path=cache_path,
            force_rebuild=args.force,
            target_name="ala2",
        )
        print(f"Native X1 cache -> {cache_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

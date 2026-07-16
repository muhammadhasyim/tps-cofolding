#!/usr/bin/env python3
"""Build Boltz prep for capped ACE-ALA-NME alanine OneOPES (vanilla heavy-atom Boltz-2)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
BOLTZ_YAML = REPO_ROOT / "data/boltz_yamls/alanine/alanine_dipeptide.yaml"
CAMPAIGN_YAML = REPO_ROOT / "data/campaigns/studies/oneopes_alanine.yaml"
PREP_DIR = REPO_ROOT / "cache/boltz_prep/alanine_capped"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--force", action="store_true", help="Rebuild existing caches")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    from tps_cofolding.backends.boltz.cache_paths import default_boltz_cache_dir
    from tps_cofolding.backends.boltz.inference import build_boltz_inference_session, run_boltz_prep_for_yaml
    from tps_cofolding.config.yaml_config import load_yaml
    from tps_cofolding.evaluation.alanine_dipeptide_cvs import (
        atom_keys_from_boltz_bundle,
        format_alanine_torsion_atom_names,
        resolve_alanine_torsion_indices,
    )
    from tps_cofolding.utils.runtime_env import configure_runtime_defaults

    configure_runtime_defaults()

    if not BOLTZ_YAML.is_file():
        raise FileNotFoundError(BOLTZ_YAML)

    PREP_DIR.mkdir(parents=True, exist_ok=True)

    boltz_cache = default_boltz_cache_dir()
    run_dir = run_boltz_prep_for_yaml(
        BOLTZ_YAML,
        cache=boltz_cache,
        boltz_prep_dir=PREP_DIR,
        force=args.force,
    )
    print(f"Boltz prep -> {run_dir}")

    cfg = load_yaml(CAMPAIGN_YAML)
    sys_cfg = dict(cfg.get("system") or {})
    bundle = build_boltz_inference_session(
        yaml_path=BOLTZ_YAML,
        cache=boltz_cache,
        boltz_prep_dir=PREP_DIR,
        device=torch.device(args.device),
        diffusion_steps=int(sys_cfg.get("diffusion_steps", 32)),
        recycling_steps=int(sys_cfg.get("recycling_steps", 1)),
    )
    atom_keys = atom_keys_from_boltz_bundle(bundle)
    indices = resolve_alanine_torsion_indices(atom_keys)
    phi_names, psi_names = format_alanine_torsion_atom_names(atom_keys, indices)
    print(f"Resolved {len(atom_keys)} heavy atoms from topo_npz")
    print(f"  φ atoms: {phi_names}")
    print(f"  ψ atoms: {psi_names}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

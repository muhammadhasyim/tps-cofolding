#!/usr/bin/env python3
"""Prepare ConforNets crypticpocket targets for the TPS perturbation matrix.

For each of O74933 / P0AEX9 / P79345:
  1. Adapt ``{cv, tau_a}`` basins → TPS box basins (nm)
  2. Write Boltz YAML + stub MSA from the state1 reference PDB sequence
  3. Run Boltz prep (unless ``--skip-boltz-prep``)
  4. Write ``native_x1`` caches for state1 / state2 aligned to the Boltz mask
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml

from tps_cofolding.data.confornets_prep import (
    CRYPTICPOCKET_IDS,
    adapt_tau_basins_to_boxes,
    confornets_case_paths,
    load_confornets_manifest,
)
from tps_cofolding.data.pilot_prep import (
    REPO_ROOT,
    ensure_stub_msa,
    observed_protein_sequence,
    run_boltz_prep,
    write_boltz_yaml,
    write_heavy_native_from_pdb,
)
from tps_cofolding.paths import repo_root


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--ids",
        nargs="+",
        default=list(CRYPTICPOCKET_IDS),
        help="Uniprot ids to prepare",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--skip-boltz-prep", action="store_true")
    p.add_argument("--force-natives", action="store_true")
    p.add_argument("--force-prep", action="store_true")
    p.add_argument(
        "--adapt-only",
        action="store_true",
        help="Only rewrite manifests with box basins (no Boltz prep)",
    )
    return p.parse_args()


def _reference_pdbs(manifest: dict, paths: dict[str, Path]) -> dict[str, Path]:
    refs = manifest.get("references") or {}
    out: dict[str, Path] = {}
    for state, spec in refs.items():
        if isinstance(spec, dict) and "native_x1_npz" in spec:
            raw = Path(str(spec["native_x1_npz"]))
            path = raw if raw.is_absolute() else (repo_root() / raw)
            # After adaptation references may already point at npz caches;
            # fall back to assets/reference/*.pdb
            if path.suffix.lower() == ".pdb" and path.is_file():
                out[state] = path
                continue
        # Discover from assets
        ref_dir = paths["assets"] / "reference"
        pdbs = sorted(ref_dir.glob("*.pdb")) if ref_dir.is_dir() else []
        if state == "state1" and pdbs:
            out[state] = pdbs[0]
        elif state == "state2" and len(pdbs) > 1:
            out[state] = pdbs[1]
        elif pdbs:
            out[state] = pdbs[0]
    if "state1" not in out or "state2" not in out:
        ref_dir = paths["assets"] / "reference"
        pdbs = sorted(ref_dir.glob("*.pdb"))
        if len(pdbs) < 2:
            raise FileNotFoundError(f"need >=2 reference PDBs under {ref_dir}")
        out.setdefault("state1", pdbs[0])
        out.setdefault("state2", pdbs[1])
    return out


def _write_prep_campaign(paths: dict[str, Path], tid: str) -> Path:
    camp = {
        "system": {
            "boltz_yaml": str(paths["boltz_yaml"].relative_to(REPO_ROOT)),
            "boltz_all_atom": False,
            "boltz_model": "boltz-2",
            "boltz_prep_dir": "cache/boltz_prep/confornets",
            "device": "cuda:0",
            "diffusion_steps": 32,
            "recycling_steps": 1,
            "boltz_inference_dtype": "bfloat16",
            "boltz_activation_checkpointing": True,
            "boltz_compile": False,
            "name": f"confornets_{tid}_prep",
            "benchmark": "pilot",
        },
        "amber": {"all_atom_mode": False},
        "adjoint_sde": {
            "schedule_type": "geometric",
            "schedule_sigma_min": 0.032,
            "sigma_max": 1.0,
            "n_sde_steps": 32,
        },
        "rollout": {"n_sde_steps": 32, "integrator": "euler"},
    }
    paths["campaign_prep"].parent.mkdir(parents=True, exist_ok=True)
    paths["campaign_prep"].write_text(
        yaml.safe_dump(camp, sort_keys=False), encoding="utf-8"
    )
    return paths["campaign_prep"]


def prep_one(tid: str, args: argparse.Namespace) -> None:
    paths = confornets_case_paths(tid)
    manifest = load_confornets_manifest(paths["manifest"])
    # Keep original PDB paths before adaptation for native writing.
    pdb_refs = _reference_pdbs(manifest, paths)

    adapted = adapt_tau_basins_to_boxes(manifest)
    # Point references at native caches we are about to write.
    adapted["references"] = {
        "state1": {
            "native_x1_npz": f"cache/bm_targets/confornets/{tid}_state1_native_x1.npz"
        },
        "state2": {
            "native_x1_npz": f"cache/bm_targets/confornets/{tid}_state2_native_x1.npz"
        },
    }
    with paths["manifest"].open("w", encoding="utf-8") as fh:
        yaml.safe_dump(adapted, fh, sort_keys=False)
    print(f"[{tid}] adapted manifest basins -> box format")

    if args.adapt_only:
        return

    seq = observed_protein_sequence(pdb_refs["state1"], chain_id="A")
    write_boltz_yaml(
        paths["boltz_yaml"],
        sequence=seq,
        msa_relpath=str(paths["msa"].relative_to(REPO_ROOT)),
    )
    ensure_stub_msa(paths["boltz_yaml"])
    print(f"[{tid}] Boltz YAML seq_len={len(seq)}")

    if args.force_prep and paths["prep_dir"].exists():
        shutil.rmtree(paths["prep_dir"])
        print(f"[{tid}] removed stale prep {paths['prep_dir']}")

    campaign = _write_prep_campaign(paths, tid)
    out_dir = REPO_ROOT / "outputs" / "confornets_prep" / tid
    if args.skip_boltz_prep:
        from tps_cofolding.config.yaml_config import load_yaml
        from tps_cofolding.core.inference.boltz_eval_session import build_boltz_eval_session

        cfg = load_yaml(campaign)
        session = build_boltz_eval_session(
            campaign,
            out_dir=out_dir,
            device=args.device,
            boltz_yaml_override=paths["boltz_yaml"],
            cfg=cfg,
        )
    else:
        session = run_boltz_prep(
            campaign_yaml=campaign,
            boltz_yaml=paths["boltz_yaml"],
            out_dir=out_dir,
            device=args.device,
        )

    paths["native_dir"].mkdir(parents=True, exist_ok=True)
    for state, pdb in pdb_refs.items():
        write_heavy_native_from_pdb(
            session=session,
            pdb_path=pdb,
            cache_dir=paths["native_dir"],
            stem=f"{tid}_{state}",
            force_rebuild=bool(args.force_natives or args.force_prep),
        )
        print(f"[{tid}] wrote native {tid}_{state}")


def main() -> int:
    args = _parse_args()
    for tid in args.ids:
        prep_one(tid, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

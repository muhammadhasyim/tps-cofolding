#!/usr/bin/env python3
"""Prepare ConforNets membrane slc39 (ZIP4 apo/holo) for the focused paper campaign."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import yaml

from tps_cofolding.data.confornets_prep import (
    MEMBRANE_IDS,
    confornets_membrane_paths,
    load_confornets_manifest,
    write_adapted_manifest,
)
from tps_cofolding.data.pilot_prep import (
    REPO_ROOT,
    ensure_stub_msa,
    run_boltz_prep,
    write_boltz_yaml,
    write_heavy_native_from_pdb,
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ids", nargs="+", default=list(MEMBRANE_IDS))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--skip-boltz-prep", action="store_true")
    p.add_argument("--force-natives", action="store_true")
    p.add_argument("--force-prep", action="store_true")
    p.add_argument(
        "--allow-stub-msa",
        action="store_true",
        help=(
            "Skip the real-MSA guard for Boltz prep (topology/atom-key "
            "extraction only). Safe only because CV natives come from the "
            "reference PDBs, not from Boltz's own predicted coordinates; "
            "use when the ColabFold MSA server is unreachable."
        ),
    )
    return p.parse_args()


def _sequence_from_query(query_json: Path) -> str:
    payload = json.loads(query_json.read_text(encoding="utf-8"))
    chains = payload.get("chains") or []
    if not chains:
        raise ValueError(f"no chains in {query_json}")
    return str(chains[0]["sequence"])


def _reference_pdbs(paths: dict[str, Path]) -> dict[str, Path]:
    ref_dir = paths["assets"] / "reference"
    pdbs = sorted(ref_dir.glob("*.pdb"))
    if len(pdbs) < 2:
        raise FileNotFoundError(f"need >=2 reference PDBs under {ref_dir}")
    return {"state1": pdbs[0], "state2": pdbs[1]}


def _chain_id_from_ref_filename(pdb_path: Path) -> str:
    """ConforNets reference PDBs are named ``{PDBID}_{CHAIN}.pdb``."""
    stem = pdb_path.stem
    if "_" in stem:
        return stem.rsplit("_", 1)[-1].strip().upper() or "A"
    return "A"


def _write_matrix_jsons(*, tid: str, sequence: str, paths: dict[str, Path]) -> None:
    of3p_dir = REPO_ROOT / "data" / "of3p_queries" / "confornets"
    of3p_dir.mkdir(parents=True, exist_ok=True)
    of3p_path = of3p_dir / f"{tid}.json"
    of3p_path.write_text(
        json.dumps(
            {
                "queries": {
                    tid: {
                        "chains": [
                            {
                                "molecule_type": "protein",
                                "chain_ids": ["A"],
                                "sequence": sequence,
                            }
                        ],
                        "use_msas": True,
                    }
                }
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    protenix_dir = REPO_ROOT / "data" / "protenix_inputs" / "confornets"
    protenix_dir.mkdir(parents=True, exist_ok=True)
    protenix_path = protenix_dir / f"{tid}.json"
    protenix_path.write_text(
        json.dumps(
            [
                {
                    "name": tid,
                    "sequences": [
                        {
                            "proteinChain": {
                                "sequence": sequence,
                                "count": 1,
                            }
                        }
                    ],
                    "covalent_bonds": [],
                }
            ],
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _prep_one(
    tid: str,
    *,
    device: str,
    skip_boltz: bool,
    force_natives: bool,
    force_prep: bool,
    allow_stub_msa: bool = False,
) -> None:
    paths = confornets_membrane_paths(tid)
    manifest = load_confornets_manifest(paths["manifest"])
    write_adapted_manifest(paths["manifest"])
    manifest = load_confornets_manifest(paths["manifest"])
    refs = _reference_pdbs(paths)
    seq = _sequence_from_query(paths["query_json"])
    write_boltz_yaml(
        paths["boltz_yaml"],
        sequence=seq,
        msa_relpath=str(paths["msa"].relative_to(REPO_ROOT)),
    )
    ensure_stub_msa(paths["boltz_yaml"])
    _write_matrix_jsons(tid=tid, sequence=seq, paths=paths)
    if force_prep and paths["prep_dir"].exists():
        shutil.rmtree(paths["prep_dir"])
    camp = {
        "system": {
            "boltz_yaml": str(paths["boltz_yaml"].relative_to(REPO_ROOT)),
            "boltz_all_atom": False,
            "boltz_model": "boltz-2",
            "boltz_prep_dir": "cache/boltz_prep/confornets",
            "device": device,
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
    paths["campaign_prep"].write_text(yaml.safe_dump(camp, sort_keys=False), encoding="utf-8")
    out_dir = REPO_ROOT / "outputs" / "confornets_prep" / tid
    if skip_boltz:
        from tps_cofolding.config.yaml_config import load_yaml
        from tps_cofolding.core.inference.boltz_eval_session import build_boltz_eval_session

        session = build_boltz_eval_session(
            paths["campaign_prep"],
            out_dir=out_dir,
            device=device,
            boltz_yaml_override=paths["boltz_yaml"],
            cfg=load_yaml(paths["campaign_prep"]),
        )
    else:
        session = run_boltz_prep(
            campaign_yaml=paths["campaign_prep"],
            boltz_yaml=paths["boltz_yaml"],
            out_dir=out_dir,
            device=device,
            require_msa=not allow_stub_msa,
        )
    native_dir = paths["native_dir"]
    native_dir.mkdir(parents=True, exist_ok=True)
    write_heavy_native_from_pdb(
        session=session,
        pdb_path=refs["state1"],
        cache_dir=native_dir,
        stem=f"{tid}_state1",
        force_rebuild=force_natives or force_prep,
        chain_id=_chain_id_from_ref_filename(refs["state1"]),
    )
    write_heavy_native_from_pdb(
        session=session,
        pdb_path=refs["state2"],
        cache_dir=native_dir,
        stem=f"{tid}_state2",
        force_rebuild=force_natives or force_prep,
        chain_id=_chain_id_from_ref_filename(refs["state2"]),
    )
    marker = paths["prep_dir"]
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.mkdir(parents=True, exist_ok=True)
    print(f"Prepared ConforNets membrane target {tid}")


def main() -> int:
    args = _parse_args()
    for tid in args.ids:
        _prep_one(
            tid,
            device=args.device,
            skip_boltz=args.skip_boltz_prep,
            force_natives=args.force_natives,
            force_prep=args.force_prep,
            allow_stub_msa=args.allow_stub_msa,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

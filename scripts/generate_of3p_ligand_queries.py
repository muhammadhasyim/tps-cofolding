#!/usr/bin/env python3
"""Generate OF3p InferenceQuerySet JSONs for the TPS matrix targets.

Reads Boltz YAMLs (protein sequence + optional ligand CCD/SMILES) and writes
OF3p query JSON under ``data/of3p_queries/{group}/{target_id}.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tps_cofolding.data.boltz_yaml_parse import parse_boltz_yaml  # noqa: E402

OUT = ROOT / "data" / "of3p_queries"

# (group, target_id, boltz_yaml relative path)
MATRIX_SOURCES: tuple[tuple[str, str, str], ...] = (
    ("pilot", "kinase", "data/boltz_yamls/pilot/src_dfg.yaml"),
    ("pilot", "cryptic", "data/boltz_yamls/pilot/eftu_cryptic.yaml"),
    ("pilot", "chignolin", "data/boltz_yamls/torchmd/chignolin.yaml"),
    ("hero", "mek1", "data/boltz_yamls/hero/mek1_fzc_7xlp.yaml"),
    ("mdd", "1a9u", "data/boltz_yamls/mdd/tps_panel/1a9u.yaml"),
    ("mdd", "1br5", "data/boltz_yamls/mdd/tps_panel/1br5.yaml"),
    ("mdd", "1dzm", "data/boltz_yamls/mdd/tps_panel/1dzm.yaml"),
    ("mdd", "1qy1", "data/boltz_yamls/mdd/tps_panel/1qy1.yaml"),
    ("mdd", "1std", "data/boltz_yamls/mdd/tps_panel/1std.yaml"),
    ("mdd", "1sv3", "data/boltz_yamls/mdd/tps_panel/1sv3.yaml"),
    ("mdd", "2nq6", "data/boltz_yamls/mdd/tps_panel/2nq6.yaml"),
    ("mdd", "3nwb", "data/boltz_yamls/mdd/tps_panel/3nwb.yaml"),
    ("mdd", "4dgm", "data/boltz_yamls/mdd/tps_panel/4dgm.yaml"),
    ("mdd", "4huo", "data/boltz_yamls/mdd/tps_panel/4huo.yaml"),
    ("confornets", "O74933", "data/boltz_yamls/confornets/O74933.yaml"),
    ("confornets", "P0AEX9", "data/boltz_yamls/confornets/P0AEX9.yaml"),
    ("confornets", "P79345", "data/boltz_yamls/confornets/P79345.yaml"),
)


def write_query(
    *,
    name: str,
    sequence: str,
    ligand_ccd: str | None = None,
    ligand_smiles: str | None = None,
    protein_chain_id: str = "A",
    ligand_chain_id: str = "Z",
    out_dir: Path,
) -> Path:
    chains: list[dict] = [
        {
            "molecule_type": "protein",
            "chain_ids": [protein_chain_id],
            "sequence": sequence,
        }
    ]
    if ligand_smiles:
        chains.append(
            {
                "molecule_type": "ligand",
                "chain_ids": [ligand_chain_id],
                "smiles": ligand_smiles,
            }
        )
    elif ligand_ccd:
        chains.append(
            {
                "molecule_type": "ligand",
                "chain_ids": [ligand_chain_id],
                "ccd_codes": ligand_ccd,
            }
        )
    payload = {"queries": {name: {"chains": chains, "use_msas": True}}}
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def ensure_confornets_boltz_yaml(tid: str) -> Path:
    """Write a minimal Boltz YAML for a ConforNets target from its asset query."""
    out = ROOT / "data" / "boltz_yamls" / "confornets" / f"{tid}.yaml"
    if out.is_file():
        return out
    asset = (
        ROOT
        / "third_party"
        / "confornets"
        / "assets"
        / "crypticpocket"
        / "test_cases"
        / tid
        / "query"
        / f"{tid}.json"
    )
    if not asset.is_file():
        raise FileNotFoundError(f"missing ConforNets query asset for {tid}: {asset}")
    payload = json.loads(asset.read_text(encoding="utf-8"))
    chains = payload.get("chains") or payload.get("queries", {}).get(tid, {}).get(
        "chains"
    )
    if not chains:
        raise ValueError(f"no chains in {asset}")
    seq = None
    for ch in chains:
        mt = str(ch.get("molecule_type", "")).lower()
        if mt == "protein":
            seq = str(ch["sequence"])
            break
    if not seq:
        raise ValueError(f"no protein sequence in {asset}")
    from tps_cofolding.data.pilot_prep import write_boltz_yaml

    msa_rel = f"cache/msa/confornets/{tid}/A.a3m"
    write_boltz_yaml(out, sequence=seq, msa_relpath=msa_rel, write_stub_msa=True)
    return out


def generate_from_boltz_yaml(
    *,
    name: str,
    group: str,
    yaml_path: Path,
    ligand_map: dict | None = None,
) -> Path:
    parsed = parse_boltz_yaml(yaml_path)
    ligand_ccd = None
    ligand_smiles = None
    ligand_chain = "Z"
    if parsed.ligands:
        lig0 = parsed.ligands[0]
        ligand_ccd = lig0.ccd
        ligand_smiles = lig0.smiles
        ligand_chain = lig0.chain_id or "Z"
    if ligand_map:
        info = ligand_map.get(name, {}) or ligand_map.get(yaml_path.stem, {})
        if info:
            ligand_ccd = info.get("ccd", ligand_ccd)
            ligand_smiles = info.get("smiles", ligand_smiles)
    return write_query(
        name=name,
        sequence=parsed.sequence,
        ligand_ccd=ligand_ccd,
        ligand_smiles=ligand_smiles,
        protein_chain_id=parsed.protein_chain_id,
        ligand_chain_id=ligand_chain,
        out_dir=OUT / group,
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--boltz-yaml-glob",
        default=None,
        help="Legacy: glob of Boltz YAMLs (relative to repo root)",
    )
    p.add_argument(
        "--out-subdir",
        default=None,
        help="Legacy: subdirectory under data/of3p_queries/",
    )
    p.add_argument(
        "--name-map",
        type=Path,
        default=None,
        help="Optional JSON map {yaml_stem: query_name}",
    )
    p.add_argument(
        "--ligand-map",
        type=Path,
        default=None,
        help="Optional JSON map {target: {ccd|smiles: ...}} overriding YAML ligands",
    )
    p.add_argument(
        "--groups",
        nargs="*",
        default=None,
        help="Optional subset of matrix groups (pilot hero mdd confornets)",
    )
    p.add_argument(
        "--matrix",
        action="store_true",
        help="Generate the full 17-target matrix (default when no glob given)",
    )
    args = p.parse_args(argv)

    ligand_map: dict = {}
    if args.ligand_map and args.ligand_map.is_file():
        ligand_map = json.loads(args.ligand_map.read_text(encoding="utf-8"))
    name_map: dict = {}
    if args.name_map and args.name_map.is_file():
        name_map = json.loads(args.name_map.read_text(encoding="utf-8"))

    written: list[Path] = []

    # Legacy glob mode (kept for existing callers)
    if args.boltz_yaml_glob:
        import glob as _glob

        out_subdir = args.out_subdir or "mdd"
        paths = sorted(_glob.glob(str(ROOT / args.boltz_yaml_glob)))
        for yml in paths:
            yml_path = Path(yml)
            stem = yml_path.stem
            name = str(name_map.get(stem, stem))
            path = generate_from_boltz_yaml(
                name=name,
                group=out_subdir,
                yaml_path=yml_path,
                ligand_map=ligand_map,
            )
            written.append(path)
            print(f"wrote {path}")
        print(f"Done: {len(written)} queries -> {OUT / out_subdir}")
        return 0

    groups = set(args.groups) if args.groups else None
    for group, tid, rel in MATRIX_SOURCES:
        if groups is not None and group not in groups:
            continue
        yaml_path = ROOT / rel
        if group == "confornets" and not yaml_path.is_file():
            yaml_path = ensure_confornets_boltz_yaml(tid)
        if not yaml_path.is_file():
            print(f"SKIP missing {yaml_path}", file=sys.stderr)
            continue
        path = generate_from_boltz_yaml(
            name=tid,
            group=group,
            yaml_path=yaml_path,
            ligand_map=ligand_map,
        )
        written.append(path)
        print(f"wrote {path}")
    print(f"Done: {len(written)} queries -> {OUT}")
    return 0 if written else 1


if __name__ == "__main__":
    raise SystemExit(main())

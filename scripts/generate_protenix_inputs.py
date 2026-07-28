#!/usr/bin/env python3
"""Generate Protenix JSON inputs for the TPS matrix targets from Boltz YAMLs.

Writes ``data/protenix_inputs/{group}/{target_id}.json`` in the Protenix
array-of-jobs format (proteinChain + optional CCD_/SMILES ligands).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tps_cofolding.data.boltz_yaml_parse import parse_boltz_yaml  # noqa: E402

OUT = ROOT / "data" / "protenix_inputs"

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


def boltz_to_protenix_job(name: str, yaml_path: Path) -> dict:
    """Convert one Boltz YAML into a Protenix job dict."""
    parsed = parse_boltz_yaml(yaml_path)
    sequences: list[dict] = [
        {
            "proteinChain": {
                "sequence": parsed.sequence,
                "count": 1,
            }
        }
    ]
    for lig in parsed.ligands:
        if lig.ccd:
            sequences.append(
                {"ligand": {"ligand": f"CCD_{lig.ccd.strip().upper()}", "count": 1}}
            )
        elif lig.smiles:
            sequences.append({"ligand": {"ligand": lig.smiles, "count": 1}})
    return {"name": name, "sequences": sequences, "covalent_bonds": []}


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


def write_protenix_json(name: str, group: str, yaml_path: Path) -> Path:
    job = boltz_to_protenix_job(name, yaml_path)
    out_dir = OUT / group
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.json"
    path.write_text(json.dumps([job], indent=2) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--groups",
        nargs="*",
        default=None,
        help="Optional subset of groups (pilot hero mdd confornets)",
    )
    args = p.parse_args(argv)
    groups = set(args.groups) if args.groups else None

    written: list[Path] = []
    for group, tid, rel in MATRIX_SOURCES:
        if groups is not None and group not in groups:
            continue
        yaml_path = ROOT / rel
        if group == "confornets" and not yaml_path.is_file():
            yaml_path = ensure_confornets_boltz_yaml(tid)
        if not yaml_path.is_file():
            print(f"SKIP missing {yaml_path}", file=sys.stderr)
            continue
        path = write_protenix_json(tid, group, yaml_path)
        written.append(path)
        print(f"wrote {path}")
    print(f"Done: {len(written)} Protenix inputs -> {OUT}")
    return 0 if written else 1


if __name__ == "__main__":
    raise SystemExit(main())

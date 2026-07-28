"""Download RCSB structures and emit a custom pool directory."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from tps_cofolding.data.prep.boltz_yaml_writer import write_boltz_yaml
from tps_cofolding.data.prep.pool_spec import PoolSpec, write_pool_yaml
from tps_cofolding.data.prep.rcsb_export import (
    build_boltz_yaml_spec_from_rcsb,
    fetch_nonpolymer_ccds,
)
from tps_cofolding.data.native_targets.bm_target_pool import download_rcsb_pdb

logger = logging.getLogger(__name__)


def export_rcsb_entry(
    pdb_id: str,
    *,
    yaml_dir: Path,
    pdb_dir: Path,
    protein_ligand_only: bool = False,
    skip_existing: bool = True,
) -> str:
    """Export one RCSB entry. Returns status: written/skipped/filtered/error."""
    pdb_id = pdb_id.strip().upper()
    yaml_name = f"{pdb_id.lower()}.yaml"
    yaml_path = yaml_dir / yaml_name
    if skip_existing and yaml_path.is_file():
        return "skipped"

    spec = build_boltz_yaml_spec_from_rcsb(pdb_id)
    if spec is None:
        return "error"

    ccds = fetch_nonpolymer_ccds(pdb_id)
    has_protein = any(c.entity_type == "protein" for c in spec.chains)
    if protein_ligand_only and not (has_protein and ccds):
        return "filtered"

    write_boltz_yaml(spec, yaml_path)
    download_rcsb_pdb(pdb_id, pdb_dir)
    return "written"


def build_rcsb_pool(
    pdb_ids: list[str],
    out_dir: Path,
    *,
    protein_ligand_only: bool = False,
    skip_existing: bool = True,
    delay_s: float = 0.2,
) -> PoolSpec:
    """Download structures + YAMLs and write ``pool.yaml`` + ``manifest.json``."""
    out_dir = Path(out_dir)
    yaml_dir = out_dir / "yamls"
    pdb_dir = out_dir / "structures"
    yaml_dir.mkdir(parents=True, exist_ok=True)
    pdb_dir.mkdir(parents=True, exist_ok=True)

    manifest: list[dict[str, str]] = []
    counts = {"written": 0, "skipped": 0, "filtered": 0, "error": 0}

    for i, pdb_id in enumerate(pdb_ids):
        status = export_rcsb_entry(
            pdb_id,
            yaml_dir=yaml_dir,
            pdb_dir=pdb_dir,
            protein_ligand_only=protein_ligand_only,
            skip_existing=skip_existing,
        )
        counts[status] = counts.get(status, 0) + 1
        if status in ("written", "skipped"):
            name = pdb_id.strip().upper().lower()
            manifest.append(
                {
                    "name": name,
                    "pdb": pdb_id.strip().upper(),
                    "yaml": f"{name}.yaml",
                }
            )
        if delay_s > 0 and status not in ("skipped",):
            time.sleep(delay_s)
        if (i + 1) % 20 == 0:
            logger.info("RCSB download progress: %d/%d", i + 1, len(pdb_ids))

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    spec = PoolSpec(
        name=out_dir.name,
        manifest_path=manifest_path,
        yaml_dir=yaml_dir,
        prep_root=out_dir / "boltz_prep",
        x1_dir=out_dir / "native_x1",
        msa_cache_root=out_dir / "msa",
        pdb_dir=pdb_dir,
        structure_backend="rcsb_pdb",
        msa_backend="colabfold",
        use_pdbfixer=True,
        target_source="rcsb_pdb",
        preset="custom",
    )
    write_pool_yaml(spec, out_dir)
    logger.info(
        "RCSB pool ready at %s: written=%d skipped=%d filtered=%d error=%d manifest=%d",
        out_dir,
        counts["written"],
        counts["skipped"],
        counts["filtered"],
        counts["error"],
        len(manifest),
    )
    return spec


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Download RCSB PDB IDs and create a custom prep pool directory.",
    )
    p.add_argument("--out-dir", type=Path, required=True, help="Output pool directory.")
    p.add_argument("--ids", nargs="*", default=None, help="PDB IDs (space-separated).")
    p.add_argument("--ids-file", type=Path, default=None, help="File with one PDB ID per line.")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--protein-ligand-only", action="store_true")
    p.add_argument("--no-skip-existing", dest="skip_existing", action="store_false")
    p.add_argument("--delay", type=float, default=0.2)
    p.set_defaults(skip_existing=True)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s  %(message)s",
        stream=sys.stdout,
    )
    args = _parse_args(argv)
    ids: list[str] = []
    if args.ids:
        ids.extend(args.ids)
    if args.ids_file is not None:
        if not args.ids_file.is_file():
            logger.error("IDs file not found: %s", args.ids_file)
            return 1
        ids.extend(
            ln.strip().upper()
            for ln in args.ids_file.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        )
    if not ids:
        logger.error("Provide --ids and/or --ids-file")
        return 1
    if args.limit is not None:
        ids = ids[: max(0, int(args.limit))]

    build_rcsb_pool(
        ids,
        args.out_dir,
        protein_ligand_only=args.protein_ligand_only,
        skip_existing=args.skip_existing,
        delay_s=args.delay,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""Build the memorised-pose bundle for the SuCOS-pocket CV.

    python scripts/build_sucos_reference_bundle.py --upgrade cache/sucos_refs/*/*.json
        # add the exact-score ``rdkit`` blocks (bundle version 2) to existing bundles, references untouched

Runs on the login node (fetches from RCSB). For a Runs N' Poses target the
memory set is the top-K training systems by ``sucos_shape_pocket_qcov``
released before the model's training cutoff (the neighbour table comes from
``all_similarity_scores.parquet``; see ``--rnp-neighbours``). Targets outside
Runs N' Poses use their own crystal plus any ``--extra`` systems.

Examples
--------
MEK1/FZC (7xlp) for Boltz-2, whose cutoff admits 7xlp itself::

    pixi run python scripts/build_sucos_reference_bundle.py \
        --query-cif outputs/.../structures/r000_w000.cif --ligand-code FZC \
        --rnp-neighbours data/sucos_refs/7xlp__1__1.A__1.B.rnp_neighbours.csv \
        --model boltz2 --top-k 8 --out cache/sucos_refs/mek1_fzc_7xlp/boltz2.json

1a9u (not in Runs N' Poses)::

    pixi run python scripts/build_sucos_reference_bundle.py \
        --query-cif outputs/.../structures/r000_w000.cif --ligand-code SB2 \
        --extra 1a9u__1__1.A__1.B --model boltz2 \
        --out cache/sucos_refs/mdd_1a9u/boltz2.json
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import logging
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from tps_cofolding.physics.cv import sucos_reference as sr  # noqa: E402

logger = logging.getLogger("build_sucos_reference_bundle")

# Training-set release cutoffs (PDB release date strictly before).
MODEL_CUTOFFS = {
    "boltz2": "2023-06-01",  # Boltz-2 (Runs N' Poses L93)
    "boltz1": "2021-09-30",
    # OpenFold3 preview: validation set starts 2021-09-30
    # (third_party/openfold-3/.../caches/pdb_val.py:329).
    "of3p": "2021-09-30",
    "rnp2021": "2021-09-30",  # Runs N' Poses headline cutoff
}
# Crystallisation additives and ions: Runs N' Poses scores "proper" ligands
# only, so these never stand in for a memorised pose.
_ARTIFACT_CODES = frozenset({
    "EDO", "GOL", "PEG", "PGE", "PG4", "1PE", "P6G", "MPD", "DMS", "ACT", "ACE",
    "FMT", "IPA", "EOH", "MOH", "BME", "TRS", "EPE", "MES", "HEZ", "IMD", "CIT",
    "SO4", "PO4", "NO3", "CL", "NA", "K", "MG", "CA", "ZN", "MN", "NI", "CO",
    "CU", "FE", "IOD", "BR", "UNX", "UNL",
})
MIN_HEAVY_ATOMS = 6
_SCORE_COLUMNS = (
    "pocket_qcov", "sucos_shape", "sucos_protein",
    "sucos_shape_pocket_qcov", "sucos_protein_pocket_qcov",
)


def _rnp_candidates(path: Path, cutoff: str) -> list[dict[str, str]]:
    with path.open() as fh:
        rows = list(csv.DictReader(fh))
    rows = [r for r in rows if str(r["target_release_date"])[:10] < cutoff]
    rows.sort(key=lambda r: float(r["sucos_shape_pocket_qcov"] or 0.0), reverse=True)
    return rows


def _load_reference(system_id: str) -> tuple[list[sr.ProteinChain], list[sr.Ligand]]:
    return sr.reference_ligands(system_id)


def _upgrade(paths: list[Path]) -> int:
    """``--upgrade``: add the exact-score ``rdkit`` blocks to existing bundles; a ``.v1.json`` copy is kept."""
    for path in paths:
        bundle = sr.load_bundle(path)
        old = int(bundle.get("version", 0))
        bundle = sr.upgrade_bundle(bundle)
        if old < sr.BUNDLE_VERSION:
            path.with_suffix(f".v{old}.json").write_text(path.read_text())
        sr.save_bundle(path, bundle)
        logger.info("upgraded %s: version %d -> %d, %d references", path, old, bundle["version"], len(bundle["references"]))
    return 0


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if argv[:1] == ["--upgrade"]:
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
        return _upgrade([Path(p) for p in argv[1:]])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--query-cif", type=Path, required=True,
                    help="mmCIF of the sampled system in live numbering (e.g. a structure dump)")
    ap.add_argument("--ligand-code", required=True, help="CCD code of the sampled ligand")
    ap.add_argument("--rnp-neighbours", type=Path, help="Runs N' Poses neighbour CSV for this target")
    ap.add_argument("--extra", nargs="*", default=[], help="additional PLINDER-style system ids")
    ap.add_argument("--model", choices=sorted(MODEL_CUTOFFS), required=True)
    ap.add_argument("--cutoff", help="override the model's release-date cutoff (YYYY-MM-DD)")
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--min-frame", type=int, default=3,
                    help="skip references with fewer pocket frame pairs (the sampler needs at least 3 to place the ligand)")
    ap.add_argument("--min-tm", type=float, default=0.3)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cutoff = args.cutoff or MODEL_CUTOFFS[args.model]
    query_chains, query_ligs = sr.read_system(args.query_cif, ligand_code=args.ligand_code)
    if not query_ligs:
        raise SystemExit(f"{args.query_cif}: no {args.ligand_code} ligand")
    logger.info(
        "query: %s chains=%s residues=%d ligand %s (%d heavy atoms)",
        args.query_cif, [c.chain for c in query_chains],
        sum(len(c.keys) for c in query_chains), args.ligand_code, len(query_ligs[0].names),
    )

    candidates: list[tuple[str, str | None, dict[str, float]]] = []
    if args.rnp_neighbours is not None:
        for row in _rnp_candidates(args.rnp_neighbours, cutoff):
            scores = {c: float(row[c]) for c in _SCORE_COLUMNS if row.get(c) not in (None, "")}
            candidates.append((row["target_system"], str(row["target_release_date"])[:10], scores))
    candidates.extend((sid, None, {}) for sid in args.extra)

    references: list[dict] = []
    skipped: list[tuple[str, str]] = []
    n_rnp = 0
    for sid, date, scores in candidates:
        if date is not None and n_rnp >= args.top_k:
            continue
        try:
            ref_chains, ref_ligs = _load_reference(sid)
        except Exception as exc:  # noqa: BLE001 - record and continue down the list
            skipped.append((sid, f"{type(exc).__name__}: {exc}"))
            continue
        for lig in ref_ligs:
            if lig.code in _ARTIFACT_CODES or len(lig.names) < MIN_HEAVY_ATOMS:
                skipped.append((f"{sid}:{lig.code}", "additive or too small"))
                continue
            try:
                entry = sr.build_reference_entry(
                    f"{sid}:{lig.code}",
                    query_chains=query_chains,
                    ref_chains=ref_chains,
                    ligand=lig,
                    release_date=date,
                    source="rnp" if date is not None else "extra",
                    rnp_scores=scores,
                    min_tm=args.min_tm,
                )
            except Exception as exc:  # noqa: BLE001
                skipped.append((f"{sid}:{lig.code}", f"{type(exc).__name__}: {exc}"))
                continue
            if entry is None:
                skipped.append((f"{sid}:{lig.code}", "no aligned pocket residues"))
                continue
            if len(entry["frame_pairs"]) < args.min_frame:
                skipped.append((f"{sid}:{lig.code}", f"only {len(entry['frame_pairs'])} pocket frame pairs"))
                continue
            references.append(entry)
            n_rnp += int(date is not None)
            logger.info(
                "  + %-28s %s tm=%s covered=%d frame=%d rnp=%s",
                entry["id"], date, {k: round(v, 3) for k, v in entry["alignment_tm"].items()},
                len(entry["covered_query_residues"]), len(entry["frame_pairs"]),
                {k: round(v, 1) for k, v in scores.items()},
            )
    if not references:
        raise SystemExit("no usable references")
    bundle = {
        "version": sr.BUNDLE_VERSION,
        "model": args.model,
        "cutoff": cutoff,
        "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "query_cif": str(args.query_cif),
        "query_ligand": sr.query_ligand_definition(args.ligand_code),
        "references": references,
        "skipped": [{"id": s, "reason": r} for s, r in skipped],
    }
    out = sr.save_bundle(args.out, bundle)
    logger.info("wrote %s: %d references, %d skipped", out, len(references), len(skipped))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

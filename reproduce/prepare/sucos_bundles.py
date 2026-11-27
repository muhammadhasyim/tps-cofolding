"""SuCOS reference bundles: the training poses a Runs N' Poses cell compares its ligand with.

A bundle (``reproduce/data/sucos_refs/<system>/boltz2.json``, ``study.sucos.bundle`` of a campaign) holds the
sampled ligand's chemistry and, for each of the top-K training systems by ``sucos_shape_pocket_qcov`` released
before the model's training cutoff, the reference ligand (atoms, pharmacophore features, the inputs of the exact
score), the query residues that cover its pocket and the residue pairs that place it in the query's frame. The
candidates come from the Runs N' Poses neighbour table of the query system
(``<neighbours>/<query_system>.rnp_neighbours.csv``, fetched into ``reproduce/data/rnp_neighbours``); the
reference structures are read from the RCSB (``tps_cofolding.cvs.sucos.reference``, cached in
``$TPS_SUCOS_CACHE``, else ``cache/sucos`` of the working directory).

Commands:

``build``     one bundle (the ``scripts/build_sucos_reference_bundle.py`` of the working repository, commit
              2250fa4); the query is a structure in live numbering, e.g. ``native_live.cif`` of
              ``crystal_refs.py single``::

                  python -m reproduce.prepare.sucos_bundles build \\
                      --query-cif reproduce/data/xtal_refs/rnp_8c3u_t9c/native_live.cif --ligand-code T9C \\
                      --rnp-neighbours reproduce/data/rnp_neighbours/8c3u__1__1.A__1.C.rnp_neighbours.csv \\
                      --model boltz2 --top-k 8 --out reproduce/data/sucos_refs/rnp_8c3u_t9c/boltz2.json

``paper``     the three bundles of the Runs N' Poses cells, from ``--xtal-refs`` (the ``native_live.cif`` of each
              system) and ``--neighbours``, into ``--out``::

                  python -m reproduce.prepare.sucos_bundles paper --xtal-refs reproduce/data/xtal_refs \\
                      --neighbours reproduce/data/rnp_neighbours --out reproduce/data/sucos_refs

``upgrade``   add the exact-score blocks (bundle version 2) to version-1 bundles, references untouched.

The released bundles were built as version 1 (29 Sep and 7 Oct 2026) and upgraded to version 2 on 14 Oct 2026,
which put the exact-score blocks (``ligand_atom_names``, ``rdkit`` of each reference; ``static`` and ``molblock``
of the query ligand) at the end of their records. ``paper`` writes the keys in that order and takes the
``created`` time and the ``query_cif`` label of the released files (:data:`PAPER`), so a rebuild can be compared
with them text for text; ``build`` writes the order of a fresh version-2 bundle and the current time.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import logging
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger("sucos_bundles")

#: Training-set release cutoffs (PDB release date strictly before).
MODEL_CUTOFFS = {
    "boltz2": "2023-06-01",  # Boltz-2 (Runs N' Poses)
    "boltz1": "2021-09-30",
    "rnp2021": "2021-09-30",  # Runs N' Poses headline cutoff
}
#: Crystallisation additives and ions: Runs N' Poses scores proper ligands only.
ARTIFACT_CODES = frozenset({
    "EDO", "GOL", "PEG", "PGE", "PG4", "1PE", "P6G", "MPD", "DMS", "ACT", "ACE",
    "FMT", "IPA", "EOH", "MOH", "BME", "TRS", "EPE", "MES", "HEZ", "IMD", "CIT",
    "SO4", "PO4", "NO3", "CL", "NA", "K", "MG", "CA", "ZN", "MN", "NI", "CO",
    "CU", "FE", "IOD", "BR", "UNX", "UNL",
})
MIN_HEAVY_ATOMS = 6
SCORE_COLUMNS = ("pocket_qcov", "sucos_shape", "sucos_protein", "sucos_shape_pocket_qcov", "sucos_protein_pocket_qcov")
#: system -> query system of the neighbour table, ligand code, ``created`` and ``query_cif`` of the released bundle
PAPER = {
    "rnp_8a3a_kyr": ("8a3a__1__1.A__1.B", "KYR", "2026-09-29T05:23:47+00:00",
                     "cache/xtal_refs/rnp_8a3a_kyr/native_live.cif"),
    "rnp_8c3u_t9c": ("8c3u__1__1.A__1.C", "T9C", "2026-09-29T05:23:27+00:00",
                     "cache/xtal_refs/rnp_8c3u_t9c/native_live.cif"),
    "rnp_8cjg_uv3": ("8cjg__1__1.A__1.D", "UV3", "2026-10-07T14:32:23+00:00",
                     "cache/xtal_refs/rnp_8cjg_uv3/native_live.cif"),
}
#: key order of the released (upgraded version-1) records
UPGRADED_REFERENCE_KEYS = ("id", "source", "release_date", "ligand_code", "ligand_elements", "ligand_xyz", "features",
                           "covered_query_residues", "frame_pairs", "alignment_tm", "rnp_scores", "ligand_atom_names",
                           "rdkit")
UPGRADED_QUERY_KEYS = ("code", "atom_names", "elements", "features", "static", "molblock")


def neighbours_path(folder: Path, query_system: str) -> Path:
    return Path(folder) / f"{query_system}.rnp_neighbours.csv"


def rnp_candidates(path: Path, cutoff: str) -> list[dict[str, str]]:
    """Rows of a neighbour table released before ``cutoff``, best ``sucos_shape_pocket_qcov`` first."""
    with Path(path).open() as fh:
        rows = list(csv.DictReader(fh))
    rows = [r for r in rows if str(r["target_release_date"])[:10] < cutoff]
    rows.sort(key=lambda r: float(r["sucos_shape_pocket_qcov"] or 0.0), reverse=True)
    return rows


def build_bundle(query_cif: Path, ligand_code: str, *, model: str, rnp_neighbours: Path | None = None,
                 extra: list[str] = (), cutoff: str | None = None, top_k: int = 8, min_frame: int = 3,
                 min_tm: float = 0.3, created: str | None = None, query_label: str | None = None) -> dict[str, Any]:
    """A version-2 bundle (see the module docstring); ``created`` defaults to now, ``query_label`` to the path."""
    from tps_cofolding.cvs.sucos import reference as sr

    cutoff = cutoff or MODEL_CUTOFFS[model]
    query_chains, query_ligs = sr.read_system(query_cif, ligand_code=ligand_code)
    if not query_ligs:
        raise SystemExit(f"{query_cif}: no {ligand_code} ligand")
    candidates: list[tuple[str, str | None, dict[str, float]]] = []
    if rnp_neighbours is not None:
        for row in rnp_candidates(rnp_neighbours, cutoff):
            scores = {c: float(row[c]) for c in SCORE_COLUMNS if row.get(c) not in (None, "")}
            candidates.append((row["target_system"], str(row["target_release_date"])[:10], scores))
    candidates.extend((sid, None, {}) for sid in extra)
    references: list[dict] = []
    skipped: list[tuple[str, str]] = []
    n_rnp = 0
    for sid, date, scores in candidates:
        if date is not None and n_rnp >= top_k:
            continue
        try:
            ref_chains, ref_ligs = sr.reference_ligands(sid)
        except Exception as exc:  # noqa: BLE001 - record and continue down the list
            skipped.append((sid, f"{type(exc).__name__}: {exc}"))
            continue
        for lig in ref_ligs:
            if lig.code in ARTIFACT_CODES or len(lig.names) < MIN_HEAVY_ATOMS:
                skipped.append((f"{sid}:{lig.code}", "additive or too small"))
                continue
            try:
                entry = sr.build_reference_entry(
                    f"{sid}:{lig.code}", query_chains=query_chains, ref_chains=ref_chains, ligand=lig,
                    release_date=date, source="rnp" if date is not None else "extra", rnp_scores=scores, min_tm=min_tm,
                )
            except Exception as exc:  # noqa: BLE001
                skipped.append((f"{sid}:{lig.code}", f"{type(exc).__name__}: {exc}"))
                continue
            if entry is None:
                skipped.append((f"{sid}:{lig.code}", "no aligned pocket residues"))
                continue
            if len(entry["frame_pairs"]) < min_frame:
                skipped.append((f"{sid}:{lig.code}", f"only {len(entry['frame_pairs'])} pocket frame pairs"))
                continue
            references.append(entry)
            n_rnp += int(date is not None)
            logger.info("  + %-28s %s frame=%d", entry["id"], date, len(entry["frame_pairs"]))
    if not references:
        raise SystemExit("no usable references")
    return {
        "version": sr.BUNDLE_VERSION,
        "model": model,
        "cutoff": cutoff,
        "created": created or dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "query_cif": query_label or str(query_cif),
        "query_ligand": sr.query_ligand_definition(ligand_code),
        "references": references,
        "skipped": [{"id": s, "reason": r} for s, r in skipped],
    }


def in_upgraded_order(bundle: dict[str, Any]) -> dict[str, Any]:
    """The same bundle with its records in the key order of an upgraded version-1 bundle."""
    out = dict(bundle)
    out["query_ligand"] = {k: bundle["query_ligand"][k] for k in UPGRADED_QUERY_KEYS}
    out["references"] = [{k: ref[k] for k in UPGRADED_REFERENCE_KEYS} for ref in bundle["references"]]
    return out


def build_paper(xtal_refs: Path, neighbours: Path, out: Path, only: list[str] | None = None) -> list[Path]:
    from tps_cofolding.cvs.sucos import reference as sr

    written = []
    for name, (query_system, code, created, label) in PAPER.items():
        if only and name not in only:
            continue
        bundle = build_bundle(Path(xtal_refs) / name / "native_live.cif", code, model="boltz2",
                              rnp_neighbours=neighbours_path(neighbours, query_system), top_k=8,
                              created=created, query_label=label)
        written.append(sr.save_bundle(Path(out) / name / "boltz2.json", in_upgraded_order(bundle)))
    return written


def upgrade(paths: list[Path]) -> int:
    """Add the exact-score blocks to existing bundles; a ``.v<old>.json`` copy of each is kept."""
    from tps_cofolding.cvs.sucos import reference as sr

    for path in paths:
        bundle = sr.load_bundle(path)
        old = int(bundle.get("version", 0))
        bundle = sr.upgrade_bundle(bundle)
        if old < sr.BUNDLE_VERSION:
            path.with_suffix(f".v{old}.json").write_text(path.read_text())
        sr.save_bundle(path, bundle)
        logger.info("upgraded %s: version %d -> %d", path, old, bundle["version"])
    return 0


def main(argv: list[str] | None = None) -> int:
    from tps_cofolding.cvs.sucos import reference as sr

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="one bundle")
    b.add_argument("--query-cif", type=Path, required=True, help="the sampled system in live numbering")
    b.add_argument("--ligand-code", required=True, help="CCD code of the sampled ligand")
    b.add_argument("--rnp-neighbours", type=Path, help="Runs N' Poses neighbour table of the query system")
    b.add_argument("--extra", nargs="*", default=[], help="additional PLINDER-style system ids")
    b.add_argument("--model", choices=sorted(MODEL_CUTOFFS), required=True)
    b.add_argument("--cutoff", help="override the model's release-date cutoff (YYYY-MM-DD)")
    b.add_argument("--top-k", type=int, default=8)
    b.add_argument("--min-frame", type=int, default=3, help="skip references with fewer pocket frame pairs")
    b.add_argument("--min-tm", type=float, default=0.3)
    b.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("paper", help="the three bundles of the Runs N' Poses cells")
    p.add_argument("--xtal-refs", type=Path, default=Path("reproduce/data/xtal_refs"))
    p.add_argument("--neighbours", type=Path, default=Path("reproduce/data/rnp_neighbours"))
    p.add_argument("--out", type=Path, default=Path("reproduce/data/sucos_refs"))
    p.add_argument("--only", nargs="*", default=None)
    u = sub.add_parser("upgrade", help="add the exact-score blocks to version-1 bundles")
    u.add_argument("paths", nargs="+", type=Path)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stderr)
    if args.command == "upgrade":
        return upgrade(args.paths)
    if args.command == "paper":
        for path in build_paper(args.xtal_refs, args.neighbours, args.out, args.only):
            print("wrote", path)
        return 0
    bundle = build_bundle(args.query_cif, args.ligand_code, model=args.model, rnp_neighbours=args.rnp_neighbours,
                          extra=args.extra, cutoff=args.cutoff, top_k=args.top_k, min_frame=args.min_frame,
                          min_tm=args.min_tm)
    print("wrote", sr.save_bundle(args.out, bundle))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

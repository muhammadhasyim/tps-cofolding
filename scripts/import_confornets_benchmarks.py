#!/usr/bin/env python3
"""Import ConforNets / ConforMix multi-state assets into BenchmarkCase YAMLs.

Reads ``third_party/confornets/assets/*/references.csv`` (and optionally
ConforMix ``datasets/*.csv``) and writes suite manifests under
``data/benchmarks/confornets/``.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFORNETS_ASSETS = ROOT / "third_party" / "confornets" / "assets"
CONFORMIX_DATASETS = ROOT / "third_party" / "conformix" / "datasets"
OUT_DIR = ROOT / "data" / "benchmarks" / "confornets"

# ConforNets-protocol RMSD cutoffs (Å) from arXiv:2604.18559 appendix.
TAU_A = {
    "crypticpocket": 1.0,
    "domainmotion": 3.0,
    "ood60": 3.0,
    "membrane": 2.0,
    "foldswitching": 3.0,
    "gpcr": 2.0,
    "kinases": 2.0,
}


def _load_references_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _write_manifest(
    *,
    benchmark: str,
    test_case: str,
    ref_paths: dict[str, Path],
    tau: float,
) -> Path:
    case_id = f"confornets_{benchmark}_{test_case}".replace("-", "_")
    out = OUT_DIR / benchmark
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / f"{test_case}.yaml"

    references = {}
    for name, path in ref_paths.items():
        try:
            rel = str(path.relative_to(ROOT))
        except ValueError:
            rel = str(path)
        references[name] = {"native_x1_npz": rel}
    # Prefer rmsd_to_{state} CVs for dual-state recall.
    states = list(ref_paths.keys())
    cv = [f"rmsd_to_{s}" for s in states]

    payload = {
        "id": case_id,
        "tier": "multistate",
        "description": f"Imported ConforNets {benchmark} / {test_case}",
        "source": "third_party/confornets/assets",
        "references": references,
        "cv": cv,
        "thresholds": {"rmsd_success_a": float(tau)},
        "budget": {"b": 100, "n_boot": 100},
        "basins": {s: {"cv": f"rmsd_to_{s}", "tau_a": float(tau)} for s in states},
    }
    manifest_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return manifest_path


def import_confornets_benchmark(benchmark: str, *, limit: int | None = None) -> list[Path]:
    assets = CONFORNETS_ASSETS / benchmark
    ref_csv = assets / "references.csv"
    if not ref_csv.is_file():
        raise FileNotFoundError(f"missing {ref_csv}")
    rows = _load_references_csv(ref_csv)
    tau = TAU_A.get(benchmark, 3.0)
    written: list[Path] = []
    for i, row in enumerate(rows):
        if limit is not None and i >= limit:
            break
        # Column names vary slightly; be defensive.
        tc = row.get("test_case") or row.get("name") or row.get("id") or f"case_{i}"
        # Collect reference PDB/CIF paths if present under test_cases/
        tc_dir = assets / "test_cases" / tc / "reference"
        ref_paths: dict[str, Path] = {}
        if tc_dir.is_dir():
            files = sorted(list(tc_dir.glob("*.cif")) + list(tc_dir.glob("*.pdb")))
            for j, f in enumerate(files[:2]):
                ref_paths[f"state{j + 1}"] = f
        if len(ref_paths) < 2:
            # Fall back to CSV pdb id columns when files are not local yet.
            for key, col in (("state1", "pdbidchain_1"), ("state2", "pdbidchain_2")):
                if col in row and row[col]:
                    # Placeholder path — user must run preprocess / download.
                    ref_paths[key] = assets / "test_cases" / tc / "reference" / f"{row[col]}.cif"
        if len(ref_paths) < 2:
            continue
        written.append(_write_manifest(benchmark=benchmark, test_case=tc, ref_paths=ref_paths, tau=tau))
    return written


def import_conformix_datasets(*, limit: int | None = None) -> list[Path]:
    """Mirror ConforMix CSV lists into thin index JSON (manifests optional)."""
    if not CONFORMIX_DATASETS.is_dir():
        return []
    out = OUT_DIR / "conformix_index"
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for csv_path in sorted(CONFORMIX_DATASETS.glob("*.csv")):
        rows = _load_references_csv(csv_path)
        if limit is not None:
            rows = rows[:limit]
        dest = out / f"{csv_path.stem}.json"
        dest.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        written.append(dest)
    return written


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--benchmarks",
        nargs="*",
        default=["crypticpocket", "domainmotion", "foldswitching", "membrane", "ood60", "gpcr", "kinases"],
    )
    p.add_argument("--limit", type=int, default=None, help="Max test cases per benchmark")
    p.add_argument("--skip-conformix", action="store_true")
    args = p.parse_args(argv)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_written: list[Path] = []
    for bench in args.benchmarks:
        try:
            paths = import_confornets_benchmark(bench, limit=args.limit)
            print(f"{bench}: wrote {len(paths)} manifests")
            all_written.extend(paths)
        except FileNotFoundError as exc:
            print(f"skip {bench}: {exc}")
    if not args.skip_conformix:
        idx = import_conformix_datasets(limit=args.limit)
        print(f"conformix index files: {len(idx)}")
        all_written.extend(idx)

    index = {
        "n_manifests": len([p for p in all_written if p.suffix == ".yaml"]),
        "benchmarks": args.benchmarks,
        "tau_a": TAU_A,
    }
    (OUT_DIR / "import_index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"Done. Index -> {OUT_DIR / 'import_index.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Prep helpers for ConforNets crypticpocket targets in the TPS matrix."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from tps_cofolding.paths import repo_root

__all__ = [
    "adapt_tau_basins_to_boxes",
    "confornets_case_paths",
    "confornets_membrane_paths",
    "load_confornets_manifest",
    "write_adapted_manifest",
    "CRYPTICPOCKET_IDS",
    "MEMBRANE_IDS",
]

REPO_ROOT = repo_root()

CRYPTICPOCKET_IDS = ("O74933", "P0AEX9", "P79345")
MEMBRANE_IDS = ("slc39", "TM_0287v2")


def confornets_membrane_paths(case_id: str) -> dict[str, Path]:
    """Return standard paths for a ConforNets membrane case."""
    tid = str(case_id).strip()
    assets = (
        REPO_ROOT
        / "third_party"
        / "confornets"
        / "assets"
        / "membrane"
        / "test_cases"
        / tid
    )
    return {
        "assets": assets,
        "manifest": REPO_ROOT
        / "data"
        / "benchmarks"
        / "confornets"
        / "membrane"
        / f"{tid}.yaml",
        "boltz_yaml": REPO_ROOT / "data" / "boltz_yamls" / "confornets" / f"{tid}.yaml",
        "msa": REPO_ROOT / "cache" / "msa" / "confornets" / tid / "A.a3m",
        "prep_dir": REPO_ROOT / "cache" / "boltz_prep" / "confornets" / f"boltz_prep_{tid}",
        "native_dir": REPO_ROOT / "cache" / "bm_targets" / "confornets",
        "campaign_prep": REPO_ROOT
        / "data"
        / "campaigns"
        / "eval"
        / f"confornets_{tid}_prep.yaml",
        "query_json": assets / "query" / f"{tid}.json",
    }


def confornets_case_paths(uniprot_id: str) -> dict[str, Path]:
    """Return standard paths for a ConforNets crypticpocket case."""
    tid = str(uniprot_id).strip()
    assets = (
        REPO_ROOT
        / "third_party"
        / "confornets"
        / "assets"
        / "crypticpocket"
        / "test_cases"
        / tid
    )
    return {
        "assets": assets,
        "manifest": REPO_ROOT
        / "data"
        / "benchmarks"
        / "confornets"
        / "crypticpocket"
        / f"{tid}.yaml",
        "boltz_yaml": REPO_ROOT / "data" / "boltz_yamls" / "confornets" / f"{tid}.yaml",
        "msa": REPO_ROOT / "cache" / "msa" / "confornets" / tid / "A.a3m",
        "prep_dir": REPO_ROOT / "cache" / "boltz_prep" / "confornets" / f"boltz_prep_{tid}",
        "native_dir": REPO_ROOT / "cache" / "bm_targets" / "confornets",
        "campaign_prep": REPO_ROOT
        / "data"
        / "campaigns"
        / "eval"
        / f"confornets_{tid}_prep.yaml",
    }


def load_confornets_manifest(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"expected mapping in {path}")
    return data


def adapt_tau_basins_to_boxes(manifest: dict[str, Any]) -> dict[str, Any]:
    """Convert ConforNets ``{cv, tau_a}`` basins to TPS box ``{cv: [0, tau]}``.

    Distances in ConforNets manifests are in Angstrom; TPS CVs for
    ``rmsd_to_*`` are in nm, so ``tau_a`` is converted by ``/10``.
    """
    out = dict(manifest)
    basins_in = manifest.get("basins") or {}
    basins_out: dict[str, Any] = {}
    cv_names = list(manifest.get("cv") or [])
    for state, spec in basins_in.items():
        if not isinstance(spec, dict):
            basins_out[state] = spec
            continue
        # Already a box basin (list ranges)?
        if any(isinstance(v, (list, tuple)) for v in spec.values()):
            basins_out[state] = dict(spec)
            continue
        cv = str(spec.get("cv", f"rmsd_to_{state}"))
        tau_a = float(spec.get("tau_a", 1.0))
        tau_nm = tau_a / 10.0
        box: dict[str, list[float]] = {}
        for name in cv_names:
            if name == cv:
                box[name] = [0.0, tau_nm]
            else:
                # Outside the primary basin: far side of the plane
                box[name] = [tau_nm, 10.0]
        basins_out[state] = box
    out["basins"] = basins_out
    # Point references at native_x1 caches when present.
    refs = dict(manifest.get("references") or {})
    tid = str(manifest.get("id", "")).split("_")[-1]
    native_dir = REPO_ROOT / "cache" / "bm_targets" / "confornets"
    for state in list(refs):
        cache = native_dir / f"{tid}_{state}_native_x1.npz"
        if cache.is_file() or tid:
            refs[state] = {"native_x1_npz": str(cache.relative_to(REPO_ROOT))}
    out["references"] = refs
    # Drop MD FES (not available for these imports).
    out.pop("md_reference_fes", None)
    return out


def write_adapted_manifest(src: Path, dst: Path | None = None) -> Path:
    """Adapt and rewrite a ConforNets manifest (in place by default)."""
    data = load_confornets_manifest(src)
    adapted = adapt_tau_basins_to_boxes(data)
    out = dst if dst is not None else src
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(adapted, fh, sort_keys=False)
    return out

"""Benchmark-case manifest schema and YAML loader.

Implements the TPS-OPES Evaluation Suite plan, Section 4 (manifest schema).

Example manifest::

    id: mdd_1a9u_pli_leakage
    tier: pli_leakage
    references:
      bound:
        native_x1_npz: cache/bm_targets/mdd/1a9u_native_x1.npz
    cv: [ligand_rmsd, ligand_contacts]
    cv_reference_state: bound
    topo_npz: cache/boltz_prep/mdd/1a9u/processed/structures/1a9u.npz
    basins:
      bound:
        ligand_rmsd: [0.0, 0.25]
    target_state: bound
    thresholds:
      tau_rmsd_nm: 0.25
      lddt_pli_min: 0.8
    budget:
      b: 10
      b_precision: 25
      n_boot: 1000
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

__all__ = [
    "BenchmarkCase",
    "ReferenceSpec",
    "load_benchmark_case",
]

_VALID_TIERS = frozenset({"multistate", "pli_leakage", "transfer"})


@dataclass(frozen=True)
class ReferenceSpec:
    """One named reference structure for a benchmark case."""

    native_x1_npz: str
    region_atom_indices: tuple[int, ...] | None = None  # None = whole structure


@dataclass(frozen=True)
class BenchmarkCase:
    """One benchmark case manifest (see docs/... plan Section 4 for schema rationale)."""

    id: str
    tier: str  # "multistate" | "pli_leakage" | "transfer" -- validated against this set
    references: dict[str, ReferenceSpec]  # state name -> reference spec
    cv: tuple[str, ...] = ()  # generic CV names, e.g. ("ligand_rmsd","ligand_contacts")
    cv_reference_state: str | None = None  # which `references` key to use for generic CVs
    ca_indices: tuple[int, ...] | None = None  # for rg/rmsd generic CVs
    topo_npz: str | None = None  # for ligand_rmsd/ligand_contacts generic CVs
    basins: dict[str, dict[str, tuple[float, float]]] = field(default_factory=dict)
    thresholds: dict[str, Any] = field(default_factory=dict)
    target_state: str | None = None
    stratification: dict[str, Any] = field(default_factory=dict)
    budget: dict[str, int] = field(default_factory=dict)
    md_reference_fes: str | None = None
    manifest_path: str | None = None  # set by the loader, for error messages / provenance


def _require_str(data: dict[str, Any], key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"benchmark manifest requires non-empty string field {key!r}")
    return value.strip()


def _parse_reference_spec(state_name: str, raw: Any) -> ReferenceSpec:
    if not isinstance(raw, dict):
        raise ValueError(
            f"references[{state_name!r}] must be a mapping with native_x1_npz"
        )
    if "native_x1_npz" not in raw:
        raise ValueError(
            f"references[{state_name!r}] missing required key native_x1_npz"
        )
    native_x1_npz = raw["native_x1_npz"]
    if not isinstance(native_x1_npz, str) or not native_x1_npz.strip():
        raise ValueError(
            f"references[{state_name!r}].native_x1_npz must be a non-empty string"
        )
    region: tuple[int, ...] | None = None
    if "region_atom_indices" in raw and raw["region_atom_indices"] is not None:
        indices = raw["region_atom_indices"]
        if not isinstance(indices, (list, tuple)):
            raise ValueError(
                f"references[{state_name!r}].region_atom_indices must be a list of ints"
            )
        region = tuple(int(i) for i in indices)
    return ReferenceSpec(
        native_x1_npz=native_x1_npz.strip(),
        region_atom_indices=region,
    )


def _parse_basin_ranges(
    basins_raw: Any,
) -> dict[str, dict[str, tuple[float, float]]]:
    if basins_raw is None:
        return {}
    if not isinstance(basins_raw, dict):
        raise ValueError("basins must be a mapping of basin name -> {cv_name: [lo, hi]}")
    basins: dict[str, dict[str, tuple[float, float]]] = {}
    for basin_name, cv_ranges in basins_raw.items():
        if not isinstance(cv_ranges, dict):
            raise ValueError(f"basins[{basin_name!r}] must be a mapping of cv_name -> [lo, hi]")
        parsed: dict[str, tuple[float, float]] = {}
        for cv_name, bounds in cv_ranges.items():
            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                raise ValueError(
                    f"basins[{basin_name!r}][{cv_name!r}] must be a 2-element [lo, hi] list"
                )
            lo, hi = float(bounds[0]), float(bounds[1])
            if lo > hi:
                raise ValueError(
                    f"basins[{basin_name!r}][{cv_name!r}] has lo > hi: [{lo}, {hi}]"
                )
            parsed[str(cv_name)] = (lo, hi)
        basins[str(basin_name)] = parsed
    return basins


def _parse_optional_int_tuple(raw: Any, field_name: str) -> tuple[int, ...] | None:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"{field_name} must be a list of ints or null")
    return tuple(int(i) for i in raw)


def load_benchmark_case(path: str | Path) -> BenchmarkCase:
    """Parse and validate a YAML benchmark-case manifest into a BenchmarkCase."""
    resolved = Path(path).expanduser().resolve()
    with resolved.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise TypeError(f"Expected YAML mapping in {resolved}, got {type(data).__name__}")

    case_id = _require_str(data, "id")
    tier = _require_str(data, "tier")
    if tier not in _VALID_TIERS:
        raise ValueError(
            f"tier {tier!r} is invalid; allowed: {sorted(_VALID_TIERS)}"
        )

    references_raw = data.get("references")
    if not isinstance(references_raw, dict) or not references_raw:
        raise ValueError("references must be a non-empty mapping")
    references = {
        str(name): _parse_reference_spec(str(name), spec)
        for name, spec in references_raw.items()
    }

    cv_raw = data.get("cv") or []
    if not isinstance(cv_raw, (list, tuple)):
        raise ValueError("cv must be a list of CV name strings")
    cv = tuple(str(c).strip() for c in cv_raw if str(c).strip())

    cv_reference_state = data.get("cv_reference_state")
    if cv_reference_state is not None:
        cv_reference_state = str(cv_reference_state).strip() or None

    ca_indices = _parse_optional_int_tuple(data.get("ca_indices"), "ca_indices")

    topo_npz = data.get("topo_npz")
    if topo_npz is not None:
        topo_npz = str(topo_npz).strip() or None

    basins = _parse_basin_ranges(data.get("basins"))

    thresholds = data.get("thresholds") or {}
    if not isinstance(thresholds, dict):
        raise ValueError("thresholds must be a mapping")

    target_state = data.get("target_state")
    if target_state is not None:
        target_state = str(target_state).strip() or None

    stratification = data.get("stratification") or {}
    if not isinstance(stratification, dict):
        raise ValueError("stratification must be a mapping")

    budget_raw = data.get("budget") or {}
    if not isinstance(budget_raw, dict):
        raise ValueError("budget must be a mapping")
    budget = {str(k): int(v) for k, v in budget_raw.items()}

    md_reference_fes = data.get("md_reference_fes")
    if md_reference_fes is not None:
        md_reference_fes = str(md_reference_fes).strip() or None

    case = BenchmarkCase(
        id=case_id,
        tier=tier,
        references=references,
        cv=cv,
        cv_reference_state=cv_reference_state,
        ca_indices=ca_indices,
        topo_npz=topo_npz,
        basins=basins,
        thresholds=thresholds,
        target_state=target_state,
        stratification=stratification,
        budget=budget,
        md_reference_fes=md_reference_fes,
        manifest_path=str(resolved),
    )
    from tps_cofolding.evaluation.suite.cv_builder import validate_case_cv_entries

    validate_case_cv_entries(case)
    return case

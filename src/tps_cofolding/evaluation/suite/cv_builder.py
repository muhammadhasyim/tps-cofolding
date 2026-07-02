"""Build TPS/OPES bias CV functions from benchmark-case manifests."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tps_cofolding.backends.boltz.cv_factory import SINGLE_CV_NAMES
from tps_cofolding.evaluation.suite.config import BenchmarkCase, ReferenceSpec
from tps_cofolding.physics.bias.cv_registry import (
    ReferenceStateTensors,
    is_rmsd_to_state_cv_name,
    make_gpu_cv_fn_from_specs,
    rmsd_to_state_from_cv_name,
)

__all__ = [
    "build_reference_state_tensors",
    "case_has_generic_cvs",
    "case_requires_topo_npz",
    "make_benchmark_case_cv_fn",
    "native_case_cv_values",
    "validate_case_cv_entries",
]

_LIGAND_CV_NAMES = frozenset(
    name for name in SINGLE_CV_NAMES if name.startswith("ligand_") or name.startswith("funnel_")
)


def case_has_generic_cvs(case: BenchmarkCase) -> bool:
    """True when ``case.cv`` includes any non-``rmsd_to_*`` CV name."""
    return any(not is_rmsd_to_state_cv_name(name) for name in case.cv)


def case_requires_topo_npz(case: BenchmarkCase) -> bool:
    """True when ``case.cv`` includes ligand/funnel CVs that need ``topo_npz``."""
    return any(
        name in _LIGAND_CV_NAMES
        for name in case.cv
        if not is_rmsd_to_state_cv_name(name)
    )


def validate_case_cv_entries(case: BenchmarkCase) -> None:
    """Validate manifest ``cv`` entries against ``references`` and dependencies."""
    if not case.cv:
        return

    for cv_name in case.cv:
        if is_rmsd_to_state_cv_name(cv_name):
            state = rmsd_to_state_from_cv_name(cv_name)
            if state not in case.references:
                raise ValueError(
                    f"cv {cv_name!r} references unknown state {state!r}; "
                    f"available: {sorted(case.references)}",
                )

    if case_has_generic_cvs(case):
        if case.cv_reference_state is None:
            raise ValueError(
                "cv_reference_state is required when cv includes generic CV names",
            )
        if case.cv_reference_state not in case.references:
            raise ValueError(
                f"cv_reference_state {case.cv_reference_state!r} not in references "
                f"{sorted(case.references)}",
            )

    if case_requires_topo_npz(case) and not case.topo_npz:
        raise ValueError(
            "topo_npz is required when cv includes ligand or funnel CV names",
        )


def _region_atom_mask(
    region_atom_indices: tuple[int, ...] | None,
    n_atoms: int,
) -> torch.Tensor | None:
    if region_atom_indices is None:
        return None
    mask = torch.zeros(n_atoms, dtype=torch.bool)
    mask[list(region_atom_indices)] = True
    return mask


def build_reference_state_tensors(
    references: dict[str, np.ndarray],
    reference_specs: dict[str, ReferenceSpec],
) -> dict[str, ReferenceStateTensors]:
    """Build GPU reference tensors keyed by state name for ``rmsd_to_*`` bias CVs."""
    out: dict[str, ReferenceStateTensors] = {}
    for state_name, coords in references.items():
        spec = reference_specs[state_name]
        arr = np.asarray(coords, dtype=np.float64)
        if arr.ndim == 3:
            arr = arr[0]
        ref_t = torch.as_tensor(arr, dtype=torch.float64)
        mask = _region_atom_mask(spec.region_atom_indices, int(ref_t.shape[0]))
        out[state_name] = (ref_t, mask)
    return out


def make_benchmark_case_cv_fn(
    case: BenchmarkCase,
    references: dict[str, np.ndarray],
) -> tuple[Callable[[torch.Tensor], torch.Tensor], tuple[str, ...], int]:
    """Build the TPS/OPES ``cv_fn`` declared by a benchmark-case manifest."""
    validate_case_cv_entries(case)
    if not case.cv:
        raise ValueError("case.cv must be non-empty to build a bias CV function")

    kwargs: dict[str, Any] = {
        "reference_states": build_reference_state_tensors(references, case.references),
    }
    if case_has_generic_cvs(case):
        ref_state = case.cv_reference_state
        assert ref_state is not None
        kwargs["reference_coords"] = references[ref_state]
        if case.ca_indices is not None:
            kwargs["ca_indices"] = case.ca_indices
    if case.topo_npz is not None:
        kwargs["topo_npz"] = case.topo_npz

    cv_fn, names, ndim = make_gpu_cv_fn_from_specs(
        list(case.cv),
        scale_distance_to_nm=True,
        **kwargs,
    )
    return cv_fn, tuple(names), ndim


def native_case_cv_values(
    case: BenchmarkCase,
    references: dict[str, np.ndarray],
    native_ang: np.ndarray,
    *,
    topo_npz: Path | str | None = None,
) -> tuple[float, ...]:
    """Evaluate manifest bias CVs on the native structure (FES plot markers)."""
    if topo_npz is not None and case.topo_npz is None:
        case = replace(case, topo_npz=str(topo_npz))
    cv_fn, names, _ = make_benchmark_case_cv_fn(case, references)
    native = torch.as_tensor(np.asarray(native_ang, dtype=np.float64), dtype=torch.float64)
    if native.ndim == 2:
        native = native.unsqueeze(0)
    cv = cv_fn(native)
    if cv.ndim == 0:
        return (float(cv.item()),)
    return tuple(float(v) for v in cv.detach().reshape(-1).tolist())

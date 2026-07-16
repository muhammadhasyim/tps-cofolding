"""Build cofolding TPS kernels and Boltzmann energy functions for eval drivers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from tps_cofolding.backends.base import CofoldBackendCapability
from tps_cofolding.backends.factory import BackendName, build_tps_kernel_from_session, capability_for_session
from tps_cofolding.evaluation.tps.kernel import TPSForwardKernel
from tps_cofolding.paths import repo_root, resolve_repo_path
from tps_cofolding.physics.forcefield import EnergyBackendName, build_energy_fn, resolve_energy_backend
from tps_cofolding.physics.forcefield.bead_types import AmaroBeadAssignment, assign_amaro_bead_types
from tps_cofolding.physics.forcefield.bead_types_topology import (
    assign_amaro_bead_types_from_all_atom_topology,
)

__all__ = [
    "BackendName",
    "EnergyBackendName",
    "build_boltzmann_energy_fn",
    "build_eval_tps_kernel",
    "capability_for_eval_session",
    "default_energy_artifact_path",
    "assign_amaro_bead_types_from_boltz_feats",
    "resolve_cli_backend",
]

_ARTIFACT_ROOT = Path("data/energy_artifacts")


def resolve_cli_backend(
    *,
    backend: str | None = None,
    kernel: str | None = None,
) -> BackendName:
    """Map legacy ``--kernel boltz`` or explicit ``--backend`` to a backend name."""
    if backend is not None:
        name = str(backend).strip().lower()
        if name in {"boltz", "boltz2"}:
            return "boltz2"
        if name in {"decaf", "decaf_boltz1"}:
            return "decaf_boltz1"
        if name == "protenix":
            return "protenix"
        raise ValueError(
            f"unknown backend {backend!r}; expected boltz2, decaf_boltz1, or protenix"
        )
    if kernel is not None and str(kernel).strip().lower() == "boltz":
        return "boltz2"
    if kernel is not None and str(kernel).strip().lower() == "controller":
        raise ValueError("controller kernel is not supported in tps-cofolding v1; use --backend boltz2")
    return "boltz2"


def capability_for_eval_session(session: object, backend: BackendName) -> CofoldBackendCapability:
    return capability_for_session(session, backend)


def build_eval_tps_kernel(
    session: object,
    backend: BackendName,
    *,
    n_sde_steps: int | None = None,
) -> TPSForwardKernel:
    return build_tps_kernel_from_session(session, backend, n_sde_steps=n_sde_steps)


def default_energy_artifact_path(
    target_name: str,
    resolved_backend: str,
    *,
    repo: Path | None = None,
) -> Path:
    """Return the default baked-parameter path for a target."""
    root = repo if repo is not None else repo_root()
    if resolved_backend == "gb99dms":
        subdir = "gb99dms"
    else:
        subdir = "torchmd_amber"
    return resolve_repo_path(_ARTIFACT_ROOT / subdir / f"{target_name}.pt", root=root)


_BOLTZ_ELEMENT_SYMBOLS = (
    "",
    "H",
    "He",
    "Li",
    "Be",
    "B",
    "C",
    "N",
    "O",
    "F",
    "Ne",
    "Na",
    "Mg",
    "Al",
    "Si",
    "P",
    "S",
    "Cl",
)


def assign_amaro_bead_types_from_boltz_feats(feats: dict) -> AmaroBeadAssignment:
    """Build AMARO bead assignment from a Boltz featurizer ``feats`` dict.

    Boltz pads every batch to a fixed atom-slot count; padded slots have
    ``ref_element`` argmax to index ``0`` (the empty-string placeholder in
    ``_BOLTZ_ELEMENT_SYMBOLS``).  ``assign_amaro_bead_types`` treats any
    element string not in ``{"H", "D"}`` as heavy, so without masking these
    padding slots are misclassified as heavy atoms with an invalid AMARO
    bead type -- feeding an out-of-range embedding index into the AMARO
    TensorNet model and producing ``NaN`` energies.  Explicitly zeroing the
    ``heavy_mask`` for non-real slots keeps AMARO scoring restricted to the
    atoms Boltz actually placed.
    """
    ref_el = feats["ref_element"]
    if ref_el.ndim == 3:
        el_idx = ref_el.argmax(dim=-1).reshape(-1).cpu().numpy()
    else:
        el_idx = ref_el.reshape(-1).cpu().numpy()
    elements = np.array(
        [
            _BOLTZ_ELEMENT_SYMBOLS[int(i)] if int(i) < len(_BOLTZ_ELEMENT_SYMBOLS) else "C"
            for i in el_idx
        ],
        dtype=str,
    )
    assignment = assign_amaro_bead_types(elements=elements)

    pad = feats.get("atom_pad_mask")
    if pad is not None:
        pad_np = pad.reshape(-1).detach().cpu().numpy().astype(bool)
        if pad_np.shape[0] == assignment.heavy_mask.shape[0]:
            assignment.heavy_mask[~pad_np] = False
    return assignment


def _amaro_bead_assignment_from_topology(topo: Any) -> AmaroBeadAssignment:
    if hasattr(topo, "atom_keys") and hasattr(topo, "atomic_numbers"):
        return assign_amaro_bead_types_from_all_atom_topology(topo)
    elements = np.asarray(getattr(topo, "elements", []), dtype=str)
    atom_names = getattr(topo, "atom_names", None)
    resnames = getattr(topo, "resnames", None)
    if atom_names is not None:
        atom_names = np.asarray(atom_names, dtype=str)
    if resnames is not None:
        resnames = np.asarray(resnames, dtype=str)
    return assign_amaro_bead_types(
        elements=elements,
        atom_names=atom_names,
        resnames=resnames,
    )


def build_boltzmann_energy_fn(
    capability: CofoldBackendCapability,
    *,
    energy_backend: EnergyBackendName = "auto",
    artifact_path: Path | str | None = None,
    target_name: str | None = None,
    amaro_checkpoint: Path | str | None = None,
    amaro_bead_assignment: AmaroBeadAssignment | None = None,
    all_atom_topology: Any | None = None,
    device: str | object = "cpu",
    amaro_device: str | object | None = None,
    cache_dir: Path | str | None = None,
    repo: Path | None = None,
) -> tuple[Any | None, dict[str, Any]]:
    """Build optional ``energy_fn`` and metadata for Boltzmann-sampling TPS.

    AMARO scoring uses ``amaro_device`` when set, otherwise ``device`` (no longer
    forced to CPU). Pass ``amaro_device="cpu"`` to restore the previous default
    on nodes where torchmd-net GPU kernels are unavailable.
    """
    resolved = resolve_energy_backend(energy_backend, capability)
    meta: dict[str, Any] = {
        "energy_backend_requested": energy_backend,
        "energy_backend_resolved": resolved,
        "amaro_uncalibrated_absolute": resolved == "amaro",
    }
    if resolved is None:
        return None, meta

    artifact = artifact_path
    if artifact is None and resolved in {"amber_gb", "gb99dms"}:
        if target_name is None:
            raise ValueError(
                f"energy backend {resolved!r} requires --energy-artifact or --target "
                "for default artifact lookup"
            )
        artifact = default_energy_artifact_path(target_name, resolved, repo=repo)
    if artifact is not None:
        meta["energy_artifact"] = str(Path(artifact).resolve())

    beads = amaro_bead_assignment
    if resolved == "amaro" and beads is None:
        if all_atom_topology is None:
            raise ValueError("AMARO energy backend requires all_atom_topology or amaro_bead_assignment")
        beads = _amaro_bead_assignment_from_topology(all_atom_topology)

    energy_device: str | object = (
        amaro_device if (resolved == "amaro" and amaro_device is not None) else device
    )

    energy_fn = build_energy_fn(
        capability,
        energy_backend=energy_backend,
        artifact_path=artifact,
        amaro_checkpoint=amaro_checkpoint,
        amaro_bead_assignment=beads,
        device=energy_device,
        cache_dir=cache_dir,
    )
    if resolved == "amaro":
        meta["amaro_device"] = str(energy_device)
    return energy_fn, meta

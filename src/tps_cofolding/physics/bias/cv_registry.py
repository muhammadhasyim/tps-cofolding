"""Named, on-device collective-variable registry shared by every bias engine.

A single CV spec (a plain name string, or a small dict for parameterized
CVs) produces the *same* GPU-native scalar values regardless of whether the
consuming bias is :class:`~tps_cofolding.physics.bias.opes_gpu.TorchOPESBias`
or :class:`~tps_cofolding.physics.bias.plumed_bias.PlumedBias` — the whole
point being that swapping ``engine: torch`` <-> ``engine: plumed`` (or OPES
<-> RESTRAINT <-> METAD) never requires touching CV code.

Extends the existing single-CV factory
(:mod:`tps_cofolding.backends.boltz.cv_factory`) with parameterized,
PLUMED-parity primitives (``distance``, ``coordination``, ``torsion``) that
need explicit atom indices rather than a fixed signature.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tps_cofolding.backends.boltz.cv_geometric import (
    coordination_number_from_coords,
    distance_from_coords,
    radius_of_gyration_from_coords,
    rmsd_to_reference_from_coords,
    torsion_from_coords,
)

CVSpec = "str | Mapping[str, Any]"

# CV names handled directly by this module's parameterized primitives, on
# top of everything already in cv_factory.SINGLE_CV_NAMES (rg, rmsd,
# ligand_rmsd, ligand_contacts, ...).
PARAMETERIZED_CV_TYPES: tuple[str, ...] = ("distance", "coordination", "torsion")

_ANGSTROM_TO_NM = 0.1
_NM_DISTANCE_CV_TYPES: frozenset[str] = frozenset(
    {
        "rg",
        "rmsd",
        "ligand_rmsd",
        "ligand_pocket_dist",
        "funnel_proj",
        "funnel_radial",
        "funnel_wall",
        "ligand_rho",
        "end_to_end",
        "distance",
    },
)


def _spec_type(spec: CVSpec) -> str:
    if isinstance(spec, str):
        return spec
    return str(spec["type"])


def spec_name(spec: CVSpec) -> str:
    """Human-readable CV name for logging / PLUMED EXTRACV labels."""
    if isinstance(spec, str):
        return spec
    return str(spec.get("name") or spec["type"])


def build_cv(spec: CVSpec, **factory_kwargs: Any) -> Callable[[torch.Tensor], torch.Tensor]:
    """Build a single scalar GPU CV function from a name or parameterized spec.

    Parameters
    ----------
    spec
        Either a plain CV name (resolved via
        :func:`tps_cofolding.backends.boltz.cv_factory.make_cv_function`,
        e.g. ``"rg"``, ``"rmsd"``, ``"ligand_rmsd"``) or a mapping with a
        ``"type"`` key selecting one of :data:`PARAMETERIZED_CV_TYPES`
        plus its parameters, e.g. ``{"type": "distance", "atoms": [0, 12]}``.
    **factory_kwargs
        Forwarded to :func:`make_cv_function` for plain-name specs (e.g.
        ``reference_coords=...`` for ``"rmsd"``).
    """
    cv_type = _spec_type(spec)

    if cv_type == "distance":
        assert isinstance(spec, Mapping)
        i, j = (int(a) for a in spec["atoms"])

        def _distance(coords: torch.Tensor) -> torch.Tensor:
            return distance_from_coords(coords, i, j)

        return _distance

    if cv_type == "coordination":
        assert isinstance(spec, Mapping)
        group_a = torch.as_tensor([int(a) for a in spec["group_a"]], dtype=torch.long)
        group_b = torch.as_tensor([int(a) for a in spec["group_b"]], dtype=torch.long)
        r0 = float(spec.get("r0", 3.5))
        nn = int(spec.get("nn", 6))
        mm = int(spec.get("mm", 12))

        def _coordination(coords: torch.Tensor) -> torch.Tensor:
            return coordination_number_from_coords(
                coords, group_a, group_b, r0=r0, nn=nn, mm=mm,
            )

        return _coordination

    if cv_type == "torsion":
        assert isinstance(spec, Mapping)
        atoms = [int(a) for a in spec["atoms"]]
        if len(atoms) != 4:
            raise ValueError(f"torsion CV requires exactly 4 atom indices, got {atoms}")

        def _torsion(coords: torch.Tensor) -> torch.Tensor:
            return torsion_from_coords(coords, atoms)

        return _torsion

    if cv_type == "rg":
        atom_mask = factory_kwargs.get("atom_mask")

        def _rg(coords: torch.Tensor) -> torch.Tensor:
            return radius_of_gyration_from_coords(coords, atom_mask)

        return _rg

    if cv_type == "rmsd":
        reference_coords = factory_kwargs.get("reference_coords")
        if reference_coords is None:
            raise ValueError("RMSD CV requires reference_coords.")
        atom_mask = factory_kwargs.get("atom_mask")

        def _rmsd(coords: torch.Tensor) -> torch.Tensor:
            return rmsd_to_reference_from_coords(coords, reference_coords, atom_mask)

        return _rmsd

    from tps_cofolding.backends.boltz.cv_factory import make_cv_function  # noqa: PLC0415

    return make_cv_function(cv_type, **factory_kwargs)


def build_multi_cv(
    specs: Sequence[CVSpec],
    **factory_kwargs: Any,
) -> tuple[Callable[[torch.Tensor], torch.Tensor], int]:
    """Build a vector CV function ``coords -> Tensor(ndim,)`` from a spec list.

    ``ndim == 1`` returns a scalar (0-dim) tensor, matching
    :func:`tps_cofolding.backends.boltz.cv_factory.make_multi_cv_function`.
    """
    fns = [build_cv(spec, **factory_kwargs) for spec in specs]
    if len(fns) == 1:
        fn0 = fns[0]

        def _scalar(coords: torch.Tensor) -> torch.Tensor:
            return fn0(coords)

        return _scalar, 1

    def _vector(coords: torch.Tensor) -> torch.Tensor:
        parts = [fn(coords) for fn in fns]
        device = parts[0].device if hasattr(parts[0], "device") else torch.device("cpu")
        return torch.stack([
            p if isinstance(p, torch.Tensor) else torch.tensor(float(p), device=device)
            for p in parts
        ])

    return _vector, len(fns)


def cv_names(specs: Sequence[CVSpec]) -> list[str]:
    """Return the PLUMED EXTRACV / logging name for each spec, in order."""
    return [spec_name(s) for s in specs]


def _reference_coords_tensor(
    reference_coords: np.ndarray | torch.Tensor,
) -> torch.Tensor:
    ref = reference_coords
    if not isinstance(ref, torch.Tensor):
        arr = np.asarray(ref, dtype=np.float64)
        if arr.ndim == 3:
            arr = arr[0]
        return torch.as_tensor(arr, dtype=torch.float64)
    if ref.ndim == 3:
        return ref[0]
    return ref


def _ca_indices_atom_mask(
    ca_indices: np.ndarray | torch.Tensor,
    n_atoms: int,
) -> torch.Tensor:
    if isinstance(ca_indices, torch.Tensor):
        idx = ca_indices.detach().cpu().to(dtype=torch.long)
    else:
        idx = torch.as_tensor(np.asarray(ca_indices, dtype=np.int64), dtype=torch.long)
    mask = torch.zeros(n_atoms, dtype=torch.bool)
    mask[idx] = True
    return mask


def _prepare_factory_kwargs(
    *,
    reference_coords: np.ndarray | torch.Tensor | None = None,
    ca_indices: np.ndarray | torch.Tensor | None = None,
    topo_npz: str | Path | None = None,
    **factory_kwargs: Any,
) -> dict[str, Any]:
    """Normalize TPS-loop kwargs into :func:`build_multi_cv` factory arguments."""
    kwargs = dict(factory_kwargs)
    if reference_coords is not None:
        ref_t = _reference_coords_tensor(reference_coords)
        kwargs["reference_coords"] = ref_t
        if ca_indices is not None:
            kwargs["atom_mask"] = _ca_indices_atom_mask(ca_indices, int(ref_t.shape[0]))
    if topo_npz is not None:
        kwargs["topo_npz"] = Path(topo_npz)
    return kwargs


def make_gpu_cv_fn_from_specs(
    specs: Sequence[CVSpec],
    *,
    reference_coords: np.ndarray | torch.Tensor | None = None,
    ca_indices: np.ndarray | torch.Tensor | None = None,
    topo_npz: str | Path | None = None,
    scale_distance_to_nm: bool = False,
    dtype: torch.dtype = torch.float64,
    **factory_kwargs: Any,
) -> tuple[Callable[[torch.Tensor], torch.Tensor], list[str], int]:
    """Build a multi-CV GPU function for TPS / bias engines from named specs.

    Returns ``(cv_fn, cv_names, ndim)`` where ``cv_fn(coords)`` evaluates all
    requested CVs on-device (no host round-trip in the hot path).
    """
    kwargs = _prepare_factory_kwargs(
        reference_coords=reference_coords,
        ca_indices=ca_indices,
        topo_npz=topo_npz,
        **factory_kwargs,
    )
    cv_fn, ndim = build_multi_cv(list(specs), **kwargs)
    names = cv_names(specs)

    if not scale_distance_to_nm:
        def _cast(coords: torch.Tensor) -> torch.Tensor:
            out = cv_fn(coords)
            return out.to(device=coords.device, dtype=dtype)

        return _cast, names, ndim

    scales = [
        _ANGSTROM_TO_NM if _spec_type(spec) in _NM_DISTANCE_CV_TYPES else 1.0
        for spec in specs
    ]

    def _scaled(coords: torch.Tensor) -> torch.Tensor:
        out = cv_fn(coords)
        if ndim == 1:
            return (out * scales[0]).to(device=coords.device, dtype=dtype)
        scale_t = torch.tensor(scales, device=out.device, dtype=out.dtype)
        return (out * scale_t).to(device=coords.device, dtype=dtype)

    return _scaled, names, ndim


__all__ = [
    "PARAMETERIZED_CV_TYPES",
    "CVSpec",
    "build_cv",
    "build_multi_cv",
    "cv_names",
    "make_gpu_cv_fn_from_specs",
    "spec_name",
]

"""Names and specs of collective variables, mapped to their builders.

A single CV spec (a plain name string, or a small dict for parameterized
CVs) produces the *same* GPU-native scalar values whichever bias consumes
them, so swapping the bias method (OPES <-> restraint) never requires
touching CV code.

Extends the existing single-CV factory
(:mod:`tps_cofolding.cvs.builders`) with parameterized,
PLUMED-parity primitives (``distance``, ``coordination``, ``torsion``) that
need explicit atom indices rather than a fixed signature.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tps_cofolding.cvs.contacts import coordination_number_from_coords
from tps_cofolding.cvs.distances import distance_from_coords, torsion_from_coords
from tps_cofolding.cvs.gyration import radius_of_gyration_from_coords

CVSpec = "str | Mapping[str, Any]"

logger = logging.getLogger(__name__)

# CV names handled directly by this module's parameterized primitives, on
# top of everything already in cv_factory.SINGLE_CV_NAMES (rg, rmsd,
# ligand_rmsd, ligand_contacts, ...).
PARAMETERIZED_CV_TYPES: tuple[str, ...] = (
    "distance",
    "coordination",
    "torsion",
    "rmsd_to_state",
)

_RMSD_TO_STATE_PREFIX = "rmsd_to_"
#: ``domain_distance_<a>_<b>`` / ``domain_angle_<a>_<b>_<c>``: prefix -> (CV type, number of domains).
_DOMAIN_CV_PREFIXES: dict[str, tuple[str, int]] = {
    "domain_distance_": ("domain_distance", 2),
    "domain_angle_": ("domain_angle", 3),
}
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
        "domain_distance",
    },
)

ReferenceStateTensors = tuple[torch.Tensor, torch.Tensor | None]


def is_rmsd_to_state_cv_name(name: str) -> bool:
    """True when ``name`` is a per-reference Kabsch RMSD CV (``rmsd_to_{state}``)."""
    return name.startswith(_RMSD_TO_STATE_PREFIX) and len(name) > len(_RMSD_TO_STATE_PREFIX)


def rmsd_to_state_from_cv_name(name: str) -> str:
    """Return reference-state key from ``rmsd_to_{state}`` CV name."""
    if not is_rmsd_to_state_cv_name(name):
        raise ValueError(f"not an rmsd_to_* CV name: {name!r}")
    return name[len(_RMSD_TO_STATE_PREFIX) :]


def domain_cv_parts(name: str) -> tuple[str, tuple[str, ...]] | None:
    """``("domain_distance", (a, b))`` or ``("domain_angle", (a, b, c))`` for a domain CV name, else None.

    The domains are named in ``study.domains``; their names carry no underscore.
    """
    for prefix, (cv_type, n_domains) in _DOMAIN_CV_PREFIXES.items():
        if name.startswith(prefix):
            parts = tuple(name[len(prefix) :].split("_"))
            if len(parts) == n_domains and all(parts):
                return cv_type, parts
    return None


def is_domain_cv_name(name: str) -> bool:
    """True for ``domain_distance_<a>_<b>`` and ``domain_angle_<a>_<b>_<c>``."""
    return domain_cv_parts(name) is not None


def _spec_type(spec: CVSpec) -> str:
    if isinstance(spec, str):
        if is_rmsd_to_state_cv_name(spec):
            return "rmsd_to_state"
        parts = domain_cv_parts(spec)
        if parts is not None:
            return parts[0]
        return spec
    return str(spec["type"])


def spec_name(spec: CVSpec) -> str:
    """Human-readable CV name for logging and column labels."""
    if isinstance(spec, str):
        return spec
    return str(spec.get("name") or spec["type"])


def _is_nm_distance_spec(spec: CVSpec) -> bool:
    cv_type = _spec_type(spec)
    if cv_type == "rmsd_to_state":
        return True
    return cv_type in _NM_DISTANCE_CV_TYPES


def _coords_batch_3d(coords: torch.Tensor) -> torch.Tensor:
    if coords.dim() == 2:
        return coords.unsqueeze(0)
    if coords.dim() == 3:
        return coords
    raise ValueError(f"coords must be (N, 3) or (B, N, 3); got shape {tuple(coords.shape)}")


def _maybe_squeeze_cv(values: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    """Keep a scalar for ``(N, 3)`` / ``(1, N, 3)``; return ``(B,)`` otherwise."""
    if coords.dim() == 2 or (coords.dim() == 3 and int(coords.shape[0]) == 1):
        return values.reshape(())
    return values


def _rg_from_coords_batch(
    coords: torch.Tensor,
    atom_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Mass-unweighted Rg. Scalar for one structure, ``(B,)`` for a batch."""
    x = _coords_batch_3d(coords)
    if atom_mask is None:
        center = x.mean(dim=1)
        rg = torch.sqrt(((x - center.unsqueeze(1)).pow(2).sum(dim=-1).mean(dim=1)) + 1e-12)
        return _maybe_squeeze_cv(rg, coords)
    mask = atom_mask.to(device=x.device)
    if mask.dim() == 1:
        mask = mask.unsqueeze(0).expand(x.shape[0], -1)
    if int(mask.shape[-1]) < int(x.shape[1]):
        x = x[:, : int(mask.shape[-1])]
    weights = mask.to(dtype=x.dtype).unsqueeze(-1)
    denom = weights.sum(dim=1).clamp(min=1.0)
    center = (x * weights).sum(dim=1) / denom
    diff = (x - center.unsqueeze(1)) * weights
    n_atoms = mask.to(dtype=x.dtype).sum(dim=1).clamp(min=1.0)
    rg = torch.sqrt(diff.pow(2).sum(dim=(1, 2)) / n_atoms + 1e-12)
    return _maybe_squeeze_cv(rg, coords)


def build_cv(spec: CVSpec, **factory_kwargs: Any) -> Callable[[torch.Tensor], torch.Tensor]:
    """Build a single scalar GPU CV function from a name or parameterized spec.

    Parameters
    ----------
    spec
        Either a plain CV name (resolved via
        :func:`tps_cofolding.cvs.builders.make_cv_function`,
        e.g. ``"rg"``, ``"rmsd"``, ``"ligand_rmsd"``) or a mapping with a
        ``"type"`` key selecting one of :data:`PARAMETERIZED_CV_TYPES`
        plus its parameters, e.g. ``{"type": "distance", "atoms": [0, 12]}``.
    **factory_kwargs
        Forwarded to :func:`make_cv_function` for plain-name specs (e.g.
        ``reference_coords=...`` for ``"rmsd"``).
    """
    cv_type = _spec_type(spec)

    # CVs that need session chemistry (AMARO energy, SuCOS-pocket) are built by
    # the caller from the live atom table and handed in ready to call.
    prebuilt: Mapping[str, Callable[[torch.Tensor], torch.Tensor]] | None = (
        factory_kwargs.pop("prebuilt_cv_fns", None)
    )
    if prebuilt is not None and cv_type in prebuilt:
        return prebuilt[cv_type]

    if cv_type == "distance":
        assert isinstance(spec, Mapping)
        i, j = (int(a) for a in spec["atoms"])

        def _distance(coords: torch.Tensor) -> torch.Tensor:
            if coords.dim() == 3 and int(coords.shape[0]) > 1:
                delta = coords[:, i] - coords[:, j]
                return torch.linalg.norm(delta, dim=-1)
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
            if coords.dim() == 3 and int(coords.shape[0]) > 1:
                return _rg_from_coords_batch(coords, atom_mask)
            return radius_of_gyration_from_coords(coords, atom_mask)

        return _rg

    if cv_type == "rmsd":
        reference_coords = factory_kwargs.get("reference_coords")
        if reference_coords is None:
            raise ValueError("RMSD CV requires reference_coords.")
        atom_mask = factory_kwargs.get("atom_mask")
        from tps_cofolding.cvs.alignment import kabsch_rmsd_aligned_torch  # noqa: PLC0415

        ref = _reference_coords_tensor(reference_coords)

        def _rmsd(coords: torch.Tensor) -> torch.Tensor:
            mobile = _coords_batch_3d(coords)
            ref_b = ref.to(device=mobile.device, dtype=mobile.dtype).unsqueeze(0).expand(
                mobile.shape[0], -1, -1,
            )
            mask = atom_mask
            if mask is not None:
                mask = mask.to(device=mobile.device)
                if mask.dim() == 1:
                    mask = mask.unsqueeze(0).expand(mobile.shape[0], -1)
            rmsd_b = kabsch_rmsd_aligned_torch(mobile, ref_b, mask=mask)
            return _maybe_squeeze_cv(rmsd_b, coords)

        return _rmsd

    if cv_type == "rmsd_to_state":
        if isinstance(spec, str):
            state_name = rmsd_to_state_from_cv_name(spec)
        else:
            assert isinstance(spec, Mapping)
            state_name = str(spec["state"])
        reference_states: dict[str, ReferenceStateTensors] | None = factory_kwargs.get(
            "reference_states",
        )
        if reference_states is None or state_name not in reference_states:
            raise ValueError(
                f"rmsd_to_state CV {state_name!r} requires reference_states[{state_name!r}]",
            )
        ref_coords, atom_mask = reference_states[state_name]
        select = factory_kwargs.get("reference_state_atom_indices")
        if select is not None:
            select = torch.as_tensor(select, dtype=torch.long).reshape(-1)
            if int(select.shape[0]) != int(ref_coords.shape[0]):
                raise ValueError(
                    f"reference_state_atom_indices selects {int(select.shape[0])} "
                    f"atoms but reference_states[{state_name!r}] has "
                    f"{int(ref_coords.shape[0])} rows; the two must line up "
                    "row-for-row because this CV does no atom-key remapping",
                )
        from tps_cofolding.cvs.alignment import (  # noqa: PLC0415
            kabsch_rmsd_align_measure_torch,
            kabsch_rmsd_aligned_torch,
        )

        # Optional (align_mask, measure_mask) over the reference rows: superpose
        # on the first, read the second. Atoms the reference does not resolve
        # (``atom_mask`` False) stay out of both.
        selections: Mapping[str, tuple[torch.Tensor, torch.Tensor]] | None = factory_kwargs.get(
            "reference_state_selections",
        )
        selection = selections.get(state_name) if selections else None
        if selection is not None:
            if select is not None:
                raise ValueError(
                    f"rmsd_to_state CV {state_name!r}: align/measure selections need a "
                    "reference in the live atom layout, not a compacted one",
                )
            align_sel, measure_sel = (torch.as_tensor(m, dtype=torch.bool).reshape(-1) for m in selection)
            if int(align_sel.shape[0]) != int(ref_coords.shape[0]) or int(measure_sel.shape[0]) != int(ref_coords.shape[0]):
                raise ValueError(
                    f"rmsd_to_state CV {state_name!r}: selection masks must have one entry per "
                    f"reference row ({int(ref_coords.shape[0])})",
                )
            if atom_mask is not None:
                resolved = torch.as_tensor(atom_mask, dtype=torch.bool).reshape(-1)
                align_sel = align_sel & resolved
                measure_sel = measure_sel & resolved
            if int(align_sel.sum()) < 3 or int(measure_sel.sum()) < 1:
                raise ValueError(
                    f"rmsd_to_state CV {state_name!r}: the align selection needs at least three "
                    f"resolved atoms and the measure selection one (got {int(align_sel.sum())}, "
                    f"{int(measure_sel.sum())})",
                )

        def _rmsd_to_state(coords: torch.Tensor) -> torch.Tensor:
            mobile = _coords_batch_3d(coords)
            if select is not None:
                mobile = mobile[:, select.to(device=mobile.device), :]
            ref = ref_coords.to(device=mobile.device, dtype=mobile.dtype)
            ref_b = ref.unsqueeze(0).expand(mobile.shape[0], -1, -1)
            if selection is not None:
                a = align_sel.to(device=mobile.device).unsqueeze(0).expand(mobile.shape[0], -1)
                m = measure_sel.to(device=mobile.device).unsqueeze(0).expand(mobile.shape[0], -1)
                rmsd_b = kabsch_rmsd_align_measure_torch(mobile, ref_b, align_mask=a, measure_mask=m)
                return _maybe_squeeze_cv(rmsd_b, coords)
            mask = atom_mask
            if mask is not None:
                mask = mask.to(device=mobile.device)
                if mask.dim() == 1:
                    mask = mask.unsqueeze(0).expand(mobile.shape[0], -1)
            rmsd_b = kabsch_rmsd_aligned_torch(mobile, ref_b, mask=mask)
            return _maybe_squeeze_cv(rmsd_b, coords)

        return _rmsd_to_state

    if cv_type in ("domain_distance", "domain_angle"):
        # Cα centroids of named domains (``domain_atom_indices`` from ``study.domains``): the distance between
        # two centroids (Å; nm after scaling), or the angle a-b-c at the middle centroid (degrees).
        domains = domain_cv_parts(spec) if isinstance(spec, str) else (cv_type, tuple(spec["domains"]))
        assert domains is not None
        groups: Mapping[str, Any] = factory_kwargs.get("domain_atom_indices") or {}
        missing = [d for d in domains[1] if d not in groups]
        if missing:
            raise ValueError(f"{spec_name(spec)}: study.domains defines no domain {missing}")
        index = [torch.as_tensor(groups[d], dtype=torch.long).reshape(-1) for d in domains[1]]

        def _centroids(coords: torch.Tensor) -> list[torch.Tensor]:
            x = _coords_batch_3d(coords)
            return [x[:, i.to(device=x.device), :].mean(dim=1) for i in index]

        if cv_type == "domain_distance":

            def _domain_distance(coords: torch.Tensor) -> torch.Tensor:
                a, b = _centroids(coords)
                return _maybe_squeeze_cv(torch.linalg.norm(a - b, dim=-1), coords)

            return _domain_distance

        def _domain_angle(coords: torch.Tensor) -> torch.Tensor:
            a, b, c = _centroids(coords)
            u, v = a - b, c - b
            cos = (u * v).sum(dim=-1) / (torch.linalg.norm(u, dim=-1) * torch.linalg.norm(v, dim=-1)).clamp(min=1e-12)
            return _maybe_squeeze_cv(torch.rad2deg(torch.arccos(cos.clamp(-1.0, 1.0))), coords)

        return _domain_angle

    from tps_cofolding.cvs.builders import make_cv_function  # noqa: PLC0415

    cv_kwargs = {
        k: v
        for k, v in factory_kwargs.items()
        if k not in {
            "reference_states", "reference_state_atom_indices", "reference_state_selections", "domain_atom_indices",
        }
    }
    return make_cv_function(cv_type, **cv_kwargs)


def build_multi_cv(
    specs: Sequence[CVSpec],
    **factory_kwargs: Any,
) -> tuple[Callable[[torch.Tensor], torch.Tensor], int]:
    """Build a vector CV function ``coords -> Tensor(ndim,)`` from a spec list.

    ``ndim == 1`` returns a scalar (0-dim) tensor, matching
    :func:`tps_cofolding.cvs.builders.make_multi_cv_function`.
    """
    fns = [build_cv(spec, **factory_kwargs) for spec in specs]
    fallback_warned: list[bool] = []
    if len(fns) == 1:
        fn0 = fns[0]

        def _scalar(coords: torch.Tensor) -> torch.Tensor:
            out = fn0(coords)
            if (
                isinstance(out, torch.Tensor)
                and int(out.ndim) == 0
                and coords.dim() == 3
                and int(coords.shape[0]) > 1
            ):
                return torch.stack([fn0(coords[i]).reshape(()) for i in range(int(coords.shape[0]))])
            return out

        return _scalar, 1

    def _vector(coords: torch.Tensor) -> torch.Tensor:
        parts = [fn(coords) for fn in fns]
        device = parts[0].device if hasattr(parts[0], "device") else torch.device("cpu")
        tensors = [
            p if isinstance(p, torch.Tensor) else torch.tensor(float(p), device=device)
            for p in parts
        ]
        if all(int(p.ndim) == 0 for p in tensors):
            if coords.dim() == 3 and int(coords.shape[0]) > 1:
                if not fallback_warned:
                    fallback_warned.append(True)
                    logger.warning(
                        "CVs %s returned scalar values for a batch of %d walkers; "
                        "evaluating the CV vector one walker at a time.",
                        [spec_name(s) for s in specs],
                        int(coords.shape[0]),
                    )
                return torch.stack(
                    [_vector(coords[i]) for i in range(int(coords.shape[0]))],
                    dim=0,
                )
            return torch.stack(tensors)
        flats = [p.reshape(-1) for p in tensors]
        widths = {int(p.shape[0]) for p in flats}
        if len(widths) != 1:
            if coords.dim() == 3 and int(coords.shape[0]) > 1:
                if not fallback_warned:
                    fallback_warned.append(True)
                    scalar = [
                        spec_name(spec) for spec, p in zip(specs, flats, strict=True)
                        if int(p.shape[0]) != int(coords.shape[0])
                    ]
                    logger.warning(
                        "CVs %s returned one value for a batch of %d walkers; "
                        "evaluating the whole CV vector one walker at a time. "
                        "Make them batch-aware to keep this on one GPU call.",
                        scalar, int(coords.shape[0]),
                    )
                return torch.stack(
                    [_vector(coords[i]) for i in range(int(coords.shape[0]))],
                    dim=0,
                )
            raise RuntimeError(
                "multi-CV stack got mixed lengths "
                + ", ".join(f"{int(p.shape[0])}" for p in flats)
            )
        stacked = torch.stack(flats, dim=-1)
        if coords.dim() == 2 or (coords.dim() == 3 and int(coords.shape[0]) == 1):
            return stacked.reshape(-1)
        return stacked

    return _vector, len(fns)


def cv_names(specs: Sequence[CVSpec]) -> list[str]:
    """Return the logging / column name for each spec, in order."""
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
    all_atom_topology: Any | None = None,
    **factory_kwargs: Any,
) -> dict[str, Any]:
    """Normalize TPS-loop kwargs into :func:`build_multi_cv` factory arguments."""
    kwargs = dict(factory_kwargs)
    n_atoms_hint = kwargs.pop("n_atoms", None)
    ref_width: int | None = None
    if reference_coords is not None:
        ref_t = _reference_coords_tensor(reference_coords)
        kwargs["reference_coords"] = ref_t
        ref_width = int(ref_t.shape[0])
    if ca_indices is not None:
        ca_arr = (
            ca_indices.detach().cpu().reshape(-1).to(dtype=torch.long)
            if isinstance(ca_indices, torch.Tensor)
            else torch.as_tensor(np.asarray(ca_indices, dtype=np.int64), dtype=torch.long).reshape(-1)
        )
        min_width = int(ca_arr.max().item()) + 1 if ca_arr.numel() > 0 else 0
        existing_mask = kwargs.get("atom_mask")
        existing_width = (
            int(existing_mask.shape[-1])
            if isinstance(existing_mask, torch.Tensor) and existing_mask.ndim >= 1
            else 0
        )
        width = max(
            min_width,
            ref_width or 0,
            int(n_atoms_hint) if n_atoms_hint is not None else 0,
            existing_width,
        )
        if width > 0:
            kwargs["atom_mask"] = _ca_indices_atom_mask(ca_arr, width)
    if topo_npz is not None:
        kwargs["topo_npz"] = Path(topo_npz)
    if all_atom_topology is not None:
        kwargs["all_atom_topology"] = all_atom_topology
    return kwargs


def make_gpu_cv_fn_from_specs(
    specs: Sequence[CVSpec],
    *,
    reference_coords: np.ndarray | torch.Tensor | None = None,
    ca_indices: np.ndarray | torch.Tensor | None = None,
    topo_npz: str | Path | None = None,
    all_atom_topology: Any | None = None,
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
        all_atom_topology=all_atom_topology,
        **factory_kwargs,
    )
    cv_fn, ndim = build_multi_cv(list(specs), **kwargs)
    names = cv_names(specs)

    if not scale_distance_to_nm:
        def _cast(coords: torch.Tensor) -> torch.Tensor:
            out = cv_fn(coords)
            if isinstance(out, torch.Tensor):
                return out.to(device=coords.device, dtype=dtype)
            return torch.tensor(float(out), device=coords.device, dtype=dtype)

        return _cast, names, ndim

    scales = [
        _ANGSTROM_TO_NM if _is_nm_distance_spec(spec) else 1.0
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
    "ReferenceStateTensors",
    "build_cv",
    "build_multi_cv",
    "cv_names",
    "domain_cv_parts",
    "is_domain_cv_name",
    "is_rmsd_to_state_cv_name",
    "make_gpu_cv_fn_from_specs",
    "rmsd_to_state_from_cv_name",
    "spec_name",
]

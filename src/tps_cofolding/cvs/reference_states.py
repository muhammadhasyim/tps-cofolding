"""Reference structures of `rmsd_to_*` CVs: loading, atom selection, padding."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
import numpy as np
import torch

from tps_cofolding.campaign import files as campaign_files
from tps_cofolding.cvs.registry import ReferenceStateTensors, is_rmsd_to_state_cv_name, rmsd_to_state_from_cv_name
from tps_cofolding.cvs.campaign_inputs import _atom_keys_from_kernel_session, _native_cache_dir, _study_block


def _rmsd_to_state_names(cv_names: Sequence[str]) -> list[str]:
    """Return ordered unique state keys referenced by ``rmsd_to_*`` CV names."""
    out: list[str] = []
    for name in cv_names:
        key = str(name)
        if not is_rmsd_to_state_cv_name(key):
            continue
        state = rmsd_to_state_from_cv_name(key)
        if state not in out:
            out.append(state)
    return out


#: Atom names a ``reference_states[state].atoms`` selection stands for.
_REFERENCE_SELECTION_ATOMS: dict[str, frozenset[str] | None] = {
    "CA": frozenset({"CA"}),
    "BACKBONE": frozenset({"N", "CA", "C", "O"}),
    "HEAVY": None,
}


def _reference_state_selection_specs(
    campaign_cfg: dict[str, Any],
    cv_names: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """``align_residues`` / ``measure_residues`` / ``atoms`` per ``rmsd_to_*`` state.

    A state RMSD that superposes on the part of the protein that does not
    move and reads the part that does is written as::

        reference_states:
          dfg_in:
            native_x1_npz: ...
            align_residues: [[270, 520]]     # live residue numbers, inclusive
            measure_residues: [[404, 432]]
            atoms: CA                        # CA (default) | backbone | heavy
    """
    ref_block = (_study_block(campaign_cfg).get("reference_states") or {})
    out: dict[str, dict[str, Any]] = {}
    for state in _rmsd_to_state_names(cv_names):
        spec = ref_block.get(state) if isinstance(ref_block, dict) else None
        if not isinstance(spec, dict):
            continue
        align = spec.get("align_residues")
        measure = spec.get("measure_residues")
        if align is None and measure is None:
            continue
        if align is None or measure is None:
            raise ValueError(
                f"study.reference_states[{state!r}]: align_residues and measure_residues "
                "go together (superpose on one, read the other)",
            )
        atoms = str(spec.get("atoms", "CA")).upper()
        if atoms not in _REFERENCE_SELECTION_ATOMS:
            raise ValueError(
                f"study.reference_states[{state!r}].atoms must be one of "
                f"{sorted(_REFERENCE_SELECTION_ATOMS)}, got {atoms!r}",
            )
        out[state] = {
            "align_residues": [(int(a), int(b)) for a, b in align],
            "measure_residues": [(int(a), int(b)) for a, b in measure],
            "atoms": atoms,
            "chain": spec.get("chain"),
        }
    return out


def _selection_masks_from_atom_keys(
    spec: Mapping[str, Any],
    atom_keys: Sequence[tuple[str, int, str]],
    n_live: int,
    *,
    state: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(align_mask, measure_mask)`` over the live rows for one selection spec."""
    names = _REFERENCE_SELECTION_ATOMS[str(spec["atoms"])]
    chain = spec.get("chain")
    out = []
    for key in ("align_residues", "measure_residues"):
        mask = torch.zeros(n_live, dtype=torch.bool)
        for i, (c, resseq, atom) in enumerate(atom_keys[:n_live]):
            if chain is not None and str(c) != str(chain):
                continue
            atom_u = str(atom).upper()
            if names is not None and atom_u not in names:
                continue
            if atom_u.startswith("H"):
                continue
            if any(lo <= int(resseq) <= hi for lo, hi in spec[key]):
                mask[i] = True
        if int(mask.sum()) == 0:
            raise ValueError(
                f"study.reference_states[{state!r}].{key} {spec[key]} selects no "
                f"{spec['atoms']} atom of the live topology",
            )
        out.append(mask)
    return out[0], out[1]


def _reference_atom_mask_from_npz(
    coords: np.ndarray,
    atom_mask_np: np.ndarray | None,
) -> torch.Tensor | None:
    """Build a boolean atom mask for ``rmsd_to_state`` from cache metadata.

    An atom the reference builder could not place sits at the origin. Such a
    row is never a real atom, however few there are: the kinase references
    carry 31 of 3629, which added ~5 A to every reading while they were kept.
    """
    mask_bool = np.ones(coords.shape[0], dtype=bool)
    if atom_mask_np is not None:
        flat = np.asarray(atom_mask_np, dtype=np.float64).reshape(-1)
        if flat.shape[0] == coords.shape[0]:
            mask_bool &= flat > 0.5
    if coords.shape[0] > 0:
        mask_bool &= np.linalg.norm(coords, axis=1) >= 1.0
    if int(mask_bool.sum()) < int(mask_bool.size):
        return torch.as_tensor(mask_bool, dtype=torch.bool)
    return None


def _coords_and_mask_from_native_npz(
    path: Path,
) -> tuple[np.ndarray, torch.Tensor | None, str]:
    """Read a native cache as ``(coords, mask, x1_source)``.

    ``x1_source`` records which atom layout the coordinates are in, which is the
    only thing that distinguishes a reference occupying a prefix of the live
    layout from one compacted to a subset of atoms. See
    :data:`COMPACTED_REFERENCE_LAYOUTS`.
    """
    from tps_cofolding.io.native_cache import load_x1_cache

    x1, atom_mask, _, provenance = load_x1_cache(path)
    arr = x1.detach().cpu().numpy()
    mask_np = atom_mask.detach().cpu().numpy()
    if arr.ndim == 3:
        arr = arr[0]
    if mask_np.ndim >= 2:
        mask_np = mask_np.reshape(-1)
    coords = np.asarray(arr, dtype=np.float64)
    mask_t = _reference_atom_mask_from_npz(coords, mask_np)
    return coords, mask_t, str((provenance or {}).get("x1_source", ""))


#: ``x1_source`` values whose coordinates were compacted to a subset of atoms
#: rather than left in a backend's atom layout. ``query_aligned_ca`` keeps only
#: the Cα atoms both reference structures resolve and then closes the gaps, so
#: its row order encodes neither the query's residue numbering nor any sampler's
#: atom order. Such a reference cannot be index-aligned against live
#: coordinates; see :func:`_pad_reference_state`.
COMPACTED_REFERENCE_LAYOUTS: frozenset[str] = frozenset({"query_aligned_ca"})


#: ``x1_source`` values holding one row per query residue, that residue's Cα.
#: These are compared against the live Cα atoms rather than the live rows, so
#: they are portable across backends; see :func:`_reference_state_atom_indices`.
CA_BY_RESIDUE_REFERENCE_LAYOUTS: frozenset[str] = frozenset({"query_ca_by_residue"})


def _load_reference_states(
    campaign_cfg: dict[str, Any],
    cv_names: Sequence[str],
) -> tuple[dict[str, ReferenceStateTensors], dict[str, str]]:
    """Load ``study.reference_states`` for dual-state ``rmsd_to_*`` bias CVs.

    Each entry may be:
    - the path of an ``.npz`` reference, or a stem resolved under ``study.native_cache_dir`` as
      ``{stem}_native_x1.npz``
    - a mapping with ``native_x1_npz`` (a path) and optional ``region_atom_indices``

    Relative paths follow :mod:`tps_cofolding.campaign.files`.

    Returns
    -------
    tuple
        ``(states, sources)``, where ``sources`` maps each state to the
        ``x1_source`` recorded in its cache (empty when it came from a path with
        no provenance). The layout has to travel with the coordinates because
        widening one is only valid for some layouts.
    """
    needed = _rmsd_to_state_names(cv_names)
    if not needed:
        return {}, {}

    study = _study_block(campaign_cfg)
    ref_block = study.get("reference_states")
    if not isinstance(ref_block, dict):
        raise ValueError(
            "rmsd_to_* CVs require study.reference_states: {state: stem|path-spec}",
        )

    missing = [state for state in needed if state not in ref_block]
    if missing:
        raise ValueError(
            "missing reference_states for rmsd_to_* CVs: "
            + ", ".join(repr(s) for s in missing),
        )

    out: dict[str, ReferenceStateTensors] = {}
    sources: dict[str, str] = {}

    for state in needed:
        spec = ref_block[state]
        region: tuple[int, ...] | None = None
        coords: np.ndarray | None = None
        mask: torch.Tensor | None = None
        source = ""

        if isinstance(spec, str):
            raw = str(spec).strip()
            path = campaign_files.candidate_path(raw)
            if path.suffix == ".npz" and path.is_file():
                coords, mask, source = _coords_and_mask_from_native_npz(path)
            else:
                from tps_cofolding.io.native_cache import resolve_bm_target_cache_path

                cache_dir = _native_cache_dir(
                    campaign_cfg, needed_by=f"study.reference_states[{state!r}] (the stem {raw!r})",
                )
                npz_path = campaign_files.existing_path(
                    resolve_bm_target_cache_path(cache_dir, raw),
                    key=f"study.reference_states.{state} (a stem under study.native_cache_dir)",
                )
                coords, mask, source = _coords_and_mask_from_native_npz(npz_path)
        elif isinstance(spec, dict):
            npz_raw = spec.get("native_x1_npz") or spec.get("path")
            if npz_raw is None:
                raise ValueError(
                    f"study.reference_states[{state!r}] must set native_x1_npz or path",
                )
            path = campaign_files.existing_path(
                npz_raw, key=f"study.reference_states.{state}.native_x1_npz",
            )
            coords, mask, source = _coords_and_mask_from_native_npz(path)
            region_raw = spec.get("region_atom_indices")
            if region_raw is not None:
                region = tuple(int(i) for i in region_raw)
        else:
            raise TypeError(
                f"study.reference_states[{state!r}] must be a stem string or mapping",
            )

        assert coords is not None
        if source in COMPACTED_REFERENCE_LAYOUTS:
            raise ValueError(
                f"study.reference_states[{state!r}] was built as {source!r}, which "
                "keeps only the atoms both reference structures resolve and then "
                f"closes the gaps. Its {int(coords.shape[0])} rows are therefore an "
                "arbitrary subset in an order no sampler reproduces. rmsd_to_state "
                "compares mobile row i against reference row i and never remaps "
                "atom keys, so this would return a finite but meaningless distance "
                "rather than fail. Rebuild the native pair in the sampler's own "
                "atom layout (an rcsb_heavy_aligned cache) or extend the CV with an "
                "explicit atom-index map.",
            )
        ref_t = torch.as_tensor(coords, dtype=torch.float64)
        if region is not None:
            mask = torch.zeros(int(ref_t.shape[0]), dtype=torch.bool)
            mask[list(region)] = True
        out[state] = (ref_t, mask)
        sources[state] = source

    return out, sources


def _ensure_mdd_native_ang(
    session: Any,
    native_ang: np.ndarray,
    *,
    target: str,
    topo_npz: Path | None,
    cache_dir: Path,
) -> np.ndarray:
    """Refuse collapsed native X1* placeholders (reference coordinates that are not a folded structure)."""
    from tps_cofolding.cvs.reference_checks import (
        native_geometry_sanity_check,
        resolve_all_atom_topology_for_mdd_native,
    )

    native = np.asarray(native_ang, dtype=np.float64)
    if native.ndim == 3:
        native = native[0]
    if session is None:
        return native
    aa_topo = resolve_all_atom_topology_for_mdd_native(session, topo_npz)
    reason = ""
    ok = True
    if aa_topo is not None:
        ok, reason = native_geometry_sanity_check(native, aa_topo)
    elif topo_npz is not None and Path(topo_npz).is_file():
        from tps_cofolding.cvs.pose import build_pose_cv_indexer
        from tps_cofolding.io.boltz_npz_export import load_topo

        structure, _ = load_topo(Path(topo_npz))
        indexer = build_pose_cv_indexer(native, structure=structure)
        if int(indexer.protein_ca_idx.size) >= 3:
            ca = native[indexer.protein_ca_idx]
            ca_rg = float(np.sqrt(np.mean(np.sum((ca - ca.mean(axis=0)) ** 2, axis=1))))
            if ca_rg < 8.0:
                ok = False
                reason = f"protein Cα Rg {ca_rg:.2f} Å < 8.0 Å (collapsed native)"
    if ok:
        return native
    raise RuntimeError(
        f"Native X1* for {target} failed geometry sanity ({reason}): the reference coordinates "
        f"{target}_native_x1.npz under study.native_cache_dir ({cache_dir}) are not a usable structure. "
        "This release does not rebuild them; supply reference coordinates in the model's atom layout."
    )


def _reference_state_atom_indices(
    reference_states: dict[str, ReferenceStateTensors],
    reference_sources: dict[str, str],
    *,
    session: Any,
    campaign_cfg: dict[str, Any],
) -> torch.Tensor | None:
    """Live atom indices lining up with Cα-per-residue references, else ``None``.

    A :data:`CA_BY_RESIDUE_REFERENCE_LAYOUTS` reference holds one row per query
    residue, so it is compared against the live Cα atoms rather than against the
    live rows directly. Selecting the Cα atoms out of the backend's own atom list,
    in that list's order, reproduces the reference's row order for a single-chain
    protein, which is what makes the layout portable between backends.

    Raises
    ------
    ValueError
        If only some reference states use the layout, if the backend exposes no
        atom keys, or if the Cα count does not match the reference width.
    """
    if not reference_states:
        return None
    ca_states = sorted(
        state
        for state, source in reference_sources.items()
        if source in CA_BY_RESIDUE_REFERENCE_LAYOUTS
    )
    if not ca_states:
        return None
    if len(ca_states) != len(reference_states):
        others = sorted(set(reference_states) - set(ca_states))
        raise ValueError(
            f"reference states {ca_states} are Cα-per-residue but {others} are "
            "not; every rmsd_to_state reference for one campaign has to share a "
            "layout, or their distances are not on a common footing",
        )
    widths = {int(reference_states[state][0].shape[0]) for state in ca_states}
    if len(widths) != 1:
        raise ValueError(
            f"Cα-per-residue reference states disagree on width: {sorted(widths)}",
        )
    n_ref = widths.pop()
    if session is None:
        raise ValueError(
            "Cα-per-residue rmsd_to_state references need the live atom list to "
            "locate the Cα atoms, but no session was supplied",
        )
    from tps_cofolding.cvs.campaign_inputs import ca_indices_from_atom_keys

    atom_keys = _atom_keys_from_kernel_session(session, campaign_cfg)
    ca_idx = ca_indices_from_atom_keys(atom_keys)
    if int(ca_idx.size) != n_ref:
        raise ValueError(
            f"the live atom list has {int(ca_idx.size)} Cα atoms but the "
            f"rmsd_to_state references have {n_ref} rows, one per query residue. "
            "The reference caches were built against a different sequence than "
            "the sampler is running, so rebuild them from this campaign's query.",
        )
    return torch.as_tensor(np.asarray(ca_idx, dtype=np.int64), dtype=torch.long)


def _pad_reference_state(
    ref: torch.Tensor,
    mask: torch.Tensor | None,
    n_live: int,
    *,
    state: str,
) -> ReferenceStateTensors:
    """Widen a native to the live atom width; mask keeps only real atoms.

    Only valid for a reference that already occupies the leading rows of the
    live layout, which is what a backend appending padding after its real atoms
    gives. :func:`_load_reference_states` has already rejected layouts for which
    that does not hold, since the widths alone cannot distinguish them.

    Parameters
    ----------
    ref
        Reference coordinates, ``(n_ref, 3)``, in Angstrom.
    mask
        Optional per-atom validity mask over ``ref``.
    n_live
        Atom width the sampler emits.
    state
        Reference-state name, for error messages.
    """
    n_ref = int(ref.shape[0])
    if n_ref == n_live:
        if mask is None:
            mask = torch.ones(n_live, dtype=torch.bool)
        return ref, mask
    if n_ref > n_live:
        raise ValueError(
            f"reference_states[{state!r}] atom count {n_ref} exceeds live width "
            f"{n_live}",
        )
    padded = torch.zeros((n_live, 3), dtype=ref.dtype)
    padded[:n_ref] = ref
    padded_mask = torch.zeros(n_live, dtype=torch.bool)
    if mask is None:
        padded_mask[:n_ref] = True
    else:
        padded_mask[:n_ref] = mask.to(dtype=torch.bool).reshape(-1)[:n_ref]
    return padded, padded_mask

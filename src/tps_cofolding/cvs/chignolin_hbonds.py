"""The two hydrogen-bond distances of chignolin, Asp3N–Gly7O and Asp3N–Thr8O, in Å."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tps_cofolding.cvs.registry import make_gpu_cv_fn_from_specs

CV_X = "d_asp3n_gly7o"
CV_Y = "d_asp3n_thr8o"

CHAIN_ID = "A"
ASP3_N_KEY = (CHAIN_ID, 3, "N")
GLY7_O_KEY = (CHAIN_ID, 7, "O")
THR8_O_KEY = (CHAIN_ID, 8, "O")

HILL_CV_NAMES = (CV_X, CV_Y)

__all__ = [
    "ASP3_N_KEY",
    "CV_X",
    "CV_Y",
    "GLY7_O_KEY",
    "HILL_CV_NAMES",
    "THR8_O_KEY",
    "ChignolinHillIndices",
    "atom_index_from_key",
    "atom_keys_from_boltz_bundle",
    "make_chignolin_hill_cv_fn",
    "resolve_chignolin_hill_indices",
]


@dataclass(frozen=True)
class ChignolinHillIndices:
    """Boltz heavy-atom indices for the three Hill-CV atoms."""

    asp3_n: int
    gly7_o: int
    thr8_o: int


def _normalize_atom_name(name: str) -> str:
    return str(name).strip().upper()


def atom_index_from_key(
    atom_keys: Sequence[tuple[str, int, str]],
    chain: str,
    resseq: int,
    atom_name: str,
) -> int:
    """Return index of ``(chain, resseq, atom_name)`` in ``atom_keys`` order."""
    target = (str(chain), int(resseq), _normalize_atom_name(atom_name))
    for i, key in enumerate(atom_keys):
        if len(key) < 3:
            continue
        candidate = (str(key[0]), int(key[1]), _normalize_atom_name(key[2]))
        if candidate == target:
            return int(i)
    raise KeyError(f"atom key not found in topology: {target!r}")


def resolve_chignolin_hill_indices(
    atom_keys: Sequence[tuple[str, int, str]],
) -> ChignolinHillIndices:
    """Resolve Asp3N, Gly7O, Thr8O indices; fail fast if any atom is missing."""
    return ChignolinHillIndices(
        asp3_n=atom_index_from_key(atom_keys, *ASP3_N_KEY),
        gly7_o=atom_index_from_key(atom_keys, *GLY7_O_KEY),
        thr8_o=atom_index_from_key(atom_keys, *THR8_O_KEY),
    )


def atom_keys_from_boltz_bundle(bundle: Any) -> list[tuple[str, int, str]]:
    """Load ordered heavy-atom keys from a Boltz eval ``bundle``."""
    aa_topo = getattr(bundle, "all_atom_topology", None)
    if aa_topo is not None and hasattr(aa_topo, "atom_keys"):
        return list(aa_topo.atom_keys)
    topo_npz = getattr(bundle, "topo_npz", None)
    if topo_npz is not None:
        from tps_cofolding.io.all_atom_topology import boltz_atom_keys_from_structure
        from tps_cofolding.io.boltz_npz_export import load_topo

        structure, _ = load_topo(Path(topo_npz))
        return boltz_atom_keys_from_structure(structure)
    raise ValueError("bundle must provide all_atom_topology or topo_npz for Hill CVs")


def _hill_distance_specs(indices: ChignolinHillIndices) -> dict[str, dict[str, Any]]:
    """Named Hill pair-distance specs (Å) keyed by CV name."""
    return {
        CV_X: {
            "type": "distance",
            "name": CV_X,
            "atoms": [indices.asp3_n, indices.gly7_o],
        },
        CV_Y: {
            "type": "distance",
            "name": CV_Y,
            "atoms": [indices.asp3_n, indices.thr8_o],
        },
    }


def make_chignolin_hill_cv_fn(
    atom_keys: Sequence[tuple[str, int, str]],
    *,
    cv_names: Sequence[str] | None = None,
    reference_coords: np.ndarray | torch.Tensor | None = None,
    ca_indices: np.ndarray | torch.Tensor | None = None,
    **factory_kwargs: Any,
) -> tuple[Callable[[torch.Tensor], torch.Tensor], tuple[str, ...], ChignolinHillIndices]:
    """Build GPU CV function for Hill distances plus optional dump extras (Å).

    Default ``cv_names`` is the Hill pair. Extra names (e.g. ``rmsd``, ``rg``,
    ``end_to_end``, ``native_contacts``) are appended for diagnostic dumps and
    remain in Å (``scale_distance_to_nm=False``). ``factory_kwargs`` reach
    the CV registry (e.g. ``prebuilt_cv_fns`` for session-built CVs).
    """
    indices = resolve_chignolin_hill_indices(atom_keys)
    hill_specs = _hill_distance_specs(indices)
    requested = tuple(str(n) for n in (cv_names if cv_names is not None else HILL_CV_NAMES))
    if not requested:
        raise ValueError("chignolin cv_names must be non-empty")
    specs: list[Any] = []
    for name in requested:
        if name in hill_specs:
            specs.append(hill_specs[name])
        else:
            specs.append(name)
    extra_kwargs = dict(factory_kwargs)
    extra_kwargs.setdefault("n_atoms", len(atom_keys))
    cv_fn, names, ndim = make_gpu_cv_fn_from_specs(
        specs,
        reference_coords=reference_coords,
        ca_indices=ca_indices,
        scale_distance_to_nm=False,
        **extra_kwargs,
    )
    if ndim != len(requested):
        raise RuntimeError(f"expected {len(requested)} chignolin CVs, got ndim={ndim}")
    return cv_fn, tuple(names), indices



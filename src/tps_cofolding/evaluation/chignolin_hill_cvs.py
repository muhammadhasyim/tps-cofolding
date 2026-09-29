"""Chignolin Hill-CV pair distances for FES (Asp3N–Gly7O × Asp3N–Thr8O, Å)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tps_cofolding.physics.bias.cv_registry import make_gpu_cv_fn_from_specs

CV_X = "d_asp3n_gly7o"
CV_Y = "d_asp3n_thr8o"

CHAIN_ID = "A"
ASP3_N_KEY = (CHAIN_ID, 3, "N")
GLY7_O_KEY = (CHAIN_ID, 7, "O")
THR8_O_KEY = (CHAIN_ID, 8, "O")

HILL_CV_NAMES = (CV_X, CV_Y)
HILL_ATOM_KEYS = (ASP3_N_KEY, GLY7_O_KEY, THR8_O_KEY)

__all__ = [
    "ASP3_N_KEY",
    "CV_X",
    "CV_Y",
    "GLY7_O_KEY",
    "HILL_ATOM_KEYS",
    "HILL_CV_NAMES",
    "THR8_O_KEY",
    "ChignolinHillIndices",
    "atom_index_from_key",
    "atom_keys_from_boltz_bundle",
    "collect_chignolin_hill_cvs_from_trajectories",
    "make_chignolin_hill_cv_fn",
    "mdtraj_pair_distance",
    "mdtraj_selection_index",
    "native_hill_cv",
    "pair_distance_numpy",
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
    cv_fn, names, ndim = make_gpu_cv_fn_from_specs(
        specs,
        reference_coords=reference_coords,
        ca_indices=ca_indices,
        scale_distance_to_nm=False,
        **factory_kwargs,
    )
    if ndim != len(requested):
        raise RuntimeError(f"expected {len(requested)} chignolin CVs, got ndim={ndim}")
    return cv_fn, tuple(names), indices


def pair_distance_numpy(
    coords_ang: np.ndarray,
    i: int,
    j: int,
) -> float:
    """Euclidean distance between atoms ``i`` and ``j`` (Å)."""
    pts = np.asarray(coords_ang, dtype=np.float64)
    if pts.ndim == 3:
        pts = pts[0]
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"coords must be (N, 3) or (1, N, 3); got {pts.shape}")
    return float(np.linalg.norm(pts[int(i)] - pts[int(j)]))


def native_hill_cv(
    native_ang: np.ndarray,
    indices: ChignolinHillIndices,
) -> tuple[float, float]:
    """Folded-state Hill CVs from native coordinates (Å)."""
    d_x = pair_distance_numpy(native_ang, indices.asp3_n, indices.gly7_o)
    d_y = pair_distance_numpy(native_ang, indices.asp3_n, indices.thr8_o)
    return d_x, d_y


def _mdtraj_topology_path(traj_path: Path, topology_ref: str | None, *, repo_root: Path) -> Path:
    """Prefer PDB over PSF (mdtraj PSF parser fails on TorchMD filtered.psf)."""
    from tps_cofolding.evaluation.fes_reference import resolve_repo_path

    if topology_ref is not None:
        top_path = resolve_repo_path(topology_ref, repo_root=repo_root)
        if top_path.suffix.lower() == ".psf":
            pdb_candidate = top_path.with_suffix(".pdb")
            if pdb_candidate.is_file():
                return pdb_candidate
        if top_path.is_file():
            return top_path
    for ext in (".pdb", ".psf", ".gro"):
        matches = sorted(traj_path.parent.glob(f"*{ext}"))
        if matches:
            if matches[0].suffix.lower() == ".psf":
                pdb_candidate = matches[0].with_suffix(".pdb")
                if pdb_candidate.is_file():
                    return pdb_candidate
            return matches[0]
    raise FileNotFoundError(f"no topology found for trajectory {traj_path}")


def _load_mdtraj_trajectory(
    ref: Any,
    *,
    repo_root: Path | str | None = None,
    stride: int = 1,
    max_frames: int | None = None,
) -> Any:
    """Load one TorchMD trajectory with PDB topology fallback."""
    import mdtraj as md

    from tps_cofolding.evaluation.fes_reference import resolve_repo_path

    root = Path(repo_root) if repo_root is not None else Path(".")
    traj_path = resolve_repo_path(ref.path, repo_root=root)
    if traj_path.name.startswith("."):
        raise ValueError(f"skipping hidden trajectory file: {traj_path.name}")
    top_path = _mdtraj_topology_path(traj_path, ref.topology, repo_root=root)
    traj = md.load(str(traj_path), top=str(top_path), stride=max(1, int(stride)))
    if max_frames is not None and traj.n_frames > int(max_frames):
        traj = traj[: int(max_frames)]
    return traj


def mdtraj_selection_index(topology: Any, chain: str, resseq: int, atom_name: str) -> int:
    """Single-atom mdtraj index for ``chain/resseq/atom_name``."""
    aname = _normalize_atom_name(atom_name)
    chain_selectors = (
        f"chainid {chain}",
        "chainid 0",
        "chain 0",
    )
    for chain_sel in chain_selectors:
        sel = topology.select(
            f"{chain_sel} and resSeq {int(resseq)} and name {aname}",
        )
        if sel is not None and len(sel) == 1:
            return int(sel[0])
    raise ValueError(
        f"expected exactly one atom for chain={chain!r} resSeq={resseq} "
        f"name={atom_name!r}; topology may use a different chain id",
    )


def mdtraj_pair_distance(traj: Any, i: int, j: int) -> np.ndarray:
    """Per-frame distance between atoms ``i`` and ``j`` (Å, mdtraj nm → Å)."""
    dist_nm = traj.xyz[:, i, :] - traj.xyz[:, j, :]
    dist_ang = np.linalg.norm(dist_nm, axis=1) * 10.0
    return np.asarray(dist_ang, dtype=np.float64)


def collect_chignolin_hill_cvs_from_trajectories(
    trajectories: Sequence[Any],
    *,
    repo_root: Path | str | None = None,
    stride: int = 1,
    max_frames_per_traj: int | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Pool Hill CV samples across TorchMD reference trajectories."""
    if not trajectories:
        raise ValueError("no trajectories supplied")
    if stride < 1:
        raise ValueError("stride must be >= 1")

    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    n_traj = 0
    for ref in trajectories:
        try:
            traj = _load_mdtraj_trajectory(
                ref,
                repo_root=repo_root,
                stride=stride,
                max_frames=max_frames_per_traj,
            )
        except (ValueError, FileNotFoundError, OSError):
            continue
        i_asp = mdtraj_selection_index(traj.topology, *ASP3_N_KEY)
        i_gly = mdtraj_selection_index(traj.topology, *GLY7_O_KEY)
        i_thr = mdtraj_selection_index(traj.topology, *THR8_O_KEY)
        x_parts.append(mdtraj_pair_distance(traj, i_asp, i_gly))
        y_parts.append(mdtraj_pair_distance(traj, i_asp, i_thr))
        n_traj += 1

    if not x_parts:
        raise ValueError("no usable trajectories produced Hill CV samples")
    x_vals = np.concatenate(x_parts)
    y_vals = np.concatenate(y_parts)
    return x_vals, y_vals, n_traj

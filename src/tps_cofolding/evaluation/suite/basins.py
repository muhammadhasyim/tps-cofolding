"""Reference-structure loading, CV computation, and basin membership.

Implements the TPS-OPES Evaluation Suite plan, Section 3 (basins/report wiring).
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from tps_cofolding.backends.boltz.reactivity import check_reactive_sigma
from tps_cofolding.core.bridge import kabsch_rmsd_aligned_numpy
from tps_cofolding.evaluation.asbs_sampler_evaluator import compute_generated_cv_samples
from tps_cofolding.physics.bias.cv_registry import is_rmsd_to_state_cv_name
from tps_cofolding.evaluation.suite.config import BenchmarkCase, ReferenceSpec
from tps_cofolding.paths import repo_root as get_repo_root
from tps_cofolding.paths import resolve_repo_path

# Å -> nm, matching tps_cofolding.evaluation.asbs_sampler_evaluator._ANGSTROM_TO_NM
# (kept as a local constant since that name is private to its module). All CVs
# stored in the flat cv_values dict — generic (rg/rmsd/ligand_rmsd, already nm
# per compute_generated_cv_samples) and per-state rmsd_to_{state} alike — must
# be on this same nm scale so basin_membership's range checks stay apples-to-apples.
_ANGSTROM_TO_NM = 0.1

# Known-broken import chains in incomplete workspace extractions: fall back to a
# direct npz read only for these specific missing-module names.
_KNOWN_BROKEN_IMPORT_MODULES = frozenset(
    {"tps_cofolding.io.atom_naming"}
)

__all__ = [
    "align_terminal_coords_for_scoring",
    "basin_membership",
    "compute_case_cv_values",
    "cv_values_from_stored_sample_cvs",
    "load_case_references",
    "load_reference_coords",
    "merge_stored_and_computed_cvs",
    "rmsd_by_state_matrix",
    "sigma_reactivity_fn_from_thresholds",
]


def align_terminal_coords_for_scoring(
    terminal_coords_ang: np.ndarray,
    references: dict[str, np.ndarray],
) -> np.ndarray:
    """Truncate window-padded terminal coords to match unpadded reference width.

    Reconciling the two widths by slicing or zero-filling the leading rows is
    only meaningful when the wider side is the narrower one plus trailing window
    padding, which is what the all-atom batcher produces. Any other width pair
    means the two sides index different atoms, and the ``rmsd_to_*`` CVs below
    compare row ``i`` against row ``i``, so quietly reshaping would return a
    finite but meaningless distance. Such a pair is rejected instead.

    Raises
    ------
    ValueError
        If the widths differ by anything other than window padding.
    """
    from tps_cofolding.backends.boltz.all_atom_batch import ATOMS_PER_WINDOW

    terminal = np.asarray(terminal_coords_ang, dtype=np.float64)
    if terminal.ndim == 2:
        terminal = terminal[None]
    if not references:
        return terminal
    n_ref = max(int(ref.shape[0]) for ref in references.values())
    n_term = int(terminal.shape[1])
    if n_term == n_ref:
        return terminal

    def _window_padded(n: int) -> int:
        return ((n - 1) // ATOMS_PER_WINDOW + 1) * ATOMS_PER_WINDOW

    wider, narrower = max(n_term, n_ref), min(n_term, n_ref)
    if wider != _window_padded(narrower):
        raise ValueError(
            f"terminal coords are {n_term} atoms wide and the references are "
            f"{n_ref}, which is not {narrower} plus window padding "
            f"({_window_padded(narrower)}). The two sides therefore index "
            "different atoms, and rmsd_to_* compares row i against row i, so "
            "reshaping one to fit the other would give a finite but meaningless "
            "distance. Rebuild the reference caches in the layout the sampler "
            "emits.",
        )
    if n_term > n_ref:
        return terminal[:, :n_ref, :]
    padded = np.zeros((terminal.shape[0], n_ref, 3), dtype=np.float64)
    padded[:, :n_term, :] = terminal
    return padded


def _read_native_x1_coords_angstrom(path: Path) -> np.ndarray:
    """Load native x1 coordinates (Å) from cache, mirroring ``load_x1_cache`` + ``load_native_coords_angstrom``."""
    try:
        from tps_cofolding.data.native_targets.bm_target_pdb import load_x1_cache
    except ModuleNotFoundError as exc:
        if exc.name not in _KNOWN_BROKEN_IMPORT_MODULES:
            raise
        data = np.load(path)
        x1_np = np.asarray(data["x1"], dtype=np.float64)
        if x1_np.ndim == 3:
            x1_np = x1_np[0]
        return x1_np

    x1, _, _, _ = load_x1_cache(path)
    x1_np = x1.detach().cpu().numpy()
    if x1_np.ndim == 3:
        x1_np = x1_np[0]
    return np.asarray(x1_np, dtype=np.float64)


def load_reference_coords(
    spec: ReferenceSpec,
    *,
    repo_root: Path | str | None = None,
) -> np.ndarray:
    """Load one reference structure's native coordinates (Å), shape (N,3)."""
    root = Path(repo_root) if repo_root is not None else get_repo_root()
    cache_path = resolve_repo_path(spec.native_x1_npz, root=root)
    if not cache_path.is_file():
        raise FileNotFoundError(f"reference native_x1_npz not found: {cache_path}")
    x1_np = _read_native_x1_coords_angstrom(cache_path)
    return x1_np


def load_case_references(
    case: BenchmarkCase,
    *,
    repo_root: Path | str | None = None,
) -> dict[str, np.ndarray]:
    """Load all reference structures for a case, keyed by state name."""
    return {
        name: load_reference_coords(spec, repo_root=repo_root)
        for name, spec in case.references.items()
    }


def _region_mask(n_atoms: int, region_atom_indices: tuple[int, ...] | None) -> np.ndarray | None:
    if region_atom_indices is None:
        return None
    mask = np.zeros(n_atoms, dtype=bool)
    mask[list(region_atom_indices)] = True
    return mask


def cv_values_from_stored_sample_cvs(
    sample_cvs: np.ndarray,
    cv_names: list[str] | tuple[str, ...],
) -> dict[str, np.ndarray]:
    """Map persisted TPS ``sample_cvs`` rows to a flat CV dict keyed by name."""
    cvs = np.asarray(sample_cvs, dtype=np.float64)
    if cvs.ndim == 1:
        cvs = cvs.reshape(-1, 1)
    names = [str(n) for n in cv_names]
    if cvs.shape[1] != len(names):
        raise ValueError(
            f"sample_cvs has {cvs.shape[1]} columns but cv_names has {len(names)} entries",
        )
    return {name: cvs[:, idx].copy() for idx, name in enumerate(names)}


def merge_stored_and_computed_cvs(
    stored: dict[str, np.ndarray] | None,
    computed: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Prefer stored TPS CVs; fill missing keys from recomputed values."""
    if not stored:
        return computed
    merged = dict(computed)
    merged.update(stored)
    return merged


def compute_case_cv_values(
    terminal_coords_ang: np.ndarray,
    case: BenchmarkCase,
    references: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Merge generic CVs (case.cv) and per-state Kabsch RMSD CVs into one flat dict.

    All returned CV arrays are in **nm**, matching this codebase's convention
    (``rg``/``rmsd``/``ligand_rmsd`` from ``compute_generated_cv_samples`` are
    already nm; ``rmsd_to_{state}`` is converted from Å to nm here so both kinds
    of CV are on the same scale for ``basin_membership``'s range checks and for
    comparison against nm-scale manifest thresholds like ``tau_rmsd_nm``).
    """
    terminal = align_terminal_coords_for_scoring(terminal_coords_ang, references)
    n_frames = terminal.shape[0]
    out: dict[str, np.ndarray] = {}

    generic_cv_names = [
        name for name in case.cv if not is_rmsd_to_state_cv_name(name)
    ]
    if generic_cv_names:
        if case.cv_reference_state is None:
            raise ValueError(
                "case.cv includes generic CV names but cv_reference_state is not set",
            )
        if case.cv_reference_state not in references:
            raise ValueError(
                f"cv_reference_state {case.cv_reference_state!r} not in references "
                f"{sorted(references)}"
            )
        generic = compute_generated_cv_samples(
            terminal,
            references[case.cv_reference_state],
            generic_cv_names,
            ca_indices=np.asarray(case.ca_indices) if case.ca_indices else None,
            topo_npz=case.topo_npz,
        )
        out.update(generic)

    # Per-state Kabsch RMSD CVs, converted Å -> nm; keys overwrite generic
    # names on collision.
    for state_name, ref_coords in references.items():
        spec = case.references[state_name]
        mask = _region_mask(ref_coords.shape[0], spec.region_atom_indices)
        rmsds_ang = np.empty(n_frames, dtype=np.float64)
        for i in range(n_frames):
            rmsds_ang[i] = kabsch_rmsd_aligned_numpy(
                terminal[i], ref_coords, mask=mask
            )
        out[f"rmsd_to_{state_name}"] = rmsds_ang * _ANGSTROM_TO_NM

    return out


def basin_membership(
    cv_values: dict[str, np.ndarray],
    basins: dict[str, dict[str, tuple[float, float]]],
) -> dict[str, np.ndarray]:
    """For each named basin, boolean (n,) array: AND across all of that basin's CV range checks."""
    if not basins:
        return {}

    lengths = {
        name: len(np.asarray(arr, dtype=np.float64).ravel())
        for name, arr in cv_values.items()
    }
    if not lengths:
        return {name: np.array([], dtype=bool) for name in basins}
    unique_lengths = set(lengths.values())
    if len(unique_lengths) != 1:
        detail = ", ".join(f"{name}={length}" for name, length in sorted(lengths.items()))
        raise ValueError(
            f"all CV arrays must have the same length; got mismatched lengths: {detail}"
        )
    n = next(iter(unique_lengths))

    result: dict[str, np.ndarray] = {}
    for basin_name, cv_ranges in basins.items():
        mask = np.ones(n, dtype=bool)
        for cv_name, (lo, hi) in cv_ranges.items():
            if cv_name not in cv_values:
                raise ValueError(
                    f"basin {basin_name!r} references unknown CV {cv_name!r}; "
                    f"available: {sorted(cv_values)}"
                )
            vals = np.asarray(cv_values[cv_name], dtype=np.float64).ravel()
            if len(vals) != n:
                raise ValueError(
                    f"CV {cv_name!r} length {len(vals)} != expected n={n}"
                )
            mask &= (vals >= lo) & (vals <= hi)
        result[basin_name] = mask
    return result


def rmsd_by_state_matrix(
    cv_values: dict[str, np.ndarray],
    state_order: list[str],
) -> np.ndarray:
    """Stack cv_values[f"rmsd_to_{state}"] columns in state_order -> (n, S), in nm.

    Raises KeyError naming the missing state if any ``rmsd_to_{state}`` key is absent.
    """
    columns = []
    for state in state_order:
        key = f"rmsd_to_{state}"
        if key not in cv_values:
            raise KeyError(
                f"missing per-state RMSD CV {key!r}; available: {sorted(cv_values)}"
            )
        columns.append(np.asarray(cv_values[key], dtype=np.float64).ravel())
    if not columns:
        return np.empty((0, 0), dtype=np.float64)
    return np.column_stack(columns)


def sigma_reactivity_fn_from_thresholds(
    thresholds: dict,
) -> Callable[[list[float]], bool] | None:
    """Build a check_reactive_sigma-based reactivity predicate from manifest thresholds.

    Looks for ``thresholds["sigma_a_range"]`` and ``thresholds["sigma_b_range"]``,
    each a 2-element [lo, hi].  Returns None if either key is absent.
    """
    sigma_a = thresholds.get("sigma_a_range")
    sigma_b = thresholds.get("sigma_b_range")
    if sigma_a is None or sigma_b is None:
        return None
    if not isinstance(sigma_a, (list, tuple)) or len(sigma_a) != 2:
        raise ValueError("thresholds.sigma_a_range must be a 2-element [lo, hi] list")
    if not isinstance(sigma_b, (list, tuple)) or len(sigma_b) != 2:
        raise ValueError("thresholds.sigma_b_range must be a 2-element [lo, hi] list")
    sigma_a_lo, sigma_a_hi = float(sigma_a[0]), float(sigma_a[1])
    sigma_b_lo, sigma_b_hi = float(sigma_b[0]), float(sigma_b[1])

    def _reactivity_fn(sigmas: list[float]) -> bool:
        return check_reactive_sigma(
            sigmas,
            sigma_a_lo,
            sigma_a_hi,
            sigma_b_lo,
            sigma_b_hi,
        )

    return _reactivity_fn

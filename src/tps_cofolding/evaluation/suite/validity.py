"""PoseBusters and LDDT-PLI validity checks for the evaluation suite.

Optional wrappers used by the ``pli_leakage`` tier joint-success gate
(RMSD + physical validity + interaction accuracy).
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from tps_cofolding.evaluation.suite.config import BenchmarkCase
from tps_cofolding.paths import repo_root as get_repo_root
from tps_cofolding.paths import resolve_repo_path

__all__ = [
    "compute_validity_arrays",
    "evaluate_posebusters_optional",
    "lddt_pli_proxy",
]

_PROTEIN_MOL_TYPE = 0
_NONPOLYMER_MOL_TYPE = 3


def _protein_ligand_indices(
    structure: Any,
    ligand_chain: str | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (protein_atom_indices, ligand_atom_indices) from a Boltz structure."""
    protein: list[int] = []
    ligand: list[int] = []
    nonpoly_chains: list[tuple[str, int, int]] = []
    for chain in structure.chains:
        start = int(chain["atom_idx"])
        n = int(chain["atom_num"])
        mol_type = int(chain["mol_type"])
        name = str(chain["name"]).strip()
        if mol_type == _PROTEIN_MOL_TYPE:
            protein.extend(range(start, start + n))
        elif mol_type == _NONPOLYMER_MOL_TYPE:
            nonpoly_chains.append((name, start, n))
    if ligand_chain is not None:
        pick = next((c for c in nonpoly_chains if c[0] == ligand_chain), None)
        if pick is None:
            raise ValueError(
                f"ligand_chain {ligand_chain!r} not found among NONPOLYMER chains "
                f"{[c[0] for c in nonpoly_chains]}"
            )
        _, start, n = pick
        ligand.extend(range(start, start + n))
    elif nonpoly_chains:
        nonpoly_chains.sort(key=lambda t: t[1])
        _, start, n = nonpoly_chains[0]
        ligand.extend(range(start, start + n))
    return np.asarray(protein, dtype=np.int64), np.asarray(ligand, dtype=np.int64)


def _reference_state_name(case: BenchmarkCase) -> str | None:
    if case.cv_reference_state is not None:
        return case.cv_reference_state
    return case.target_state


def lddt_pli_proxy(
    terminal_coords_ang: np.ndarray,
    reference_coords_ang: np.ndarray,
    *,
    protein_indices: np.ndarray | None = None,
    ligand_indices: np.ndarray | None = None,
    contact_cutoff_ang: float = 4.0,
    lddt_threshold_ang: float = 1.0,
) -> np.ndarray:
    """Lightweight LDDT-PLI proxy: per-frame score in [0,1] from ligand-protein contact preservation.

    For each frame, find protein heavy atoms within ``contact_cutoff`` of reference ligand heavy atoms,
    compare inter-atomic distances to reference; fraction of contacts with
    ``|d_frame - d_ref| <= lddt_threshold``.  No OpenStructure dependency.
    Returns ``(n,)`` float array; ``nan`` if no contacts found for a frame.

    Parameters
    ----------
    terminal_coords_ang:
        Shape ``(n, N, 3)`` or ``(N, 3)`` (single frame).
    reference_coords_ang:
        Shape ``(N, 3)``.
    protein_indices, ligand_indices:
        Atom index arrays defining the protein and ligand subsets.  When either
        is ``None``, returns all-``nan`` scores (caller must supply indices).
    """
    terminal = np.asarray(terminal_coords_ang, dtype=np.float64)
    if terminal.ndim == 2:
        terminal = terminal[None]
    reference = np.asarray(reference_coords_ang, dtype=np.float64)
    n_frames = int(terminal.shape[0])
    scores = np.full(n_frames, np.nan, dtype=np.float64)

    if protein_indices is None or ligand_indices is None:
        return scores
    prot_idx = np.asarray(protein_indices, dtype=np.int64).ravel()
    lig_idx = np.asarray(ligand_indices, dtype=np.int64).ravel()
    if prot_idx.size == 0 or lig_idx.size == 0:
        return scores

    ref_prot = reference[prot_idx]
    ref_lig = reference[lig_idx]
    ref_dists = np.linalg.norm(
        ref_prot[:, np.newaxis, :] - ref_lig[np.newaxis, :, :],
        axis=-1,
    )
    contact_mask = ref_dists <= float(contact_cutoff_ang)
    if not np.any(contact_mask):
        return scores

    ref_contact_dists = ref_dists[contact_mask]
    prot_contact_idx, lig_contact_idx = np.where(contact_mask)

    for i in range(n_frames):
        frame = terminal[i]
        frame_dists = np.linalg.norm(
            frame[prot_idx[prot_contact_idx]] - frame[lig_idx[lig_contact_idx]],
            axis=-1,
        )
        preserved = np.abs(frame_dists - ref_contact_dists) <= float(lddt_threshold_ang)
        scores[i] = float(np.mean(preserved))
    return scores


def evaluate_posebusters_optional(
    terminal_coords_ang: np.ndarray,
    *,
    topo_npz: str | Path | None = None,
    ligand_chain: str | None = None,
) -> tuple[np.ndarray | None, str | None]:
    """Run PoseBusters if the optional ``posebusters`` package is importable.

    Returns ``(pb_valid bool array (n,), None)`` on success, or
    ``(None, skip_reason str)`` if posebusters/rdkit unavailable or ``topo_npz``
    missing.  Uses :class:`PoseBustersTrajEvaluator` when available; otherwise
    returns skip gracefully (does not raise).
    """
    if topo_npz is None:
        return None, "topo_npz missing"
    topo_path = Path(topo_npz).expanduser()
    if not topo_path.is_file():
        return None, f"topo_npz not found: {topo_path}"

    try:
        import importlib.util

        if importlib.util.find_spec("posebusters") is None:
            return None, "posebusters package not installed"
        if importlib.util.find_spec("rdkit") is None:
            return None, "rdkit not available"
    except ImportError:
        return None, "posebusters/rdkit import check failed"

    terminal = np.asarray(terminal_coords_ang, dtype=np.float64)
    if terminal.ndim == 2:
        terminal = terminal[None]
    n_frames = int(terminal.shape[0])
    if n_frames == 0:
        return np.array([], dtype=bool), None

    try:
        from tps_cofolding.evaluation.posebusters import (  # noqa: PLC0415
            PoseBustersTrajEvaluator,
            pass_fraction_from_row,
        )
        from tps_cofolding.io.boltz_npz_export import load_topo  # noqa: PLC0415
    except ImportError as exc:
        return None, f"dependency import failed: {exc}"

    try:
        structure, n_struct = load_topo(topo_path)
    except (ImportError, FileNotFoundError, OSError) as exc:
        return None, f"failed to load topo_npz: {exc}"

    scratch_dir = Path(tempfile.mkdtemp(prefix="tps_validity_pb_"))
    try:
        evaluator = PoseBustersTrajEvaluator(
            structure,
            n_struct,
            scratch_dir,
            mode="redock_fast",
            initial_coords_for_reference_ligand=terminal[0][:n_struct],
            ligand_chain=ligand_chain,
        )
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        return None, f"PoseBustersTrajEvaluator init failed: {exc}"

    pb_valid = np.zeros(n_frames, dtype=bool)
    for i in range(n_frames):
        try:
            row = evaluator.bust_row(terminal[i][:n_struct])
        except (RuntimeError, OSError, ValueError):
            pb_valid[i] = False
            continue
        if row is None or len(row) == 0:
            pb_valid[i] = False
            continue
        pb_valid[i] = bool(pass_fraction_from_row(row) >= 1.0 - 1e-12)
    return pb_valid, None


def compute_validity_arrays(
    terminal_coords_ang: np.ndarray,
    case: BenchmarkCase,
    references: dict[str, np.ndarray],
    *,
    repo_root: Path | str | None = None,
) -> dict[str, Any]:
    """Compute optional validity arrays for report.py consumption.

    Returns dict with keys:

    - ``pb_valid``: ``(n,)`` bool or ``None``
    - ``lddt_pli``: ``(n,)`` float or ``None``
    - ``validity_skipped``: list of reasons for any skipped checks
    """
    terminal = np.asarray(terminal_coords_ang, dtype=np.float64)
    if terminal.ndim == 2:
        terminal = terminal[None]

    skipped: list[str] = []
    pb_valid: np.ndarray | None = None
    lddt_pli: np.ndarray | None = None

    ref_state = _reference_state_name(case)
    ref_coords: np.ndarray | None = None
    if ref_state is not None and ref_state in references:
        ref_coords = references[ref_state]
    elif references:
        ref_coords = next(iter(references.values()))

    root = Path(repo_root) if repo_root is not None else get_repo_root()
    topo_path: Path | None = None
    if case.topo_npz is not None:
        topo_path = resolve_repo_path(case.topo_npz, root=root)
        if not topo_path.is_file():
            skipped.append(f"topo_npz not found: {topo_path}")
            topo_path = None

    protein_idx: np.ndarray | None = None
    ligand_idx: np.ndarray | None = None
    if topo_path is not None:
        try:
            from tps_cofolding.io.boltz_npz_export import load_topo  # noqa: PLC0415

            structure, _n_struct = load_topo(topo_path)
            protein_idx, ligand_idx = _protein_ligand_indices(structure, ligand_chain=None)
        except (ImportError, FileNotFoundError, OSError, ValueError) as exc:
            skipped.append(f"failed to load topology for LDDT-PLI: {exc}")

    if ref_coords is not None and protein_idx is not None and ligand_idx is not None:
        if ligand_idx.size == 0:
            skipped.append("no ligand chain found in topology for LDDT-PLI")
        else:
            lddt_pli = lddt_pli_proxy(
                terminal,
                ref_coords,
                protein_indices=protein_idx,
                ligand_indices=ligand_idx,
            )
    elif ref_coords is None:
        skipped.append("no reference coordinates for LDDT-PLI")
    elif protein_idx is None or ligand_idx is None:
        if not any(s.startswith("topo_npz") or "topology" in s for s in skipped):
            skipped.append("topo_npz missing for LDDT-PLI")

    pb, pb_skip = evaluate_posebusters_optional(
        terminal,
        topo_npz=topo_path,
        ligand_chain=None,
    )
    if pb_skip is not None:
        if pb_skip not in skipped:
            skipped.append(pb_skip)
    else:
        pb_valid = pb

    return {
        "pb_valid": pb_valid,
        "lddt_pli": lddt_pli,
        "validity_skipped": skipped,
    }

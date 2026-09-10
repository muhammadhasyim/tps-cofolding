"""Distributional sampler metrics for ASBS rollout evaluation.

Compares a batch of generated structures against a reference ensemble using
metrics aligned with Meta ``adjoint_samplers`` (energy / distance 1-Wasserstein)
and protein coverage (nearest-reference Kabsch RMSD).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from tps_cofolding.core.bridge import kabsch_rmsd_aligned_numpy, kabsch_rmsd_aligned_torch
from tps_cofolding.evaluation.distribution_metrics import wasserstein_1d

_ANGSTROM_TO_NM = 0.1
_STANDARD_CV_KEYS = ("rg", "rmsd", "ligand_rmsd", "ligand_contacts")


def interatomic_distances_numpy(
    coords: np.ndarray,
    *,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Upper-triangle pairwise distances for one structure ``(N, 3)``."""
    x = np.asarray(coords, dtype=np.float64)
    if x.ndim != 2 or x.shape[-1] != 3:
        raise ValueError(f"coords must be (N, 3), got {x.shape}")
    n = int(x.shape[0])
    if mask is not None:
        m = np.asarray(mask, dtype=bool).reshape(-1)
        idx = np.flatnonzero(m)
        x = x[idx]
        n = int(x.shape[0])
    if n < 2:
        return np.zeros(0, dtype=np.float64)
    diff = x[:, None, :] - x[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    tri = np.triu(np.ones((n, n), dtype=bool), k=1)
    return dist[tri]


def _flatten_interatomic_distances(
    ensemble: np.ndarray,
    *,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Concatenate interatomic distances over ensemble frames ``(T, N, 3)``."""
    frames = np.asarray(ensemble, dtype=np.float64)
    if frames.ndim == 2:
        frames = frames[None]
    parts = [
        interatomic_distances_numpy(frames[i], mask=mask)
        for i in range(int(frames.shape[0]))
    ]
    if not parts:
        return np.zeros(0, dtype=np.float64)
    return np.concatenate(parts)


def nearest_reference_rmsd_numpy(
    mobile: np.ndarray,
    reference_ensemble: np.ndarray,
    *,
    mask: np.ndarray | None = None,
) -> float:
    """Min Kabsch RMSD from ``mobile`` to any reference frame."""
    ref = np.asarray(reference_ensemble, dtype=np.float64)
    if ref.ndim == 2:
        ref = ref[None]
    mobile_t = torch.as_tensor(mobile, dtype=torch.float64)
    if mobile_t.dim() == 2:
        mobile_t = mobile_t.unsqueeze(0)
    mask_t = None
    if mask is not None:
        mask_t = torch.as_tensor(mask, dtype=torch.bool)
        if mask_t.dim() == 1:
            mask_t = mask_t.unsqueeze(0)
    best = float("inf")
    for frame in ref:
        ref_t = torch.as_tensor(frame, dtype=torch.float64).unsqueeze(0)
        rmsd = kabsch_rmsd_aligned_torch(mobile_t, ref_t, mask=mask_t)
        best = min(best, float(rmsd.mean().item()))
    return best


def ca_indices_from_atom_keys(
    atom_keys: Sequence[tuple[str, int, str]],
) -> np.ndarray:
    """Return atom indices for Cα atoms in ``AllAtomTopology.atom_keys`` order."""
    idx = [i for i, key in enumerate(atom_keys) if len(key) >= 3 and key[2] == "CA"]
    return np.asarray(idx, dtype=np.int64)


def ca_indices_from_boltz_topo_npz(topo_npz: Path) -> np.ndarray:
    """Return Cα indices in Boltz heavy-atom structure-walk order."""
    from tps_cofolding.io.all_atom_topology import boltz_atom_keys_from_structure
    from tps_cofolding.io.boltz_npz_export import load_topo

    structure, _ = load_topo(topo_npz)
    keys = boltz_atom_keys_from_structure(structure)
    return ca_indices_from_atom_keys(keys)


def rg_ca_nm(coords_ang: np.ndarray, ca_indices: np.ndarray) -> float:
    """Cα radius of gyration in nm (coords in Å)."""
    idx = np.asarray(ca_indices, dtype=np.int64)
    if idx.size == 0:
        return float("nan")
    pts = np.asarray(coords_ang, dtype=np.float64)[idx] * _ANGSTROM_TO_NM
    com = pts.mean(axis=0)
    return float(np.sqrt(((pts - com) ** 2).sum(axis=-1).mean()))


def rmsd_ca_to_reference_nm(
    coords_ang: np.ndarray,
    reference_ang: np.ndarray,
    ca_indices: np.ndarray,
) -> float:
    """Kabsch-aligned Cα RMSD to a reference structure in nm (coords in Å)."""
    idx = np.asarray(ca_indices, dtype=np.int64)
    if idx.size == 0:
        return float("nan")
    mobile = np.asarray(coords_ang, dtype=np.float64)[idx]
    ref = np.asarray(reference_ang, dtype=np.float64)[idx]
    rmsd_ang = kabsch_rmsd_aligned_numpy(mobile, ref)
    return float(rmsd_ang * _ANGSTROM_TO_NM)


def compute_generated_cv_samples_nm(
    generated: np.ndarray,
    reference_ang: np.ndarray,
    ca_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Pool Cα Rg and RMSD samples (nm) for generated structures ``(G, N, 3)``."""
    samples = compute_generated_cv_samples(
        generated,
        reference_ang,
        ("rg", "rmsd"),
        ca_indices=ca_indices,
    )
    return samples["rg"], samples["rmsd"]


def _cv_w1_metric_key(cv_name: str) -> str:
    return f"cv_{str(cv_name).strip().lower()}_w1"


def _heavy_atom_indices_from_structure(
    structure: Any,
    atom_indices: np.ndarray,
) -> np.ndarray:
    """Filter *atom_indices* to non-hydrogen atoms using Boltz structure metadata."""
    atoms = structure.atoms
    heavy: list[int] = []
    for idx in np.asarray(atom_indices, dtype=np.int64).reshape(-1):
        name = str(atoms[int(idx)]["name"]).strip().upper()
        if name.startswith("H"):
            continue
        heavy.append(int(idx))
    return np.asarray(heavy, dtype=np.int64)


def _ligand_rmsd_mdd_style_nm(
    coords_ang: np.ndarray,
    reference_ang: np.ndarray,
    *,
    protein_ca_idx: np.ndarray,
    ligand_heavy_idx: np.ndarray,
    ref_ligand_heavy: np.ndarray,
) -> float:
    """Ligand heavy-atom RMSD (nm) after superposing protein Cα to reference."""
    ca_idx = np.asarray(protein_ca_idx, dtype=np.int64)
    lig_idx = np.asarray(ligand_heavy_idx, dtype=np.int64)
    if ca_idx.size < 3 or lig_idx.size == 0:
        return float("nan")
    mobile = np.asarray(coords_ang, dtype=np.float64)
    ref = np.asarray(reference_ang, dtype=np.float64)
    ca_idx = np.asarray(protein_ca_idx, dtype=np.int64)
    lig_idx = np.asarray(ligand_heavy_idx, dtype=np.int64)
    if ca_idx.size < 3 or lig_idx.size == 0:
        return float("nan")
    mobile_ca = mobile[ca_idx]
    ref_ca = ref[ca_idx]
    c_mob = mobile_ca.mean(axis=0)
    c_ref = ref_ca.mean(axis=0)
    p = mobile_ca - c_mob
    q = ref_ca - c_ref
    h = p.T @ q
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    corr = np.diag([1.0, 1.0, d])
    rot = vt.T @ corr @ u.T
    aligned = (mobile - c_mob) @ rot + c_ref
    diff = aligned[lig_idx] - ref_ligand_heavy
    rmsd = float(np.sqrt((diff * diff).sum(axis=-1).mean()))
    return rmsd * _ANGSTROM_TO_NM


def _ligand_contacts_mdd_style(
    coords_ang: np.ndarray,
    *,
    protein_heavy_idx: np.ndarray,
    ligand_heavy_idx: np.ndarray,
    cutoff_nm: float = 0.45,
) -> float:
    """Protein-ligand heavy-atom contact count (MDD FES convention)."""
    prot_idx = np.asarray(protein_heavy_idx, dtype=np.int64)
    lig_idx = np.asarray(ligand_heavy_idx, dtype=np.int64)
    if prot_idx.size == 0 or lig_idx.size == 0:
        return float("nan")
    mobile = np.asarray(coords_ang, dtype=np.float64)
    prot = mobile[prot_idx] * _ANGSTROM_TO_NM
    lig = mobile[lig_idx] * _ANGSTROM_TO_NM
    diff = prot[:, None, :] - lig[None, :, :]
    dist2 = np.sum(diff * diff, axis=-1)
    cutoff2 = float(cutoff_nm) ** 2
    return float(np.count_nonzero(dist2 < cutoff2))


def _build_mdd_style_ligand_indexer(
    topo_npz: str | Path,
    reference_ang: np.ndarray,
    *,
    all_atom_topology: Any | None = None,
) -> dict[str, np.ndarray]:
    """Build heavy-atom index arrays for MDD-compatible ligand CV evaluation."""
    from tps_cofolding.backends.boltz.cv_pose import (
        _heavy_atom_indices_from_structure,
        build_pose_cv_indexer,
    )
    from tps_cofolding.io.boltz_npz_export import load_topo

    ref = np.asarray(reference_ang, dtype=np.float64)
    structure = None
    if all_atom_topology is None:
        structure, _ = load_topo(Path(topo_npz))
        indexer = build_pose_cv_indexer(ref, structure=structure)
    else:
        indexer = build_pose_cv_indexer(ref, all_atom_topology=all_atom_topology)
        structure, _ = load_topo(Path(topo_npz))

    if all_atom_topology is not None:
        heavy_mask = np.asarray(all_atom_topology.heavy_atom_mask, dtype=bool)
        protein_heavy = np.asarray(
            [i for i in indexer.protein_idx if heavy_mask[int(i)]],
            dtype=np.int64,
        )
    else:
        protein_heavy = _heavy_atom_indices_from_structure(structure, indexer.protein_idx)

    ligand_heavy = np.asarray(indexer.ligand_heavy_idx, dtype=np.int64)
    protein_ca = np.asarray(indexer.protein_ca_idx, dtype=np.int64)
    ref_ligand_heavy = ref[ligand_heavy] if ligand_heavy.size else np.zeros((0, 3))
    return {
        "protein_ca_idx": protein_ca,
        "protein_heavy_idx": protein_heavy,
        "ligand_heavy_idx": ligand_heavy,
        "ref_ligand_heavy": ref_ligand_heavy,
        "pocket_heavy_idx": np.asarray(indexer.pocket_heavy_idx, dtype=np.int64),
        "pocket_ca_idx": np.asarray(indexer.pocket_ca_idx, dtype=np.int64),
    }


def _ligand_pocket_dist_nm(
    coords_ang: np.ndarray,
    *,
    ligand_heavy_idx: np.ndarray,
    pocket_ca_idx: np.ndarray | None = None,
    pocket_heavy_idx: np.ndarray | None = None,
) -> float:
    """Ligand COM to binding-pocket Cα COM distance (nm)."""
    lig_idx = np.asarray(ligand_heavy_idx, dtype=np.int64)
    if pocket_ca_idx is not None:
        pocket_idx = np.asarray(pocket_ca_idx, dtype=np.int64)
    elif pocket_heavy_idx is not None:
        pocket_idx = np.asarray(pocket_heavy_idx, dtype=np.int64)
    else:
        pocket_idx = np.array([], dtype=np.int64)
    if lig_idx.size == 0 or pocket_idx.size == 0:
        return float("nan")
    mobile = np.asarray(coords_ang, dtype=np.float64)
    lig_com = mobile[lig_idx].mean(axis=0)
    pocket_com = mobile[pocket_idx].mean(axis=0)
    dist_ang = float(np.linalg.norm(lig_com - pocket_com))
    return dist_ang * _ANGSTROM_TO_NM


def compute_generated_cv_samples(
    generated: np.ndarray,
    reference_ang: np.ndarray,
    cv_names: Sequence[str],
    *,
    ca_indices: np.ndarray | None = None,
    topo_npz: str | Path | None = None,
    all_atom_topology: Any | None = None,
) -> dict[str, np.ndarray]:
    """Compute pooled CV samples for generated structures ``(G, N, 3)`` in Å.

    Returns arrays keyed by CV name.  ``rg`` / ``rmsd`` use Cα indices (nm).
    ``ligand_rmsd`` / ``ligand_contacts`` / ``ligand_pocket_dist`` follow MDD /
    Boltz pose CV definitions and require ``topo_npz``.
    """
    gen = np.asarray(generated, dtype=np.float64)
    if gen.ndim == 2:
        gen = gen[None]
    ref = np.asarray(reference_ang, dtype=np.float64)
    names = [str(n).strip().lower() for n in cv_names if str(n).strip()]
    if not names:
        return {}

    ligand_ctx: dict[str, np.ndarray] | None = None
    needs_ligand = any(
        n in {"ligand_rmsd", "ligand_contacts", "ligand_pocket_dist"} for n in names
    )
    if needs_ligand:
        if topo_npz is None:
            raise ValueError(
                "ligand CV evaluation requires topo_npz (Boltz processed structure)."
            )
        ligand_ctx = _build_mdd_style_ligand_indexer(
            topo_npz,
            ref,
            all_atom_topology=all_atom_topology,
        )

    out: dict[str, list[float]] = {name: [] for name in names}
    for frame in gen:
        for name in names:
            if name == "rg":
                if ca_indices is None or np.asarray(ca_indices).size == 0:
                    out[name].append(float("nan"))
                else:
                    out[name].append(rg_ca_nm(frame, ca_indices))
            elif name == "rmsd":
                if ca_indices is None or np.asarray(ca_indices).size == 0:
                    out[name].append(float("nan"))
                else:
                    out[name].append(rmsd_ca_to_reference_nm(frame, ref, ca_indices))
            elif name == "ligand_rmsd":
                assert ligand_ctx is not None
                out[name].append(
                    _ligand_rmsd_mdd_style_nm(
                        frame,
                        ref,
                        protein_ca_idx=ligand_ctx["protein_ca_idx"],
                        ligand_heavy_idx=ligand_ctx["ligand_heavy_idx"],
                        ref_ligand_heavy=ligand_ctx["ref_ligand_heavy"],
                    )
                )
            elif name == "ligand_contacts":
                assert ligand_ctx is not None
                out[name].append(
                    _ligand_contacts_mdd_style(
                        frame,
                        protein_heavy_idx=ligand_ctx["protein_heavy_idx"],
                        ligand_heavy_idx=ligand_ctx["ligand_heavy_idx"],
                    )
                )
            elif name == "ligand_pocket_dist":
                assert ligand_ctx is not None
                out[name].append(
                    _ligand_pocket_dist_nm(
                        frame,
                        ligand_heavy_idx=ligand_ctx["ligand_heavy_idx"],
                        pocket_ca_idx=ligand_ctx["pocket_ca_idx"],
                    )
                )
            else:
                raise ValueError(f"unsupported sampler-eval CV: {name!r}")
    return {name: np.asarray(vals, dtype=np.float64) for name, vals in out.items()}


def resolve_reference_cv_npz(
    base: str | Path,
    target_name: str,
) -> Path | None:
    """Resolve per-target reference CV cache from a directory or explicit file path."""
    path = Path(base)
    if path.is_file():
        return path
    candidate = path / f"{target_name}_ref_cvs.npz"
    if candidate.is_file():
        return candidate
    return None


def load_reference_cv_npz(
    path: str | Path,
    cv_names: Sequence[str] | None = None,
) -> dict[str, np.ndarray]:
    """Load pooled reference CV arrays from a precomputed cache."""
    data = np.load(Path(path), allow_pickle=False)
    if cv_names is not None:
        names = [str(n).strip().lower() for n in cv_names if str(n).strip()]
        missing = [n for n in names if n not in data]
        if missing:
            raise KeyError(f"{path} missing CV arrays: {missing}")
        return {
            name: np.asarray(data[name], dtype=np.float64).reshape(-1)
            for name in names
        }
    if "rg" in data.files and "rmsd" in data.files:
        return {
            "rg": np.asarray(data["rg"], dtype=np.float64).reshape(-1),
            "rmsd": np.asarray(data["rmsd"], dtype=np.float64).reshape(-1),
        }
    available = [name for name in _STANDARD_CV_KEYS if name in data.files]
    if not available:
        raise KeyError(
            f"{path} must contain 'rg'/'rmsd' or one of {_STANDARD_CV_KEYS}"
        )
    return {
        name: np.asarray(data[name], dtype=np.float64).reshape(-1)
        for name in available
    }


def load_reference_ensemble(
    native_x1: torch.Tensor | np.ndarray,
    *,
    ensemble_npz: str | Path | None = None,
    atom_mask: torch.Tensor | np.ndarray | None = None,
) -> np.ndarray:
    """Build reference ensemble ``(R, N, 3)`` from native cache and optional NPZ."""
    if ensemble_npz is not None:
        path = Path(ensemble_npz)
        data = np.load(path, allow_pickle=False)
        if "coords" in data:
            coords = np.asarray(data["coords"], dtype=np.float32)
        elif "x1" in data:
            coords = np.asarray(data["x1"], dtype=np.float32)
        else:
            raise KeyError(f"{path} must contain 'coords' or 'x1'")
        if coords.ndim == 2:
            coords = coords[None]
        return coords.astype(np.float64, copy=False)

    if isinstance(native_x1, torch.Tensor):
        native = native_x1.detach().cpu().numpy()
    else:
        native = np.asarray(native_x1, dtype=np.float64)
    if native.ndim == 3:
        return native.astype(np.float64, copy=False)
    if native.ndim == 2:
        return native[None].astype(np.float64, copy=False)
    raise ValueError(f"native_x1 must be (N,3) or (1,N,3), got {native.shape}")


def atom_mask_for_sampler_eval(
    atom_mask: torch.Tensor | np.ndarray | None,
) -> np.ndarray | None:
    """Return a 1-D atom mask for single-structure sampler metrics.

    Rollout eval uses batch size 1 while inner training may pass ``(B, N)`` masks.
    """
    if atom_mask is None:
        return None
    if isinstance(atom_mask, torch.Tensor):
        mask_np = atom_mask.detach().cpu().numpy()
    else:
        mask_np = np.asarray(atom_mask)
    if mask_np.ndim == 3:
        mask_np = mask_np.reshape(-1, mask_np.shape[-1])[0]
    elif mask_np.ndim >= 2 and mask_np.shape[0] > 1:
        mask_np = mask_np[0]
    return mask_np


def compute_asbs_sampler_metrics(
    generated: np.ndarray,
    reference_ensemble: np.ndarray,
    *,
    atom_mask: np.ndarray | None = None,
    gen_energies: np.ndarray | None = None,
    ref_energies: np.ndarray | None = None,
    reference_cv_npz: str | Path | None = None,
    ca_indices: np.ndarray | None = None,
    cv_names: Sequence[str] | None = None,
    topo_npz: str | Path | None = None,
) -> dict[str, float]:
    """Compute distributional sampler metrics.

    Parameters
    ----------
    generated
        Generated samples ``(G, N, 3)`` or ``(N, 3)``.
    reference_ensemble
        Reference frames ``(R, N, 3)`` or ``(N, 3)``.
    atom_mask
        Optional atom mask ``(N,)`` applied to distance and RMSD metrics.
    gen_energies, ref_energies
        Optional per-sample scalar energies for ``energy_w1``.
    reference_cv_npz
        Optional precomputed reference CV cache.
    ca_indices
        Cα atom indices for ``rg`` / ``rmsd`` CV metrics.
    cv_names
        CV names to compare via 1-Wasserstein (e.g. ``("rg", "rmsd")``).
    topo_npz
        Boltz topology NPZ for ligand CV evaluation.

    Returns
    -------
    dict
        ``energy_w1``, ``dist_w1``, ``rmsd_to_nearest_mean``, ``coverage_rmsd_p50``,
        and optional ``cv_{name}_w1`` keys.
    """
    gen = np.asarray(generated, dtype=np.float64)
    if gen.ndim == 2:
        gen = gen[None]
    ref = np.asarray(reference_ensemble, dtype=np.float64)
    if ref.ndim == 2:
        ref = ref[None]

    gen_dists = _flatten_interatomic_distances(gen, mask=atom_mask)
    ref_dists = _flatten_interatomic_distances(ref, mask=atom_mask)
    dist_w1 = float(wasserstein_1d(gen_dists, ref_dists)) if gen_dists.size and ref_dists.size else float("nan")

    nearest = [
        nearest_reference_rmsd_numpy(gen[i], ref, mask=atom_mask)
        for i in range(int(gen.shape[0]))
    ]
    nearest_arr = np.asarray(nearest, dtype=np.float64)
    rmsd_mean = float(np.mean(nearest_arr)) if nearest_arr.size else float("nan")
    rmsd_p50 = float(np.median(nearest_arr)) if nearest_arr.size else float("nan")

    energy_w1 = float("nan")
    if gen_energies is not None and ref_energies is not None:
        energy_w1 = float(
            wasserstein_1d(
                np.asarray(gen_energies, dtype=np.float64).reshape(-1),
                np.asarray(ref_energies, dtype=np.float64).reshape(-1),
            )
        )

    out: dict[str, float] = {
        "energy_w1": energy_w1,
        "dist_w1": dist_w1,
        "rmsd_to_nearest_mean": rmsd_mean,
        "coverage_rmsd_p50": rmsd_p50,
    }

    if reference_cv_npz is not None:
        if cv_names is not None:
            names = [str(n).strip().lower() for n in cv_names if str(n).strip()]
            ref_cv = load_reference_cv_npz(reference_cv_npz, cv_names=names)
        elif ca_indices is not None and np.asarray(ca_indices).size > 0:
            names = ["rg", "rmsd"]
            ref_cv = load_reference_cv_npz(reference_cv_npz, cv_names=names)
        else:
            ref_cv = load_reference_cv_npz(reference_cv_npz)
            names = list(ref_cv.keys())
        if names:
            ref_native = ref[0]
            gen_cv = compute_generated_cv_samples(
                gen,
                ref_native,
                names,
                ca_indices=ca_indices,
                topo_npz=topo_npz,
            )
            for name in names:
                gen_vals = gen_cv.get(name, np.zeros(0, dtype=np.float64))
                ref_vals = ref_cv.get(name, np.zeros(0, dtype=np.float64))
                if gen_vals.size and ref_vals.size:
                    out[_cv_w1_metric_key(name)] = float(
                        wasserstein_1d(gen_vals, ref_vals)
                    )

    return out


def collect_rollout_terminal_samples(
    *,
    n_rollouts: int,
    eval_fn,
) -> np.ndarray:
    """Run ``eval_fn`` ``n_rollouts`` times and stack terminal coords ``(G, N, 3)``."""
    samples: list[np.ndarray] = []
    for _ in range(max(int(n_rollouts), 1)):
        metrics = eval_fn()
        x_term = metrics.get("_x_term")
        if x_term is None:
            continue
        arr = x_term.detach().cpu().numpy()
        if arr.ndim == 3:
            arr = arr[0]
        samples.append(arr)
    if not samples:
        raise RuntimeError("No rollout terminal samples collected for sampler eval")
    return np.stack(samples, axis=0)


def evaluate_asbs_sampler_from_rollouts(
    *,
    n_rollouts: int,
    eval_fn,
    reference_ensemble: np.ndarray,
    atom_mask: np.ndarray | None = None,
    gen_energies: np.ndarray | None = None,
    ref_energies: np.ndarray | None = None,
    reference_cv_npz: str | Path | None = None,
    ca_indices: np.ndarray | None = None,
    cv_names: Sequence[str] | None = None,
    topo_npz: str | Path | None = None,
) -> dict[str, float]:
    """Collect rollout samples and compute distributional metrics."""
    generated = collect_rollout_terminal_samples(n_rollouts=n_rollouts, eval_fn=eval_fn)
    return compute_asbs_sampler_metrics(
        generated,
        reference_ensemble,
        atom_mask=atom_mask,
        gen_energies=gen_energies,
        ref_energies=ref_energies,
        reference_cv_npz=reference_cv_npz,
        ca_indices=ca_indices,
        cv_names=cv_names,
        topo_npz=topo_npz,
    )


def sampler_metrics_to_wandb(metrics: dict[str, float]) -> dict[str, float]:
    """Filter finite sampler metrics for W&B logging."""
    out: dict[str, float] = {}
    for key, val in metrics.items():
        if isinstance(val, (int, float)) and np.isfinite(val):
            out[key] = float(val)
    return out

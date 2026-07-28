"""Free energy landscape estimation from MDD protein-ligand MD trajectories.

Loads trajectories indexed by ``mdd_catalog``, computes protein-ligand
collective variables (Cα radius of gyration, ligand RMSD after protein
superposition, protein-ligand contact count), and estimates 1-D / 2-D FES
via weighted histograms.
"""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np

from tps_cofolding.backends.boltz.cache_topology import CacheTopologyBundle

logger = logging.getLogger(__name__)

from tps_cofolding.data.mdd_catalog import MddTarget, TrajectoryRef
from tps_cofolding.evaluation.fes_smoothing import (
    DEFAULT_GPR_STD_MASK_KBT,
    DEFAULT_KDE_DENSITY_FLOOR,
    FesMethod,
    MultiMethodFesBundle,
    compute_multimethod_fes,
    plot_fes_comparison,
    save_multimethod_npz_fields,
)
from tps_cofolding.paths import coerce_repo_root
from tps_cofolding.paths import resolve_repo_path as _resolve_repo_path
from tps_cofolding.paths import repo_root as _repo_root

CvName = Literal["rg", "ligand_rmsd", "ligand_contacts"]
CvReference = Literal["boltz_x1", "mdtraj"]

__all__ = [
    "TargetCvSamples",
    "TargetFesResult",
    "boltz_yaml_for_mdd_target",
    "boltz_yaml_for_trypsin_target",
    "collect_model_cv_samples",
    "collect_target_cvs",
    "collect_target_cvs_boltz_x1",
    "compute_ligand_rmsd_after_superposition",
    "compute_protein_ligand_contacts",
    "compute_rg_ca",
    "estimate_mdd_model_fes_from_coords",
    "estimate_target_fes",
    "find_target",
    "load_native_coords_angstrom",
    "load_holo_reference_trajectory",
    "load_reference_fes_npz",
    "native_boltz_cv_values",
    "native_holo_cv_values",
    "load_trajectory",
    "resolve_mdd_boltz_topology",
    "resolve_repo_path",
    "save_fes_artifacts",
    "CvReference",
    "MDD_DEFAULT_GPR_STD_MASK_KBT",
    "MDD_DEFAULT_GPR_SUPPORT_CLOSE_ITERATIONS",
    "MDD_DEFAULT_KDE_2D_BW_SCALE",
    "MDD_DEFAULT_N_BINS",
    "MDD_DEFAULT_STRIDE",
]

_REPO_ROOT = _repo_root()
_KBT_300K_KJ_MOL = 8.314462618e-3 * 300.0  # kJ/mol at 300 K
# MDD trajectories are ~2k frames vs ~40k for GB99dms; use coarser grids and broader smoothing.
MDD_DEFAULT_STRIDE = 1
MDD_DEFAULT_N_BINS = 25
MDD_DEFAULT_KDE_2D_BW_SCALE = 0.8
MDD_DEFAULT_GPR_STD_MASK_KBT = 4.0
MDD_DEFAULT_GPR_SUPPORT_CLOSE_ITERATIONS = 2
_CA_SELECT = "name CA"
_CONTACT_CUTOFF_NM = 0.45

_NON_LIGAND_RESNAMES = {
    "HOH", "WAT", "DOD", "SOL", "TIP", "TIP3", "T3P",
    "NA", "K", "CL", "MG", "CA", "MN", "ZN", "FE", "CU", "CO", "NI",
    "SO4", "PO4", "NO3", "ACT", "ACE", "NH4",
}


@dataclasses.dataclass(frozen=True)
class TargetCvSamples:
    """Pooled CV time series for one MDD target."""

    target_name: str
    rg: np.ndarray
    ligand_rmsd: np.ndarray
    ligand_contacts: np.ndarray
    n_frames: int
    n_trajectories: int


@dataclasses.dataclass(frozen=True)
class TargetFesResult:
    """Estimated FES artifacts for one target."""

    target_name: str
    cv_x: CvName
    cv_y: CvName
    x_centres: np.ndarray
    y_centres: np.ndarray
    fes_2d: np.ndarray
    fes_x: np.ndarray
    fes_y: np.ndarray
    kbt: float
    n_frames: int
    fes_2d_kde: np.ndarray | None = None
    fes_x_kde: np.ndarray | None = None
    fes_y_kde: np.ndarray | None = None
    fes_2d_gpr: np.ndarray | None = None
    fes_x_gpr: np.ndarray | None = None
    fes_y_gpr: np.ndarray | None = None
    fes_2d_gpr_std: np.ndarray | None = None
    fes_x_gpr_std: np.ndarray | None = None
    fes_y_gpr_std: np.ndarray | None = None
    methods: tuple[FesMethod, ...] = ("histogram", "kde", "gpr")


def resolve_repo_path(
    path: str | Path,
    *,
    root: Path | str | None = None,
    repo_root: Path | str | None = None,
    repo_root_path: Path | str | None = None,
) -> Path:
    """Compatibility wrapper around :func:`tps_cofolding.paths.resolve_repo_path`."""
    base = coerce_repo_root(
        root=root,
        repo_root=repo_root,
        repo_root_path=repo_root_path,
    )
    return _resolve_repo_path(path, root=base if base is not None else _REPO_ROOT)


def load_trajectory(
    ref: TrajectoryRef,
    *,
    repo_root: Path | str | None = None,
    stride: int = 1,
    max_frames: int | None = None,
):
    """Load one trajectory referenced by the MDD catalog."""
    import mdtraj as md

    if stride < 1:
        raise ValueError("stride must be >= 1")
    traj_path = resolve_repo_path(ref.path, repo_root=repo_root)
    if not traj_path.is_file():
        raise FileNotFoundError(traj_path)

    top_path = resolve_repo_path(ref.topology, repo_root=repo_root) if ref.topology else None
    if top_path is not None and not top_path.is_file():
        raise FileNotFoundError(top_path)

    suffix = traj_path.suffix.lower()
    if suffix == ".xtc":
        if top_path is None:
            raise ValueError(f"XTC trajectory requires topology: {traj_path}")
        traj = md.load(str(traj_path), top=str(top_path), stride=stride)
    elif suffix == ".dcd":
        if top_path is None:
            raise ValueError(f"DCD trajectory requires topology: {traj_path}")
        traj = md.load(str(traj_path), top=str(top_path), stride=stride)
    else:
        raise ValueError(f"Unsupported trajectory format: {traj_path}")

    if max_frames is not None and traj.n_frames > max_frames:
        traj = traj[:max_frames]
    return traj


def compute_rg_ca(traj) -> np.ndarray:
    """Cα radius of gyration in nm for each frame."""
    import mdtraj as md

    ca_idx = traj.topology.select(_CA_SELECT)
    if ca_idx.size == 0:
        raise ValueError("trajectory has no Cα atoms")
    ca_traj = traj.atom_slice(ca_idx)
    return md.compute_rg(ca_traj)


def _ligand_atom_indices(traj) -> np.ndarray:
    indices: list[int] = []
    for atom in traj.topology.atoms:
        res = atom.residue
        if res.is_protein:
            continue
        if res.name.upper() in _NON_LIGAND_RESNAMES:
            continue
        if atom.element is not None and atom.element.symbol == "H":
            continue
        indices.append(atom.index)
    return np.asarray(indices, dtype=int)


def _protein_heavy_atom_indices(traj) -> np.ndarray:
    indices: list[int] = []
    for atom in traj.topology.atoms:
        if not atom.residue.is_protein:
            continue
        if atom.element is not None and atom.element.symbol == "H":
            continue
        indices.append(atom.index)
    return np.asarray(indices, dtype=int)


def compute_ligand_rmsd_after_superposition(
    traj,
    *,
    reference_frame: int = 0,
    reference_traj=None,
) -> np.ndarray:
    """Ligand heavy-atom RMSD in nm after superposing protein Cα atoms.

    When ``reference_traj`` is provided (typically frame 0 of the first
    trajectory), protein Cα atoms are superposed to that reference and ligand
    RMSD is measured against its ligand coordinates at frame 0.
    """
    import mdtraj as md

    ca_idx = traj.topology.select(_CA_SELECT)
    lig_idx = _ligand_atom_indices(traj)
    if ca_idx.size == 0:
        raise ValueError("trajectory has no Cα atoms")
    if lig_idx.size == 0:
        raise ValueError("trajectory has no ligand heavy atoms")

    if reference_traj is not None:
        ref_ca_idx = reference_traj.topology.select(_CA_SELECT)
        ref_lig_idx = _ligand_atom_indices(reference_traj)
        aligned = traj.superpose(reference_traj, frame=0, atom_indices=ca_idx)
        ref_lig = reference_traj.atom_slice(ref_lig_idx)[0:1]
        lig_traj = aligned.atom_slice(lig_idx)
        return md.rmsd(lig_traj, ref_lig, 0)

    aligned = traj.superpose(traj, frame=reference_frame, atom_indices=ca_idx)
    lig_traj = aligned.atom_slice(lig_idx)
    return md.rmsd(lig_traj, lig_traj, reference_frame)


def compute_protein_ligand_contacts(traj, *, cutoff_nm: float = _CONTACT_CUTOFF_NM) -> np.ndarray:
    """Protein-ligand heavy-atom contact count per frame."""
    prot_idx = _protein_heavy_atom_indices(traj)
    lig_idx = _ligand_atom_indices(traj)
    if prot_idx.size == 0 or lig_idx.size == 0:
        raise ValueError("trajectory missing protein or ligand atoms for contacts")

    counts = np.zeros(traj.n_frames, dtype=np.float64)
    cutoff2 = cutoff_nm * cutoff_nm
    for frame in range(traj.n_frames):
        xyz = traj.xyz[frame]
        prot = xyz[prot_idx]
        lig = xyz[lig_idx]
        diff = prot[:, None, :] - lig[None, :, :]
        dist2 = np.sum(diff * diff, axis=-1)
        counts[frame] = float(np.count_nonzero(dist2 < cutoff2))
    return counts


def collect_target_cvs(
    target: MddTarget,
    *,
    repo_root: Path | str | None = None,
    stride: int = 1,
    max_frames_per_traj: int | None = None,
) -> TargetCvSamples:
    """Pool CV samples across all trajectories for one MDD target.

    Ligand RMSD uses a single global reference: frame 0 of the first trajectory
    (protein Cα superposition, then ligand RMSD to that reference pose).
    """
    if not target.trajectories:
        raise ValueError(f"target {target.name!r} has no trajectories")

    rg_parts: list[np.ndarray] = []
    rmsd_parts: list[np.ndarray] = []
    contact_parts: list[np.ndarray] = []
    reference_traj = None
    for i, ref in enumerate(target.trajectories):
        traj = load_trajectory(
            ref,
            repo_root=repo_root,
            stride=stride,
            max_frames=max_frames_per_traj,
        )
        if i == 0:
            reference_traj = traj[0:1]
        rg_parts.append(compute_rg_ca(traj))
        rmsd_parts.append(
            compute_ligand_rmsd_after_superposition(
                traj, reference_traj=reference_traj
            )
        )
        contact_parts.append(compute_protein_ligand_contacts(traj))

    rg = np.concatenate(rg_parts)
    ligand_rmsd = np.concatenate(rmsd_parts)
    ligand_contacts = np.concatenate(contact_parts)
    return TargetCvSamples(
        target_name=target.name,
        rg=rg,
        ligand_rmsd=ligand_rmsd,
        ligand_contacts=ligand_contacts,
        n_frames=int(rg.size),
        n_trajectories=len(target.trajectories),
    )


def resolve_mdd_boltz_topology(
    target_name: str,
    *,
    repo_root: Path | str | None = None,
    boltz_prep_dir: str | Path = "cache/boltz_prep/mdd",
    native_cache_dir: str | Path = "cache/bm_targets/mdd",
    structures_dir: str | Path = "cache/bm_targets/mdd_structures",
) -> tuple[CacheTopologyBundle, Path, np.ndarray]:
    """Return ``(bundle, topo_npz, native_ang)`` for MDD Boltz-aligned CV evaluation."""
    import torch
    from types import SimpleNamespace

    from tps_cofolding.backends.boltz.cache_topology import load_cache_topology_bundle
    from tps_cofolding.data.mdd_build_caches import ensure_mdd_native_x1_cache

    root = Path(repo_root) if repo_root is not None else _REPO_ROOT
    name = str(target_name).strip().lower()
    yaml_path = boltz_yaml_for_mdd_target(name, repo_root=root)
    prep_root = resolve_repo_path(boltz_prep_dir, repo_root=root)
    bundle = load_cache_topology_bundle(
        target_name=name,
        yaml_path=yaml_path,
        boltz_prep_dir=prep_root,
    )

    holo_pdb = resolve_repo_path(
        Path(structures_dir) / f"{name}.pdb",
        repo_root=root,
    )
    if not holo_pdb.is_file():
        target = find_target(name, repo_root=root)
        holo_pdb = resolve_repo_path(target.pdb_path, repo_root=root)
    if not holo_pdb.is_file():
        raise FileNotFoundError(f"No holo PDB for MDD target {name!r}: {holo_pdb}")

    cache_dir = resolve_repo_path(native_cache_dir, repo_root=root)
    mask = torch.zeros(1, bundle.n_padded, dtype=torch.float32)
    mask[0, : bundle.n_real] = 1.0
    holo_bundle = SimpleNamespace(
        all_atom_topology=bundle.all_atom_topology,
        topo_npz=bundle.topo_npz,
        atom_mask=mask,
        processed_dir=bundle.processed_dir,
    )
    ensure_mdd_native_x1_cache(
        name=name,
        pdb_path=holo_pdb,
        bundle=holo_bundle,
        cache_dir=cache_dir,
    )
    native_ang = load_native_coords_angstrom(
        name,
        cache_dir=native_cache_dir,
        repo_root=root,
    )
    return bundle, Path(bundle.topo_npz), native_ang


def collect_target_cvs_boltz_x1(
    target: MddTarget,
    *,
    repo_root: Path | str | None = None,
    stride: int = 1,
    max_frames_per_traj: int | None = None,
    boltz_prep_dir: str | Path = "cache/boltz_prep/mdd",
    native_cache_dir: str | Path = "cache/bm_targets/mdd",
    structures_dir: str | Path = "cache/bm_targets/mdd_structures",
    max_skip_fraction: float = 0.5,
) -> TargetCvSamples:
    """Pool ligand CVs from MD trajectories in Boltz X1* reference frame."""
    from tps_cofolding.data.md_boltz_align import align_md_frame_to_boltz_x1
    from tps_cofolding.io.boltz_npz_export import load_topo
    from tps_cofolding.io.ligand_h_inventory import resolve_mol_dirs_for_bundle

    if not target.trajectories:
        raise ValueError(f"target {target.name!r} has no trajectories")

    bundle, topo_npz, native_ang = resolve_mdd_boltz_topology(
        target.name,
        repo_root=repo_root,
        boltz_prep_dir=boltz_prep_dir,
        native_cache_dir=native_cache_dir,
        structures_dir=structures_dir,
    )
    structure, _ = load_topo(topo_npz)
    mol_dirs = resolve_mol_dirs_for_bundle(bundle)

    coord_parts: list[np.ndarray] = []
    attempted = 0
    skipped = 0
    for traj_id, ref in enumerate(target.trajectories):
        traj = load_trajectory(
            ref,
            repo_root=repo_root,
            stride=stride,
            max_frames=max_frames_per_traj,
        )
        for frame_idx in range(traj.n_frames):
            attempted += 1
            try:
                x1, _mask = align_md_frame_to_boltz_x1(
                    traj,
                    frame_idx,
                    bundle,
                    require_complete_hydrogens=False,
                    structure=structure,
                    mol_dirs=mol_dirs,
                )
            except ValueError as exc:
                skipped += 1
                logger.warning(
                    "Skipping %s traj=%d frame=%d: %s",
                    target.name,
                    traj_id,
                    frame_idx,
                    exc,
                )
                continue
            x1_np = x1.detach().cpu().numpy()
            if x1_np.ndim == 3:
                x1_np = x1_np[0]
            coord_parts.append(np.asarray(x1_np[: bundle.n_real], dtype=np.float64))

    if not coord_parts:
        raise RuntimeError(
            f"No MD frames aligned to Boltz topology for {target.name!r} "
            f"({skipped}/{attempted} skipped)",
        )
    if attempted > 0 and (skipped / attempted) > max_skip_fraction:
        raise RuntimeError(
            f"Too many MD frames failed Boltz alignment for {target.name!r}: "
            f"{skipped}/{attempted} skipped (max {max_skip_fraction:.0%})",
        )

    coords_ang = np.stack(coord_parts, axis=0)
    samples = collect_model_cv_samples(
        coords_ang,
        native_ang,
        target.name,
        topo_npz=topo_npz,
    )
    return TargetCvSamples(
        target_name=samples.target_name,
        rg=samples.rg,
        ligand_rmsd=samples.ligand_rmsd,
        ligand_contacts=samples.ligand_contacts,
        n_frames=samples.n_frames,
        n_trajectories=len(target.trajectories),
    )


def _select_cv(samples: TargetCvSamples, name: CvName) -> np.ndarray:
    if name == "rg":
        return samples.rg
    if name == "ligand_rmsd":
        return samples.ligand_rmsd
    if name == "ligand_contacts":
        return samples.ligand_contacts
    raise ValueError(f"unsupported CV: {name!r}")


def _validate_selected_cvs(samples: TargetCvSamples, cv_x: CvName, cv_y: CvName) -> None:
    for name in (cv_x, cv_y):
        values = _select_cv(samples, name)
        if not np.isfinite(values).any():
            raise ValueError(f"CV {name!r} has no finite samples")


def estimate_target_fes(
    target: MddTarget,
    *,
    repo_root: Path | str | None = None,
    output_dir: Path | str | None = None,
    stride: int = MDD_DEFAULT_STRIDE,
    max_frames_per_traj: int | None = None,
    n_bins: int = MDD_DEFAULT_N_BINS,
    kbt: float = _KBT_300K_KJ_MOL,
    cv_x: CvName = "ligand_rmsd",
    cv_y: CvName = "ligand_contacts",
    cv_reference: CvReference = "boltz_x1",
    methods: tuple[FesMethod, ...] | list[FesMethod] = ("histogram", "kde", "gpr"),
    bw_method: str | float = "scott",
    kde_2d_bw_scale: float = MDD_DEFAULT_KDE_2D_BW_SCALE,
    kde_density_floor: float = DEFAULT_KDE_DENSITY_FLOOR,
    gpr_std_mask_kbt: float = MDD_DEFAULT_GPR_STD_MASK_KBT,
    gpr_support_close_iterations: int = MDD_DEFAULT_GPR_SUPPORT_CLOSE_ITERATIONS,
    boltz_prep_dir: str | Path = "cache/boltz_prep/mdd",
    native_cache_dir: str | Path = "cache/bm_targets/mdd",
    structures_dir: str | Path = "cache/bm_targets/mdd_structures",
) -> TargetFesResult:
    """Estimate 1-D marginals and a 2-D FES for one MDD target."""
    if cv_reference == "boltz_x1":
        samples = collect_target_cvs_boltz_x1(
            target,
            repo_root=repo_root,
            stride=stride,
            max_frames_per_traj=max_frames_per_traj,
            boltz_prep_dir=boltz_prep_dir,
            native_cache_dir=native_cache_dir,
            structures_dir=structures_dir,
        )
    elif cv_reference == "mdtraj":
        samples = collect_target_cvs(
            target,
            repo_root=repo_root,
            stride=stride,
            max_frames_per_traj=max_frames_per_traj,
        )
    else:
        raise ValueError(f"unsupported cv_reference: {cv_reference!r}")
    x_vals = _select_cv(samples, cv_x)
    y_vals = _select_cv(samples, cv_y)

    bundle = compute_multimethod_fes(
        x_vals,
        y_vals,
        n_bins=n_bins,
        kbt=kbt,
        methods=methods,
        bw_method=bw_method,
        kde_2d_bw_scale=kde_2d_bw_scale,
        kde_density_floor=kde_density_floor,
        gpr_std_mask_kbt=gpr_std_mask_kbt,
        gpr_support_close_iterations=gpr_support_close_iterations,
    )

    result = TargetFesResult(
        target_name=target.name,
        cv_x=cv_x,
        cv_y=cv_y,
        x_centres=bundle.x_centres,
        y_centres=bundle.y_centres,
        fes_2d=bundle.fes_2d,
        fes_x=bundle.fes_x,
        fes_y=bundle.fes_y,
        kbt=kbt,
        n_frames=samples.n_frames,
        fes_2d_kde=bundle.fes_2d_kde,
        fes_x_kde=bundle.fes_x_kde,
        fes_y_kde=bundle.fes_y_kde,
        fes_2d_gpr=bundle.fes_2d_gpr,
        fes_x_gpr=bundle.fes_x_gpr,
        fes_y_gpr=bundle.fes_y_gpr,
        fes_2d_gpr_std=bundle.fes_2d_gpr_std,
        fes_x_gpr_std=bundle.fes_x_gpr_std,
        fes_y_gpr_std=bundle.fes_y_gpr_std,
        methods=bundle.methods,
    )
    if output_dir is not None:
        save_fes_artifacts(
            result,
            Path(output_dir),
            samples=samples,
            bundle=bundle,
            gpr_std_mask_kbt=gpr_std_mask_kbt,
            cv_reference=cv_reference,
        )
    return result


def save_fes_artifacts(
    result: TargetFesResult,
    output_dir: Path,
    *,
    samples: TargetCvSamples | None = None,
    bundle: MultiMethodFesBundle | None = None,
    gpr_std_mask_kbt: float = DEFAULT_GPR_STD_MASK_KBT,
    artifact_stem: str | None = None,
    plot_title_suffix: str = "",
    cv_reference: CvReference | None = None,
) -> None:
    """Write ``fes_<cv_x>_<cv_y>.npz`` (or custom stem) and companion PNGs to ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = artifact_stem or f"fes_{result.cv_x}_{result.cv_y}"
    npz_path = output_dir / f"{stem}.npz"
    save_dict: dict[str, np.ndarray | float | int | str] = {
        "target_name": result.target_name,
        "cv_x": result.cv_x,
        "cv_y": result.cv_y,
        "x_centres": result.x_centres,
        "y_centres": result.y_centres,
        "fes_2d": result.fes_2d,
        "fes_x": result.fes_x,
        "fes_y": result.fes_y,
        "kbt": result.kbt,
        "n_frames": result.n_frames,
        "methods": ",".join(result.methods),
    }
    if cv_reference is not None:
        save_dict["cv_reference"] = cv_reference
    if samples is not None:
        save_dict["rg"] = samples.rg
        save_dict["ligand_rmsd"] = samples.ligand_rmsd
        save_dict["ligand_contacts"] = samples.ligand_contacts
    if bundle is None:
        bundle = MultiMethodFesBundle(
            x_centres=result.x_centres,
            y_centres=result.y_centres,
            fes_2d=result.fes_2d,
            fes_x=result.fes_x,
            fes_y=result.fes_y,
            fes_2d_kde=result.fes_2d_kde,
            fes_x_kde=result.fes_x_kde,
            fes_y_kde=result.fes_y_kde,
            fes_2d_gpr=result.fes_2d_gpr,
            fes_x_gpr=result.fes_x_gpr,
            fes_y_gpr=result.fes_y_gpr,
            fes_2d_gpr_std=result.fes_2d_gpr_std,
            fes_x_gpr_std=result.fes_x_gpr_std,
            fes_y_gpr_std=result.fes_y_gpr_std,
            methods=result.methods,
        )
    save_multimethod_npz_fields(bundle, save_dict)
    np.savez_compressed(npz_path, **save_dict)

    _plot_fes(result, output_dir / f"{stem}.png", title_suffix=plot_title_suffix)
    if len(result.methods) > 1:
        plot_fes_comparison(
            target_name=result.target_name,
            cv_x=result.cv_x,
            cv_y=result.cv_y,
            kbt=result.kbt,
            bundle=bundle,
            png_path=output_dir / f"{stem}_compare.png",
            gpr_std_mask_kbt=gpr_std_mask_kbt,
        )


def _plot_fes(
    result: TargetFesResult,
    png_path: Path,
    *,
    title_suffix: str = "",
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    suffix = f" {title_suffix}".rstrip()

    xx, yy = np.meshgrid(result.x_centres, result.y_centres)
    im = axes[0].pcolormesh(xx, yy, result.fes_2d, shading="auto", cmap="viridis")
    axes[0].set_xlabel(result.cv_x)
    axes[0].set_ylabel(result.cv_y)
    axes[0].set_title(f"{result.target_name}: 2-D FES{suffix}")
    fig.colorbar(im, ax=axes[0], label="F / kBT")

    axes[1].plot(result.x_centres, result.fes_x / result.kbt, color="C0")
    axes[1].set_xlabel(result.cv_x)
    axes[1].set_ylabel("F / kBT")
    axes[1].set_title(f"1-D marginal ({result.cv_x})")

    axes[2].plot(result.y_centres, result.fes_y / result.kbt, color="C1")
    axes[2].set_xlabel(result.cv_y)
    axes[2].set_ylabel("F / kBT")
    axes[2].set_title(f"1-D marginal ({result.cv_y})")

    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)


def find_target(name: str, *, repo_root: Path | str | None = None) -> MddTarget:
    """Look up one catalog target by name."""
    from tps_cofolding.data.mdd_catalog import find_target as _find_target

    return _find_target(name, repo_root=repo_root)


def boltz_yaml_for_trypsin_target(
    target_name: str,
    *,
    repo_root: Path | str | None = None,
) -> Path:
    """Resolve Boltz YAML for a trypsin benchmark target (e.g. ``benzamidine``)."""
    name = str(target_name).strip().lower()
    yaml_path = resolve_repo_path(
        f"data/boltz_yamls/trypsin/{name}.yaml",
        repo_root=repo_root,
    )
    if not yaml_path.is_file():
        raise FileNotFoundError(
            f"No trypsin Boltz YAML for {target_name!r} under data/boltz_yamls/trypsin/"
        )
    return yaml_path


def boltz_yaml_for_mdd_target(
    target_name: str,
    *,
    split: str = "test",
    repo_root: Path | str | None = None,
) -> Path:
    """Resolve Boltz YAML for an MDD or trypsin protein-ligand target."""
    name = str(target_name).strip().lower()
    panel_path = resolve_repo_path(
        f"data/boltz_yamls/mdd/tps_panel/{name}.yaml",
        repo_root=repo_root,
    )
    if panel_path.is_file():
        return panel_path
    yaml_path = resolve_repo_path(
        f"data/boltz_yamls/mdd/{split}/{name}.yaml",
        repo_root=repo_root,
    )
    if yaml_path.is_file():
        return yaml_path
    trypsin_path = resolve_repo_path(
        f"data/boltz_yamls/trypsin/{name}.yaml",
        repo_root=repo_root,
    )
    if trypsin_path.is_file():
        return trypsin_path
    raise FileNotFoundError(
        f"No Boltz YAML for {target_name!r} under mdd/tps_panel/, mdd/{split}/, "
        "or trypsin/"
    )


def load_native_coords_angstrom(
    target_name: str,
    *,
    cache_dir: str | Path = "cache/bm_targets/mdd",
    repo_root: Path | str | None = None,
) -> np.ndarray:
    """Load native ``X_1*`` coordinates (Å) from BM target cache ``{name}_native_x1.npz``."""
    from tps_cofolding.data.native_targets.bm_target_pdb import load_x1_cache
    from tps_cofolding.data.native_targets.bm_target_pool import resolve_bm_target_cache_path

    root = Path(repo_root) if repo_root is not None else _REPO_ROOT
    cache_path = resolve_bm_target_cache_path(root / cache_dir, target_name)
    if not cache_path.is_file():
        trypsin_cache = resolve_bm_target_cache_path(
            root / "cache/bm_targets/trypsin",
            target_name,
        )
        if trypsin_cache.is_file():
            cache_path = trypsin_cache
    if not cache_path.is_file():
        raise FileNotFoundError(cache_path)
    x1, _, _, _ = load_x1_cache(cache_path)
    x1_np = x1.detach().cpu().numpy()
    if x1_np.ndim == 3:
        x1_np = x1_np[0]
    return np.asarray(x1_np, dtype=np.float64)


def load_holo_reference_trajectory(
    target: MddTarget,
    *,
    repo_root: Path | str | None = None,
    structures_dir: str | Path = "cache/bm_targets/mdd_structures",
):
    """Load a single-frame holo reference with mdtraj (MD FES topology).

    Prefers the first frame of the first catalog trajectory; falls back to the
    deposited GRO-derived PDB under ``structures_dir``.
    """
    import mdtraj as md

    root = Path(repo_root) if repo_root is not None else _REPO_ROOT
    if target.trajectories:
        traj_path = resolve_repo_path(target.trajectories[0].path, repo_root=root)
        if traj_path.is_file() and traj_path.stat().st_size > 0:
            return load_trajectory(
                target.trajectories[0],
                repo_root=root,
                stride=1,
                max_frames=1,
            )

    holo_pdb = resolve_repo_path(
        Path(structures_dir) / f"{target.name}.pdb",
        repo_root=root,
    )
    if holo_pdb.is_file():
        return md.load(str(holo_pdb))

    raise FileNotFoundError(
        f"No holo reference for MDD target {target.name!r}: "
        f"trajectory missing and no PDB at {holo_pdb}"
    )


def native_boltz_cv_values(
    native_ang: np.ndarray,
    cv_names: tuple[str, ...] | list[str],
    *,
    topo_npz: str | Path,
    all_atom_topology: Any | None = None,
) -> tuple[float, ...]:
    """CV values for Boltz X1* in the same frame as TPS/OPES (self-RMSD ≈ 0)."""
    from tps_cofolding.evaluation.asbs_sampler_evaluator import compute_generated_cv_samples

    names = tuple(str(n).strip().lower() for n in cv_names if str(n).strip())
    if not names:
        raise ValueError("cv_names must be non-empty")
    native_np = np.asarray(native_ang, dtype=np.float64)
    cv = compute_generated_cv_samples(
        native_np[np.newaxis, ...],
        native_np,
        names,
        topo_npz=topo_npz,
        all_atom_topology=all_atom_topology,
    )
    return tuple(float(cv[name][0]) for name in names)


def native_holo_cv_values(
    target_name: str,
    cv_names: tuple[str, ...],
    *,
    repo_root: Path | str | None = None,
    structures_dir: str | Path = "cache/bm_targets/mdd_structures",
) -> tuple[float, ...]:
    """CV values for the deposited holo pose (mdtraj frame-0 definitions only).

    Prefer :func:`native_boltz_cv_values` for TPS/OPES plot markers and Boltz-aligned
    reference FES.  Uses the first MD trajectory frame when available, otherwise the
    catalog holo PDB.  ``ligand_rmsd`` is nm after Cα superposition to frame 0;
    ``ligand_contacts`` is the heavy-atom pair count within 0.45 nm.
    """
    target = find_target(target_name, repo_root=repo_root)
    traj = load_holo_reference_trajectory(
        target,
        repo_root=repo_root,
        structures_dir=structures_dir,
    )
    rmsd = compute_ligand_rmsd_after_superposition(traj)
    contacts = compute_protein_ligand_contacts(traj)
    lookup = {
        "ligand_rmsd": float(rmsd[0]),
        "ligand_contacts": float(contacts[0]),
        "rg": float(compute_rg_ca(traj)[0]),
    }
    out: list[float] = []
    for name in cv_names:
        key = str(name).strip().lower()
        if key not in lookup:
            raise ValueError(f"unsupported native holo CV: {name!r}")
        out.append(lookup[key])
    return tuple(out)


def collect_model_cv_samples(
    coords_ang: np.ndarray,
    native_ang: np.ndarray,
    target_name: str,
    *,
    topo_npz: str | Path,
) -> TargetCvSamples:
    """Pool ligand RMSD / contact CVs (nm, count) from generated structures ``(G, N, 3)`` in Å."""
    from tps_cofolding.evaluation.asbs_sampler_evaluator import compute_generated_cv_samples

    cv = compute_generated_cv_samples(
        coords_ang,
        native_ang,
        ("ligand_rmsd", "ligand_contacts"),
        topo_npz=topo_npz,
    )
    ligand_rmsd = cv["ligand_rmsd"]
    ligand_contacts = cv["ligand_contacts"]
    n_frames = int(ligand_rmsd.size)
    return TargetCvSamples(
        target_name=target_name,
        rg=np.full(n_frames, np.nan, dtype=np.float64),
        ligand_rmsd=ligand_rmsd,
        ligand_contacts=ligand_contacts,
        n_frames=n_frames,
        n_trajectories=0,
    )


def estimate_fes_from_ligand_cv_arrays(
    ligand_rmsd: np.ndarray,
    ligand_contacts: np.ndarray,
    target_name: str,
    *,
    weights: np.ndarray | None = None,
    output_dir: Path | str | None = None,
    n_bins: int = MDD_DEFAULT_N_BINS,
    kbt: float = _KBT_300K_KJ_MOL,
    cv_x: CvName = "ligand_rmsd",
    cv_y: CvName = "ligand_contacts",
    methods: tuple[FesMethod, ...] | list[FesMethod] = ("histogram", "kde", "gpr"),
    bw_method: str | float = "scott",
    kde_2d_bw_scale: float = MDD_DEFAULT_KDE_2D_BW_SCALE,
    kde_density_floor: float = DEFAULT_KDE_DENSITY_FLOOR,
    gpr_std_mask_kbt: float = MDD_DEFAULT_GPR_STD_MASK_KBT,
    gpr_support_close_iterations: int = MDD_DEFAULT_GPR_SUPPORT_CLOSE_ITERATIONS,
    artifact_stem: str | None = None,
    plot_title_suffix: str = "",
) -> TargetFesResult:
    """Estimate weighted FES from pooled ligand CV arrays."""
    ligand_rmsd_arr = np.asarray(ligand_rmsd, dtype=np.float64).reshape(-1)
    ligand_contacts_arr = np.asarray(ligand_contacts, dtype=np.float64).reshape(-1)
    if ligand_rmsd_arr.shape != ligand_contacts_arr.shape:
        raise ValueError(
            "ligand_rmsd and ligand_contacts must have the same length, "
            f"got {ligand_rmsd_arr.size} and {ligand_contacts_arr.size}"
        )
    samples = TargetCvSamples(
        target_name=target_name,
        rg=np.full(ligand_rmsd_arr.size, np.nan, dtype=np.float64),
        ligand_rmsd=ligand_rmsd_arr,
        ligand_contacts=ligand_contacts_arr,
        n_frames=int(ligand_rmsd_arr.size),
        n_trajectories=0,
    )
    _validate_selected_cvs(samples, cv_x, cv_y)
    x_vals = _select_cv(samples, cv_x)
    y_vals = _select_cv(samples, cv_y)

    bundle = compute_multimethod_fes(
        x_vals,
        y_vals,
        weights,
        n_bins=n_bins,
        kbt=kbt,
        methods=methods,
        bw_method=bw_method,
        kde_2d_bw_scale=kde_2d_bw_scale,
        kde_density_floor=kde_density_floor,
        gpr_std_mask_kbt=gpr_std_mask_kbt,
        gpr_support_close_iterations=gpr_support_close_iterations,
    )

    result = TargetFesResult(
        target_name=target_name,
        cv_x=cv_x,
        cv_y=cv_y,
        x_centres=bundle.x_centres,
        y_centres=bundle.y_centres,
        fes_2d=bundle.fes_2d,
        fes_x=bundle.fes_x,
        fes_y=bundle.fes_y,
        kbt=kbt,
        n_frames=samples.n_frames,
        fes_2d_kde=bundle.fes_2d_kde,
        fes_x_kde=bundle.fes_x_kde,
        fes_y_kde=bundle.fes_y_kde,
        fes_2d_gpr=bundle.fes_2d_gpr,
        fes_x_gpr=bundle.fes_x_gpr,
        fes_y_gpr=bundle.fes_y_gpr,
        fes_2d_gpr_std=bundle.fes_2d_gpr_std,
        fes_x_gpr_std=bundle.fes_x_gpr_std,
        fes_y_gpr_std=bundle.fes_y_gpr_std,
        methods=bundle.methods,
    )
    if output_dir is not None:
        save_fes_artifacts(
            result,
            Path(output_dir),
            samples=samples,
            bundle=bundle,
            gpr_std_mask_kbt=gpr_std_mask_kbt,
            artifact_stem=artifact_stem,
            plot_title_suffix=plot_title_suffix,
        )
    return result


def estimate_mdd_model_fes_from_coords(
    coords_ang: np.ndarray,
    native_ang: np.ndarray,
    target_name: str,
    *,
    topo_npz: str | Path,
    weights: np.ndarray | None = None,
    output_dir: Path | str | None = None,
    n_bins: int = MDD_DEFAULT_N_BINS,
    kbt: float = _KBT_300K_KJ_MOL,
    cv_x: CvName = "ligand_rmsd",
    cv_y: CvName = "ligand_contacts",
    methods: tuple[FesMethod, ...] | list[FesMethod] = ("histogram", "kde", "gpr"),
    bw_method: str | float = "scott",
    kde_2d_bw_scale: float = MDD_DEFAULT_KDE_2D_BW_SCALE,
    kde_density_floor: float = DEFAULT_KDE_DENSITY_FLOOR,
    gpr_std_mask_kbt: float = MDD_DEFAULT_GPR_STD_MASK_KBT,
    gpr_support_close_iterations: int = MDD_DEFAULT_GPR_SUPPORT_CLOSE_ITERATIONS,
) -> tuple[TargetFesResult, TargetCvSamples]:
    """Generate-model FES on MDD ligand CVs: coords (Å) → CVs → multimethod FES."""
    samples = collect_model_cv_samples(
        coords_ang,
        native_ang,
        target_name,
        topo_npz=topo_npz,
    )
    stem = f"model_fes_{cv_x}_{cv_y}"
    result = estimate_fes_from_ligand_cv_arrays(
        samples.ligand_rmsd,
        samples.ligand_contacts,
        target_name,
        weights=weights,
        output_dir=output_dir,
        n_bins=n_bins,
        kbt=kbt,
        cv_x=cv_x,
        cv_y=cv_y,
        methods=methods,
        bw_method=bw_method,
        kde_2d_bw_scale=kde_2d_bw_scale,
        kde_density_floor=kde_density_floor,
        gpr_std_mask_kbt=gpr_std_mask_kbt,
        gpr_support_close_iterations=gpr_support_close_iterations,
        artifact_stem=stem,
        plot_title_suffix="(model)",
    )
    return result, samples


def load_reference_fes_npz(path: str | Path) -> dict[str, np.ndarray | float | str]:
    """Load reference FES NPZ written by ``save_fes_artifacts``."""
    from tps_cofolding.evaluation.fes_reference import load_reference_fes_npz as _load

    return _load(path)
